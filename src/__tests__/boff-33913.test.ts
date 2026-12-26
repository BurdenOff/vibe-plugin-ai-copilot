import { afterAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CLI_ARGS_FN,
  createPlugin,
  createPrereqsRoutes,
  copilotSignInSource,
  providerReadiness,
} from "../index.js";
import type { VendorCliEnv } from "../vendor-cli.js";

const BIN = "/usr/bin/copilot";

function host(version: string | null, present = true): VendorCliEnv {
  return {
    platform: "linux",
    env: { PATH: "/usr/bin", COPILOT_GITHUB_TOKEN: "test-token" },
    home: "/home/u",
    execPath: "/usr/bin/bun",
    exists: (p) => present && p === BIN,
    run: () =>
      version === null
        ? { exitCode: 1, stdout: "", stderr: "boom" }
        : { exitCode: 0, stdout: `${version}\n`, stderr: "" },
  };
}

const binDir = mkdtempSync(join(tmpdir(), "copilot-cli-"));
afterAll(() => rmSync(binDir, { recursive: true, force: true }));

function fakeCli(script: string): void {
  const file = join(binDir, "copilot");
  writeFileSync(file, `#!/bin/sh\n${script}\n`);
  chmodSync(file, 0o755);
}

async function sendWithFakeCli(script: string) {
  fakeCli(script);
  const savedPath = process.env.PATH;
  process.env.PATH = `${binDir}:${savedPath ?? ""}`;
  try {
    const plugin = createPlugin({ name: "t", dataDir: binDir }) as unknown as {
      providers: {
        ai: {
          createSession: (
            c: Record<string, unknown>,
          ) => Promise<{ id: string }>;
          sendPrompt: (id: string, p: string) => Promise<{ content: string }>;
        };
      };
    };
    const ai = plugin.providers.ai;
    const s = await ai.createSession({
      name: "t",
      agentType: "copilot",
      workingDirectory: binDir,
    });
    return await ai.sendPrompt(s.id, "hello");
  } finally {
    process.env.PATH = savedPath;
  }
}

describe("copilot CLI arguments (BOFF-33913)", () => {
  it("uses the copilot CLI in prompt mode with tools gated by the permission mode", () => {
    const base = { name: "t", agentType: "copilot" };
    expect(CLI_ARGS_FN(base, "hi")).toEqual([
      "-p",
      "hi",
      "-s",
      "--allow-all-tools",
      "--deny-tool",
      "shell",
    ]);
    expect(CLI_ARGS_FN({ ...base, permissionMode: "plan" }, "hi")).toEqual([
      "-p",
      "hi",
      "-s",
      "--allow-all-tools",
      "--deny-tool",
      "shell",
      "--deny-tool",
      "write",
    ]);
    expect(
      CLI_ARGS_FN(
        { ...base, permissionMode: "fullAuto", model: "gpt-5" },
        "hi",
      ),
    ).toEqual(["-p", "hi", "-s", "--model", "gpt-5", "--allow-all-tools"]);
    expect(CLI_ARGS_FN(base, "hi")).not.toContain("explain");
  });

  it("declares all three permission modes", () => {
    const plugin = createPlugin({ name: "t", dataDir: binDir }) as unknown as {
      providers: { ai: { getSupportedPermissionModes: () => string[] } };
    };
    expect(plugin.providers.ai.getSupportedPermissionModes()).toEqual([
      "plan",
      "acceptEdits",
      "fullAuto",
    ]);
  });
});

describe("copilot readiness", () => {
  it("is ready when the CLI runs", async () => {
    expect(
      await providerReadiness(host("GitHub Copilot CLI 1.0.129.")),
    ).toMatchObject({
      installed: true,
      ready: true,
    });
  });

  it("runs the npm package's Node.js script on the agent's Bun without Node.js", async () => {
    const script =
      "/home/u/.bun/install/global/node_modules/@github/copilot/npm-loader.js";
    const calls: string[][] = [];
    const ready = await providerReadiness({
      ...host("GitHub Copilot CLI 1.0.129."),
      exists: (p) => p === BIN || p === "/usr/bin/bun",
      realPath: (p) => (p === BIN ? script : p),
      readHead: (p) => (p === script ? "#!/usr/bin/env node\n" : null),
      run: (cmd) => {
        calls.push(cmd);
        return {
          exitCode: 0,
          stdout: "GitHub Copilot CLI 1.0.129.\n",
          stderr: "",
        };
      },
    });
    expect(ready).toMatchObject({ installed: true, ready: true });
    expect(ready.message).toBe(
      "GitHub Copilot 1.0.129 (runs on the agent's Bun: Node.js 22 or newer was not found)",
    );
    expect(calls).toContainEqual(["/usr/bin/bun", script, "--version"]);
  });

  it("names the install step when the CLI is missing or broken", async () => {
    const missing = await providerReadiness(host(null, false));
    expect(missing.installed).toBe(false);
    expect(missing.nextStep).toContain("vibe ai install copilot");
    const broken = await providerReadiness(host(null));
    expect(broken).toMatchObject({ installed: true, ready: false });
    expect(broken.nextStep).toBeTruthy();
  });
});

describe("copilot sign-in readiness", () => {
  const signedOut = (
    env: Record<string, string> = {},
    files: Record<string, string> = {},
    platform: NodeJS.Platform = "linux",
  ): VendorCliEnv => ({
    ...host("GitHub Copilot CLI 1.0.129."),
    platform,
    env: { PATH: "/usr/bin", ...env },
    readText: (p) => files[p] ?? null,
  });

  it("is not ready without a GitHub sign-in, and says how to sign in", async () => {
    const r = await providerReadiness(signedOut());
    expect(r).toMatchObject({ installed: true, ready: false });
    expect(r.message).toBe(
      "GitHub Copilot 1.0.129 is installed but not signed in to GitHub.",
    );
    expect(r.nextStep).toContain("/login");
  });

  it("finds tokens, the Copilot /login record and gh's sign-in", () => {
    expect(copilotSignInSource(signedOut())).toBeNull();
    expect(copilotSignInSource(signedOut({ GH_TOKEN: "t" }))).toBe("GH_TOKEN");
    const config = "/home/u/.copilot/config.json";
    expect(
      copilotSignInSource(
        signedOut(
          {},
          {
            [config]:
              '{"last_logged_in_user":{"host":"https://github.com","login":"u"}}',
          },
        ),
      ),
    ).toBe(config);
    expect(
      copilotSignInSource(
        signedOut({}, { [config]: '{"logged_in_users":[]}' }),
      ),
    ).toBeNull();
    expect(copilotSignInSource(signedOut({}, { [config]: "{bad" }))).toBeNull();
    expect(
      copilotSignInSource(
        signedOut(
          { COPILOT_HOME: "/c" },
          { "/c/config.json": '{"logged_in_users":[{"login":"u"}]}' },
        ),
      ),
    ).toBe("/c/config.json");
    const gh = "/home/u/.config/gh/hosts.yml";
    expect(
      copilotSignInSource(
        signedOut(
          {},
          { [gh]: "github.com:\n    user: u\n    git_protocol: https\n" },
        ),
      ),
    ).toBe(gh);
    expect(copilotSignInSource(signedOut({}, { [gh]: "" }))).toBeNull();
    const winGh = join("C:/Users/u/AppData/Roaming", "GitHub CLI", "hosts.yml");
    expect(
      copilotSignInSource(
        signedOut(
          { APPDATA: "C:/Users/u/AppData/Roaming" },
          { [winGh]: "github.com:\n    oauth_token: gho_x\n" },
          "win32",
        ),
      ),
    ).toBe(winGh);
  });
});

describe("copilot prereq routes", () => {
  it("installs, reports a CLI still not on PATH, and explains failures", async () => {
    let installed = false;
    const ok = createPrereqsRoutes(
      () => {
        installed = true;
        return { ok: true, message: "installed", manual: "" };
      },
      () => (installed ? "1.0.0" : null),
    );
    const status = (await (
      await ok.handle(new Request("http://localhost/prereqs/status"))
    ).json()) as { satisfied: boolean; missing: unknown[] };
    expect(status.satisfied).toBe(false);
    expect(status.missing).toHaveLength(1);
    const res = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(res.ok).toBe(true);
    const again = (await (
      await ok.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean };
    expect(again.ok).toBe(true);

    const lost = createPrereqsRoutes(
      () => ({ ok: true, message: "installed", manual: "" }),
      () => null,
    );
    const lostBody = (await (
      await lost.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { ok: boolean; errors: Array<{ message: string }> };
    expect(lostBody.ok).toBe(false);
    expect(lostBody.errors[0]?.message).toContain("still not found");

    const failing = createPrereqsRoutes(
      () => ({
        ok: false,
        message: "No installer here.",
        manual: "do it by hand",
      }),
      () => null,
    );
    const failBody = (await (
      await failing.handle(
        new Request("http://localhost/prereqs/install", { method: "POST" }),
      )
    ).json()) as { errors: Array<{ message: string }> };
    expect(failBody.errors[0]?.message).toContain("No installer here.");
    expect(failBody.errors[0]?.message).toContain("do it by hand");
  });
});

describe("copilot prompt errors", () => {
  it("returns the answer of a successful run", async () => {
    const r = await sendWithFakeCli("echo answer");
    expect(r.content).toBe("answer");
  });

  it("raises a failed run as an error with the next step, even with output", async () => {
    await expect(
      sendWithFakeCli(
        "echo 'Error: No authentication information found.'; echo 'Set the COPILOT_GITHUB_TOKEN, GH_TOKEN, or GITHUB_TOKEN environment variable'; exit 1",
      ),
    ).rejects.toThrow("/login");
  });
});
