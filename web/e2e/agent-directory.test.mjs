import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, realpathSync, rmdirSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { createAgentDirectory } from "./agent-directory.mjs";

test("only new direct temporary children", () => {
  const dir = createAgentDirectory();
  try {
    assert.throws(() => createAgentDirectory(dir), { code: "EEXIST" });
    for (const path of ["/", "", homedir(), process.cwd(), join(homedir(), "Library/Application Support/LocalCodePilot"),
      "/tmp", "/tmp/unrelated", dir + "/lcp-agent-child", "/tmp/../tmp/lcp-agent-test"]) {
      assert.throws(() => createAgentDirectory(path), /Expected/);
    }
  } finally { rmdirSync(dir); }
});

test("existing data and symlinks survive", () => {
  const dir = mkdtempSync(join(realpathSync("/tmp"), "lcp-agent-"));
  const link = dir + "-link";
  const file = join(dir, "sentinel");
  writeFileSync(file, "keep");
  symlinkSync(dir, link);
  try {
    for (const path of [link, dir]) assert.throws(() => createAgentDirectory(path), { code: "EEXIST" });
    assert.equal(readFileSync(file, "utf8"), "keep");
  } finally { unlinkSync(link); unlinkSync(file); rmdirSync(dir); }
});
