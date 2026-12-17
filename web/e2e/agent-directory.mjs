import { mkdirSync, mkdtempSync, realpathSync } from "node:fs";
import { basename, join } from "node:path";

// Never adopt or clear an existing directory. Only accept a new direct child
// of the system temporary directory, without caller-controlled ancestors.
export function createAgentDirectory(requested) {
  const root = realpathSync("/tmp");
  if (requested === undefined) return mkdtempSync(join(root, "lcp-agent-"));
  const leaf = basename(requested);
  if (!/^lcp-agent-[A-Za-z0-9_-]+$/.test(leaf) ||
      ![join(root, leaf), join("/tmp", leaf)].includes(requested)) {
    throw new Error("Expected a fresh /tmp/lcp-agent-<run> directory");
  }
  const path = join(root, leaf);
  mkdirSync(path, { mode: 0o700 }); // exclusive creation, including against dangling links
  return path;
}
