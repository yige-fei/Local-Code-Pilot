// AI Agent interface checks in the installed Google Chrome (playwright-core; no browser download).
// Starts tests/ui_fake_server.py itself (scripted model; tests/fake_supervisor.py instead of the real agent:
// no model, no MCP server, no network), so it can also restart it.
//   node e2e/agent-check.mjs <python> <data-dir> <screenshot-dir> [port]
import { createAgentDirectory } from "./agent-directory.mjs";
import { chromium } from "playwright-core";
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const [python = "../.venv/bin/python", requestedDir, shots = "./shots-agent", port = "8797"] =
  process.argv.slice(2);
const expectedWorkspace = join(process.env.LCP_TOOLBOX_ROOT ?? join(homedir(), "MCP-Toolbox"),
  "sam-toolkit-mcp", "examples");
const base = `http://127.0.0.1:${port}`;
const dataDir = createAgentDirectory(requestedDir);
console.log("Fresh agent data directory", dataDir);
mkdirSync(shots, { recursive: true });
const results = [];
// Section labels are uppercased by CSS, and innerText returns the rendered case.
const has = (text, part) => text.toLowerCase().includes(part.toLowerCase());
const check = (name, ok, extra = "") => {
  results.push({ name, ok: !!ok, extra });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? `  (${extra})` : ""}`);
};

let server;
async function startServer(extra = []) {
  server = spawn(python, ["-B", "../tests/ui_fake_server.py", "--data-dir", dataDir, "--port", port, ...extra],
    { stdio: ["ignore", "inherit", "inherit"] });
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`${base}/api/status`)).ok) return; } catch { /* not yet */ }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("fake server did not start");
}
async function stopServer() {
  const done = new Promise((r) => server.once("exit", r));
  server.kill("SIGINT");  // uvicorn shutdown runs the lifespan hook (pending approvals are denied)
  await done;
}

await startServer();
const browser = await chromium.launch({ channel: "chrome", headless: true });
const dialogs = [];
async function newPage(context) {
  const page = await context.newPage();
  page.on("pageerror", (e) => check(`no page error: ${e.message}`, false));
  page.on("dialog", (d) => { dialogs.push(d.message()); d.dismiss(); });
  return page;
}
const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
let page = await newPage(context);
const decisions = [];
page.on("response", (r) => { if (r.url().endsWith("/decision")) decisions.push(r.status()); });
const shot = (p, name) => p.screenshot({ path: join(shots, `${name}.png`), fullPage: false });
const composer = (p) => p.locator("#composer-input");

async function chooseAgent(p) {
  await p.getByRole("button", { name: "Choose function and model" }).click();
  const items = await p.getByRole("menuitemradio").allInnerTexts();
  await p.getByRole("menuitemradio", { name: /AI Agent/ }).click();
  return items;
}
async function newChat(p) {
  await p.evaluate(() => { window.location.hash = ""; });
  await p.goto(base);
  await composer(p).waitFor();
}
async function ask(p, text) {
  await composer(p).fill(text);
  await composer(p).press("Enter");
}
const card = (p) => p.getByTestId("approval-card");
const lastAnswer = (p) => p.getByTestId("agent-answer").last();

// ---------- selector and status
await page.goto(base);
const items = await chooseAgent(page);
check("tool selector keeps the four existing functions and adds AI Agent",
  ["General chat", "Search codebase", "Multi-file investigation", "Debug traceback", "AI Agent"]
    .every((label, i) => items[i]?.startsWith(label)) && !items.slice(5).some((t) => /^(AI Agent|General chat)/.test(t)),
  items.map((t) => t.split("\n")[0]).join(" | "));
const status = page.getByTestId("agent-status");
await status.waitFor();
await page.getByText("AI Agent status").waitFor();
check("status section is collapsed by default", !(await status.locator("details").evaluate((d) => d.open)));
await page.getByText("AI Agent status").click();
await page.getByText("MCP server and discovered tools").waitFor();
const statusText = await status.innerText();
for (const want of ["Model and Ollama", "LangChain / LangGraph harness", "inspect_csv, inspect_python",
  "Wikipedia (separate harness capability)", "Workspace", "Resources", "Not available", "web_search"]) {
  check(`status shows: ${want}`, statusText.includes(want));
}
await shot(page, "01-agent-status");

// ---------- deny
await ask(page, "How many rows are in sales.csv?");
await card(page).waitFor();
const cardText = await card(page).innerText();
check("approval card shows the exact operation", cardText.includes("inspect_csv") && cardText.includes('{"path":"sales.csv"}')
  && cardText.includes(expectedWorkspace), cardText.split("\n").slice(0, 6).join(" / "));
const code = (await page.getByTestId("approval-code").innerText()).trim();
const approveBtn = card(page).getByRole("button", { name: "Approve", exact: true });
check("Approve is disabled before the code is typed", await approveBtn.isDisabled());
await page.getByTestId("approval-input").fill("ZZZZZZZZ");
check("a wrong code keeps Approve disabled", await approveBtn.isDisabled());
await shot(page, "02-approval-card");
await card(page).getByRole("button", { name: "Deny", exact: true }).click();
await lastAnswer(page).waitFor();
const denied = await lastAnswer(page).innerText();
check("deny: labelled 'Denied · nothing was run'", has(denied, "Denied · nothing was run"), denied.split("\n")[0]);
check("deny: summary says nothing ran", denied.includes("No tool was run and no search was made"));
await lastAnswer(page).getByText("Agent trace").click();
const trace = await lastAnswer(page).innerText();
check("trace distinguishes supervisor-verified and agent-reported steps",
  trace.includes("SUPERVISOR-VERIFIED") && trace.includes("AGENT-REPORTED"));
for (const step of ["Your question", "Qwen's structured decision", "Validator outcome", "Proposed action",
  "Approval decision", "Execution result", "Final response"]) check(`trace step: ${step}`, trace.includes(step));
check("trace records the supervisor's denial", /Approval decision[\s\S]*Denied by you on the approval card · recorded by the supervisor/.test(trace));
check("no internal approval-route wording in the trace", !trace.includes("relayed"));
await shot(page, "03-denied-trace");

// ---------- approve (MCP), double submission, hostile CSV content
await newChat(page);
await ask(page, "Which columns does sales.csv have?");
await card(page).waitFor();
const code2 = (await page.getByTestId("approval-code").innerText()).trim();
check("each request gets its own approval code", code2 !== code);
await page.getByTestId("approval-input").fill(code2.toLowerCase());
const approve2 = card(page).getByRole("button", { name: "Approve", exact: true });
check("the typed code is accepted case-insensitively in the box", !(await approve2.isDisabled()));
decisions.length = 0;
await approve2.dblclick();
await lastAnswer(page).waitFor();
check("double-click sends exactly one accepted decision", decisions.filter((s) => s === 200).length === 1,
  decisions.join(","));
const mcp = lastAnswer(page);
const mcpText = await mcp.innerText();
check("MCP result labelled as SamToolkit output", has(mcpText, "SamToolkit result · read-only MCP tool"));
check("hostile CSV column shown as literal text", mcpText.includes('<img src=x onerror="alert(1)">'));
check("bidi override made visible", mcpText.includes("⟨U+202E⟩") && !mcpText.includes("‮"));
check("no element injected from untrusted text", (await mcp.locator("img, script, iframe, a[href^='javascript']").count()) === 0);
await shot(page, "04-mcp-answer");
await mcp.getByText("Agent trace").click();
const mcpTrace = await mcp.innerText();
check("approval shown in words", mcpTrace.includes("Approved by you on the approval card · recorded by the supervisor")
  && !mcpTrace.includes("relayed"));
check("tool output appears once; the trace refers to it", mcpTrace.split('"rows": 3').length === 2
  && mcpTrace.includes("output shown above"), `${mcpTrace.split('"rows": 3').length - 1} copies`);

// ---------- Phase 6C.1 wording: clarification label, specific rejection reason, agent limits
await newChat(page);
await ask(page, "can you count the rows in my spreadsheet for me");
await lastAnswer(page).waitFor();
const askText = await lastAnswer(page).innerText();
check("an 'ask' decision is labelled Clarification, written by Qwen",
  has(askText, "Clarification · question written by Qwen · nothing was run") && !has(askText, "Direct answer"), askText.split("\n")[0]);
await newChat(page);
await ask(page, "Show me the columns in sales.xlsx");
await lastAnswer(page).waitFor();
const xlsxText = await lastAnswer(page).innerText();
check("a validator rejection says why, attributed to the harness", xlsxText.includes('"sales.xlsx" is not a file type I can inspect. I can only inspect .py and .csv files')
  && has(xlsxText, "Clarification · fixed explanation from the harness, not Qwen · nothing was run"));
check("no repeated explanation: no summary or note restating the rejection under the harness text",
  !xlsxText.includes("Qwen proposed") && !xlsxText.includes("not a supported file type")
  && (await lastAnswer(page).getByTestId("agent-notices").count()) === 0, xlsxText.split("\n").slice(0, 6).join(" / "));
await lastAnswer(page).getByText("Agent trace").click();
const xlsxTrace = await lastAnswer(page).innerText();
check("trace keeps Qwen's exact rejected proposal", xlsxTrace.includes('"action": "inspect_csv"') && xlsxTrace.includes('"path": "sales.xlsx"'));
check("trace: no card because the validator rejected Qwen's proposal, with the reason",
  xlsxTrace.includes('No approval card: Qwen\'s proposal (inspect_csv "sales.xlsx") was rejected by the validator (unsupported_extension) before it reached the supervisor (agent-reported).'));
check("trace: the final text is marked as a fixed harness explanation",
  xlsxTrace.includes("Final text: a fixed explanation from the harness (rule unsupported_extension), not written by Qwen."));
await shot(page, "04b-rejection-reason");

// ---------- Phase 6D: two-file request with Qwen's malformed ask; outside-workspace path with Qwen's ask
await newChat(page);
await ask(page, "bro can u check both demo.py and sales.csv for me?");
await lastAnswer(page).waitFor();
const twoText = await lastAnswer(page).innerText();
check("two files: one-operation explanation that asks which file first",
  twoText.includes("I can inspect only one file per request") && twoText.includes('Which should I inspect first: "demo.py" or "sales.csv"?'));
await lastAnswer(page).getByText("Agent trace").click();
const twoTrace = await lastAnswer(page).innerText();
check("two files: the trace names the real reason, not a search query",
  twoTrace.includes('No tool was proposed. The validator rejected Qwen\'s "ask" decision (query_with_non_search_action).')
  && !/search query/i.test(twoTrace));
await newChat(page);
await ask(page, "hey can u check ../server.py and tell me what functions are inside?");
await lastAnswer(page).waitFor();
const outText = await lastAnswer(page).innerText();
check("outside workspace: harness explanation, labelled as the harness's, instead of Qwen's question",
  outText.includes('"../server.py" is outside the workspace') && !outText.includes("Which .py file should I inspect?")
  && has(outText, "Clarification · fixed explanation from the harness, not Qwen · nothing was run") && !outText.includes("Qwen asked"));
await lastAnswer(page).getByText("Agent trace").click();
const outTrace = await lastAnswer(page).innerText();
check("outside workspace: Qwen's original question stays visible in the trace",
  outTrace.includes('Qwen\'s own question (replaced, not shown above): "Which .py file should I inspect?"')
  && outTrace.includes("Final text: a fixed explanation from the harness (rule outside_workspace), not written by Qwen."));

// ---------- an answer stored by an older bridge (no text_rule; a 6C.1 reason note), as in the real retest
const legacy = spawnSync(python, ["-B", "-c", `
import sys
sys.path.insert(0, "..")
from pathlib import Path
from server.storage import ChatStore
s = ChatStore(Path(sys.argv[1]) / "chats.sqlite3")
c = s.create("legacy retest")
s.add_message(c["id"], "user", "can you check report.xlsx for missing data?", "agent")
text = ('"report.xlsx" is not a file type I can inspect. I can only inspect .py and .csv files in the workspace, '
        'so nothing was run. If you save it as a .csv file in the workspace, I can inspect that.')
run = {"run_id": "f" * 32, "request": "can you check report.xlsx for missing data?", "state": "done",
       "kind": "clarification", "notices": ['"report.xlsx" is not a supported file type. Only .py and .csv files can be inspected.'],
       "verified": {"result": {"agent_exit": 0, "ended": "normal", "approval_requests": 0, "searches": 0}},
       "reported": {"decision": {"action": "inspect_csv", "message": "", "path": "report.xlsx", "query": ""},
                    "validation": {"outcome": "rejected", "action": "inspect_csv",
                                   "structural_reasons": ["unsupported_extension"], "intent_concerns": []},
                    "events": ["decided", "validated:rejected", "clarified", "clarification:unsupported_extension"],
                    "final": text, "tool_calls_made": 0, "mcp_executions": 0, "search_handoffs": 0},
       "bridge": {"decision_sent": None, "decided_via": None, "problems": [], "processes_killed": 0, "elapsed_s": 9.1}}
s.add_message(c["id"], "assistant", text, "agent", status="AGENT_CLARIFICATION", level="success", report={"agent_run": run})
print(c["id"])
`, dataDir], { encoding: "utf8" });
const legacyId = legacy.stdout.trim();
check("legacy answer stored for the check", /^[0-9a-f]{32}$/.test(legacyId), legacy.stderr.slice(-200));
await page.goto(`${base}/#/c/${legacyId}`);
await lastAnswer(page).waitFor();
const legacyText = await lastAnswer(page).innerText();
check("legacy answer: attributed to the harness and its repeated note is not shown",
  has(legacyText, "fixed explanation from the harness, not Qwen") && !legacyText.includes("not a supported file type")
  && (await lastAnswer(page).getByTestId("agent-notices").count()) === 0);
await lastAnswer(page).getByText("Agent trace").click();
const legacyTrace = await lastAnswer(page).innerText();
check("legacy answer: the trace says the harness wrote the final text, not Qwen",
  legacyTrace.includes("Final text: a fixed explanation from the harness (rule unsupported_extension), not written by Qwen.")
  && !legacyTrace.includes("Final text: written by Qwen"));
await newChat(page);
await ask(page, "Look up the current weather in Singapore on Google.");
await lastAnswer(page).waitFor();
const providerText = await lastAnswer(page).innerText();
check("provider / live-data requests explain the agent's limits",
  providerText.includes("no web search (such as Google or Bing) and no live data"));

// ---------- Wikipedia evidence and sources
await newChat(page);
await ask(page, "Search Wikipedia for the Rosetta Stone");
await card(page).waitFor();
const wikiCard = await card(page).innerText();
check("search card shows query, host and User-Agent", wikiCard.includes('"Rosetta Stone"') && wikiCard.includes("en.wikipedia.org")
  && wikiCard.includes("User-Agent") && wikiCard.includes("Sent outside"));
await page.getByTestId("approval-input").fill((await page.getByTestId("approval-code").innerText()).trim());
await card(page).getByRole("button", { name: "Approve", exact: true }).click();
await lastAnswer(page).waitFor();
const wiki = lastAnswer(page);
const wikiText = await wiki.innerText();
check("Wikipedia answer labelled as evidence, not fact-checked", has(wikiText, "Wikipedia evidence · snippets quoted exactly · not verified or fact-checked"));
check("sources section says snippets are untrusted and not fact-checked", has(wikiText, "untrusted, not fact-checked"));
const links = await wiki.getByTestId("agent-sources").locator("a").evaluateAll((as) => as.map((a) => [a.getAttribute("href"), a.rel]));
check("only the Wikipedia article URL is a link, with noopener", links.length === 1
  && links[0][0] === "https://en.wikipedia.org/wiki/Rosetta_Stone" && links[0][1].includes("noopener"), JSON.stringify(links));
check("a javascript: URL from a result is shown as text, not linked", wikiText.includes("javascript:alert(1) (not a Wikipedia article link; not linked)"));
await shot(page, "05-wikipedia-evidence");

// ---------- refresh while waiting, another tab, cancel
await newChat(page);
await ask(page, "Inspect demo.py please");
await card(page).waitFor();
const codeR = (await page.getByTestId("approval-code").innerText()).trim();
await page.reload();
await card(page).waitFor();
check("after a browser refresh the same card is shown", (await page.getByTestId("approval-code").innerText()).trim() === codeR);
const other = await newPage(context);
await other.goto(page.url());  // same chat, same browser session, but a new tab (no token in its sessionStorage)
await card(other).waitFor({ timeout: 10000 }).catch(() => undefined);
check("another tab sees the card but cannot approve it", (await card(other).count()) === 1
  && (await card(other).getByText("cannot be approved here").count()) === 1 && (await other.getByTestId("approval-input").count()) === 0);
await other.close();
await page.getByTestId("approval-input").fill(codeR);
decisions.length = 0;
await card(page).getByRole("button", { name: "Approve", exact: true }).click();
await lastAnswer(page).waitFor();
check("the refreshed tab can still decide once", decisions.filter((s) => s === 200).length === 1, decisions.join(","));

await newChat(page);
await ask(page, "Count rows in sales.csv");
await card(page).waitFor();
await card(page).getByRole("button", { name: "Cancel request" }).click();
await lastAnswer(page).waitFor();
check("cancel: stored as Cancelled, nothing ran", (await lastAnswer(page).innerText()).includes("Cancelled. No tool was run"));

// ---------- the agent blocks competing model use; existing General chat still works afterwards
await newChat(page);
await ask(page, "What functions are in demo.py?");
await card(page).waitFor();
const agentChat = page.url();
await newChat(page);
await page.getByRole("button", { name: "Choose function and model" }).click();
await page.getByRole("menuitemradio", { name: /General chat/ }).click();
await ask(page, "Hello there");
await page.getByText(/Not sent: The AI Agent is running/).waitFor();
check("General chat is refused while the agent runs (memory)", true);
await page.goto(agentChat);
await card(page).waitFor();
await card(page).getByRole("button", { name: "Deny", exact: true }).click();
await lastAnswer(page).waitFor();
await newChat(page);
await ask(page, "Hello there");
await page.locator(".group\\/msg").last().waitFor();
check("General chat works again after the agent finished", (await page.locator(".group\\/msg").last().innerText()).includes("General chat"));

// ---------- hostile request text and malformed events
await newChat(page);
await chooseAgent(page);
await ask(page, 'hostile <img src=x onerror="alert(1)"> [x](javascript:alert(1))');
await lastAnswer(page).waitFor();
const userBubble = await page.locator("main p").filter({ hasText: "hostile <img" }).first().innerText();
check("hostile request shown literally in the chat", userBubble.includes('<img src=x onerror="alert(1)">'));
check("hostile direct answer labelled as unverified model output and shown literally", has(await lastAnswer(page).innerText(), "Direct answer · unverified model output (Qwen)")
  && (await lastAnswer(page).innerText()).includes("[click](javascript:alert(1))"));
check("ordinary direct answers carry no notice", (await lastAnswer(page).getByTestId("agent-notices").count()) === 0);
await lastAnswer(page).getByText("Agent trace").click();
check("direct answer: the trace marks the text as unverified Qwen output",
  (await lastAnswer(page).getByTestId("final-attribution").innerText())
    === "Final text: written by Qwen. Unverified model output, not checked against any source.");
check("no markup was rendered from agent text", (await page.locator("main img, main script, main a[href^='javascript']").count()) === 0);
await newChat(page);
await ask(page, "malformed please");
await lastAnswer(page).waitFor();
const bad = await lastAnswer(page).innerText();
check("malformed supervisor events stop the run", has(bad, "Stopped · no answer") && bad.includes("No tool was run"));

// ---------- resource refusal
writeFileSync(join(dataDir, "LOW_DISK"), "");
await newChat(page);
await ask(page, "What is a tuple?");
await page.getByText(/Not sent: Only 7\.2 GiB of disk is free/).waitFor();
check("low disk refuses before starting (safe fallback)", true);
rmSync(join(dataDir, "LOW_DISK"));

// ---------- server restart while waiting for approval
await newChat(page);
await ask(page, "Rows in sales.csv?");
await card(page).waitFor();
await stopServer();
await startServer();
await page.getByText(/no longer active \(the server may have restarted\)/).waitFor({ timeout: 15000 });
check("a run interrupted by a restart is reported, and nothing can be approved", (await card(page).count()) === 0);
const stored = await page.locator(".group\\/msg").last().innerText();
check("the shutdown stored a cancellation (pending approval denied)", stored.includes("Cancelled. No tool was run"), stored.split("\n")[0]);

// ---------- dark and mobile renderings of the approval card
const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", isMobile: true, hasTouch: true });
const mp = await newPage(mobile);
await mp.goto(base);
await chooseAgent(mp);
await ask(mp, "Search Wikipedia for the Rosetta Stone");
await card(mp).waitFor();
const overflow = await mp.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
check("mobile: no horizontal page scroll with the approval card", overflow <= 0, `${overflow}px`);
await shot(mp, "06-mobile-dark-card");
await card(mp).getByRole("button", { name: "Deny", exact: true }).click();
await lastAnswer(mp).waitFor();

check("no browser dialog was ever opened by untrusted text", dialogs.length === 0, dialogs.join(" | "));
await browser.close();
await stopServer();
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
