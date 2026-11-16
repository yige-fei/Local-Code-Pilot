// Focused browser check for "View code" on Search Codebase "Other candidates".
// Run against tests/ui_fake_server.py (real API, storage and source-first search; scripted model):
//   node e2e/view-code-check.mjs <base-url> <screenshot-dir> <data-dir> <repository-root>
import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const [base = "http://127.0.0.1:8799", shots = "./shots", dataDir = "", repoRoot = ".."] = process.argv.slice(2);
mkdirSync(shots, { recursive: true });
const results = [];
const check = (name, ok, extra = "") => {
  results.push({ name, ok: !!ok });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? `  (${extra})` : ""}`);
};
const QUESTION = "Where is the chat title generated from the first message?";

const browser = await chromium.launch({ channel: "chrome", headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await context.newPage();
page.on("pageerror", (e) => check(`no page error: ${e.message}`, false));
const requests = [];
page.on("request", (r) => r.url().includes("/locations/") && requests.push(r.url()));

await page.goto(base);
await page.getByText("What are we working on?").waitFor();
await page.getByRole("button", { name: "Choose function and model" }).click();
await page.getByRole("menuitemradio", { name: /Search codebase/ }).click();
await page.locator("#composer-input").fill(QUESTION);
await page.locator("#composer-input").press("Enter");
await page.getByText("No model wrote this answer").waitFor({ timeout: 60000 });
const answer = page.locator(".group\\/msg").last();
const section = answer.getByTestId("other-locations");
await section.waitFor();
const buttons = section.getByRole("button", { name: /^View code/ });
const count = await buttons.count();
check("answer lists other candidates with View code", count >= 1 && count <= 5, `${count} locations`);
check("the answer's own text is unchanged (still lists Other candidates)",
  (await answer.innerText()).includes("Other candidates (locations only; their source was not read for this answer)"));
await page.screenshot({ path: join(shots, "vc-01-listed.png"), fullPage: false });

// Open the first location: real lines, accurate labels.
const firstName = await buttons.first().getAttribute("aria-label");
await buttons.first().click();
const label = section.getByTestId("view-code-label").first();
await label.waitFor();
const labelText = await label.innerText();
const m = labelText.match(/^(\S+) · lines? (\d+)(?:–(\d+))?/);
check("code is labelled with its path and line range", !!m, labelText);
const frame = section.locator("pre").first();
const rows = (await frame.innerText()).split("\n").filter(Boolean);
const file = readFileSync(join(repoRoot, m[1]), "utf8").split("\n");
const wrong = rows.filter((row) => {
  const r = row.match(/^\s*(\d+) \| ?(.*)$/);
  return !r || file[Number(r[1]) - 1] !== r[2];
});
check("every shown line equals the file line with that number", rows.length > 0 && wrong.length === 0,
  `${rows.length} rows${wrong.length ? `; wrong: ${wrong[0]}` : ""}`);
check("at most 20 lines are shown", rows.length <= 20);
check("first shown line is the listed line", Number(m[2]) === Number(rows[0].match(/^\s*(\d+)/)[1]));
const truncated = await section.getByText(/ not shown\.$/).count();
check("a long definition says which lines are not shown", Number(m[3] ?? m[2]) - Number(m[2]) + 1 < 20 || truncated > 0);
check("request carried ids only (no path)", requests.length === 1 && /\/messages\/\d+\/locations\/\d$/.test(requests[0]), requests[0]);
await page.screenshot({ path: join(shots, "vc-02-opened.png") });
await section.getByRole("button", { name: /^Hide code/ }).first().click();
check("Hide code collapses it", (await section.locator("pre").count()) === 0);

// A location whose code changed since the search is refused, not shown.
if (count >= 2 && dataDir) {
  execFileSync("python3", ["-c", `
import json, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
mid, report = db.execute("SELECT id, report FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1").fetchone()
report = json.loads(report)
report["others"][1]["text"] = report["others"][1]["text"] + "  # different"
db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), mid)); db.commit()
`, join(dataDir, "chats.sqlite3")]);
  await buttons.nth(1).click();
  await section.getByText(/changed since the search/).waitFor();
  check("a changed location shows a refusal and no code", (await section.locator("pre").count()) === 0);
  await page.screenshot({ path: join(shots, "vc-03-changed.png") });
}

// After a reload (history), the same locations can still be opened.
await page.reload();
await page.getByText("No model wrote this answer").waitFor();
const again = page.locator(".group\\/msg").last().getByTestId("other-locations");
await again.getByRole("button", { name: firstName }).click();
await again.getByTestId("view-code-label").first().waitFor();
check("View code still works for an answer reopened from history", true);

// Phone width, dark: fits without horizontal scrolling.
const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", isMobile: true, hasTouch: true });
const mobile = await phone.newPage();
await mobile.goto(page.url());
await mobile.getByText("No model wrote this answer").waitFor();
const mobileSection = mobile.locator(".group\\/msg").last().getByTestId("other-locations");
await mobileSection.getByRole("button", { name: firstName }).click();
await mobileSection.getByTestId("view-code-label").first().waitFor();
await mobileSection.scrollIntoViewIfNeeded();
check("phone width: no horizontal page scroll",
  await mobile.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
await mobile.screenshot({ path: join(shots, "vc-04-mobile-dark.png") });

await browser.close();
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
