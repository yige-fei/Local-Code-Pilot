// Focused browser check for "Explain this code" (Explain Selected Code).
// Run against tests/ui_fake_server.py (real API, storage, guarded reader and checks; scripted model):
//   node e2e/explain-code-check.mjs <base-url> <screenshot-dir> <data-dir>
import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const [base = "http://127.0.0.1:8799", shots = "./shots", dataDir = ""] = process.argv.slice(2);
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
const posts = [];
page.on("request", (r) => r.method() === "POST" && r.url().includes("/messages") && posts.push({ url: r.url(), body: r.postData() }));
const explanations = () => page.locator(".group\\/msg").filter({ hasText: "selected code only · not fact-checked" });

await page.goto(base);
await page.getByText("What are we working on?").waitFor();
await page.getByRole("button", { name: "Choose function and model" }).click();
await page.getByRole("menuitemradio", { name: /Search codebase/ }).click();
await page.locator("#composer-input").fill(QUESTION);
await page.locator("#composer-input").press("Enter");
await page.getByText("No model wrote this answer").waitFor({ timeout: 60000 });
const answer = page.locator(".group\\/msg").filter({ has: page.getByTestId("shown-excerpts") }).last();
const excerpts = answer.getByTestId("shown-excerpts");
const buttons = excerpts.getByRole("button", { name: /^Explain this code/ });
const count = await buttons.count();
const fences = await answer.locator(".prose pre, pre").count();
check("each excerpt the answer shows has Explain this code", count >= 1 && count <= 3, `${count} excerpts`);
const answerBefore = await answer.locator("> :first-child").innerText();
check("nothing is explained or sent before a click", posts.length === 1 && (await explanations().count()) === 0);
await page.screenshot({ path: join(shots, "ex-01-buttons.png") });

// Explain the first excerpt: one ids-only request, a pending state, a labelled explanation.
const firstLabel = (await buttons.first().getAttribute("aria-label")).replace(/^Explain this code: /, "");
const [name, where] = firstLabel.includes(" at ") ? firstLabel.split(" at ") : [null, firstLabel];
const [, path, from, to] = where.match(/^(.+):(\d+)(?:–(\d+))?$/);
await buttons.first().click();
await page.getByText("Qwen is explaining the selected code").waitFor();
check("other Explain buttons wait while the chat is busy", count < 2 || await buttons.nth(1).isDisabled());
await explanations().first().waitFor({ timeout: 60000 });
const request = posts[posts.length - 1];
check("request carries ids only (no path, no source)", posts.length === 2
  && /\/messages\/\d+\/excerpts\/1\/explain$/.test(request.url) && request.body === "{}", request.url);
const userBubble = page.locator(".justify-end").last();
const expectedUser = `Explain this code: ${name ? `${name} · ` : ""}${path} ${to ? `lines ${from}–${to}` : `line ${from}`}`;
check("the request is recorded in the chat as the selected code", (await userBubble.innerText()).trim() === expectedUser,
  await userBubble.innerText());
const explained = explanations().first();
const label = await explained.getByTestId("explained-source").innerText();
check("the explanation is labelled with its selected source", label.includes(`${path} · ${to ? `lines ${from}–${to}` : `line ${from}`}`), label);
check("it is marked as Qwen's, not fact-checked", /^Explanation by Qwen\S* · selected code only · not fact-checked/
  .test(await explained.locator("p").first().textContent()));
check("its status says no search ran and only that source was used",
  (await explained.innerText()).includes("No search was run and no other file was read"));
await explained.getByText("Sources & diagnostics").click();
const diag = await explained.innerText();
check("diagnostics show the exact source given and 0 searches",
  diag.includes(`Selected source given to the model: ${path} lines ${from}–${to ?? from}`) && diag.includes("0 repository searches")
  && diag.includes("1 model call"), diag.slice(diag.indexOf("Status")));
check("the search answer itself is unchanged", (await answer.locator("> :first-child").innerText()) === answerBefore
  && (await answer.locator(".prose pre, pre").count()) === fences);
await page.screenshot({ path: join(shots, "ex-02-explained.png") });

// A listed location: View code first, then Explain this code beside the shown lines.
const others = answer.getByTestId("other-locations");
if (await others.count()) {
  await others.getByRole("button", { name: /^View code/ }).first().click();
  await others.getByTestId("view-code-label").first().waitFor();
  await others.getByRole("button", { name: /^Explain this code/ }).first().click();
  await page.waitForFunction(() => document.querySelectorAll("[data-testid=explained-source]").length === 2, null, { timeout: 60000 });
  check("a listed location opened with View code can be explained",
    /\/locations\/1\/explain$/.test(posts[posts.length - 1].url) && posts[posts.length - 1].body === "{}");
}

// A selection whose code changed since the search is refused inline; nothing is stored or explained.
if (dataDir && count >= 2) {
  execFileSync("python3", ["-c", `
import json, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
mid, report = next((i, json.loads(r)) for i, r in db.execute("SELECT id, report FROM messages WHERE report IS NOT NULL ORDER BY id DESC")
                   if json.loads(r).get("search_mode") == "source_first")
report["context"][1]["text"] = report["context"][1]["text"] + "  # different"
db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), mid)); db.commit()
`, join(dataDir, "chats.sqlite3")]);
  const before = await page.locator(".group\\/msg").count();
  await buttons.nth(1).click();
  await excerpts.getByText(/changed since the search/).waitFor();
  check("a changed source is refused inline, with no new messages",
    (await page.locator(".group\\/msg").count()) === before && (await page.locator(".justify-end").count()) === before);
  await excerpts.scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(shots, "ex-03-refused.png") });
}

// History: explanations persist, the search answer keeps its buttons, and no Retry would re-search.
const stored = await explanations().count();
await page.reload();
await page.getByText("No model wrote this answer").waitFor();
await explanations().first().waitFor();
check("explanations are kept in chat history", (await explanations().count()) === stored && stored >= 1, `${stored}`);
check("no Retry on explanations (a retry would run a search)", (await page.getByRole("button", { name: "Retry" }).count()) === 0);

// Phone width, dark: fits without horizontal scrolling.
const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", isMobile: true, hasTouch: true });
const mobile = await phone.newPage();
await mobile.goto(page.url());
await mobile.getByText("No model wrote this answer").waitFor();
await mobile.getByTestId("shown-excerpts").last().scrollIntoViewIfNeeded();
check("phone width: no horizontal page scroll",
  await mobile.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
await mobile.screenshot({ path: join(shots, "ex-04-mobile-dark.png") });
await mobile.getByTestId("explained-source").first().scrollIntoViewIfNeeded();
await mobile.screenshot({ path: join(shots, "ex-05-mobile-explained.png") });

await browser.close();
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
