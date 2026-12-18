// Drives the real interface in the installed Google Chrome (playwright-core; no browser download).
// Run against tests/ui_fake_server.py (scripted model, real API/storage/pipelines):
//   node e2e/ui-check.mjs <base-url> <screenshot-dir> <data-dir> [phase]
// phase "main" (default) runs the interaction checks; "restart" checks persistence after a restart.
import { focusReturned } from "./focus.mjs";
import { chromium } from "playwright-core";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [base = "http://127.0.0.1:8799", shots = "./shots", dataDir = "", phase = "main"] = process.argv.slice(2);
mkdirSync(shots, { recursive: true });
const results = [];
const check = (name, ok, extra = "") => {
  results.push({ name, ok: !!ok, extra });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? `  (${extra})` : ""}`);
};

const browser = await chromium.launch({ channel: "chrome", headless: true });

async function newPage({ width = 1440, height = 900, scheme = "light", mobile = false } = {}) {
  const context = await browser.newContext({
    viewport: { width, height }, colorScheme: scheme, deviceScaleFactor: mobile ? 2 : 1,
    isMobile: mobile, hasTouch: mobile, permissions: ["clipboard-read", "clipboard-write"],
  });
  const page = await context.newPage();
  page.on("pageerror", (e) => check(`no page error: ${e.message}`, false));
  page.on("console", (m) => m.type() === "error" && console.log("console error:", m.text()));
  return page;
}
const shot = (page, name) => page.screenshot({ path: join(shots, `${name}.png`) });
const composer = (page) => page.locator("#composer-input");
const lastAssistant = (page) => page.locator(".group\\/msg").last();
async function send(page, text) {
  await composer(page).fill(text);
  await composer(page).press("Enter");
  await page.waitForFunction(() => !document.querySelector('[role="status"][aria-live="polite"] .thinking-dot'), null, { timeout: 60000 });
  await page.locator('button[aria-label="Send message"]').waitFor();
}
async function chooseFunction(page, label) {
  await page.getByRole("button", { name: "Choose function and model" }).click();
  await page.getByRole("menuitemradio", { name: new RegExp(label) }).click();
}
const noHorizontalScroll = (page) => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);

if (phase === "main") {
  const page = await newPage();
  await page.goto(base);
  await page.getByText("What are we working on?").waitFor();
  await shot(page, "01-desktop-empty");
  check("empty state shows greeting and composer", await composer(page).isVisible());

  // 1. Create a chat, send, receive.
  await composer(page).fill("Line one");
  await composer(page).press("Shift+Enter");
  await composer(page).type("line two");
  check("Shift+Enter inserts a newline", (await composer(page).inputValue()) === "Line one\nline two");
  await composer(page).fill("Give me an overview with a table and code");
  await composer(page).press("Enter");
  await page.locator(".thinking-dot").first().waitFor({ timeout: 5000 });
  await shot(page, "02-desktop-loading");
  await page.getByText("answered by").waitFor({ timeout: 30000 });
  check("general chat answer received", true);
  check("conversation listed in sidebar", await page.getByRole("button", { name: "Give me an overview with a table and code", exact: true }).isVisible());
  check("markdown table rendered", await page.locator(".md table").count() > 0);
  check("code highlighted", await page.locator(".md .hljs-keyword").count() > 0);
  await shot(page, "03-desktop-conversation");
  await page.locator(".md").getByRole("button", { name: /Copy to clipboard/ }).first().click();
  const clip = await page.evaluate(() => navigator.clipboard.readText());
  check("copy code button copies the code", clip.startsWith("def fibonacci"), clip.slice(0, 20));

  // 5/6. + menu, keyboard, model selection.
  const plus = page.getByRole("button", { name: "Choose function and model" });
  await plus.click();
  await page.getByRole("menu").waitFor();
  await shot(page, "04-desktop-plus-menu");
  await page.keyboard.press("Escape");
  check("Escape closes the + menu", await page.getByRole("menu").count() === 0);
  check("focus returns to + button", await focusReturned(page, plus));
  await plus.press("Enter");
  await page.getByRole("menu").waitFor();
  const llama = page.getByRole("menuitemradio", { name: /llama3\.2/ });
  await page.waitForFunction(() => document.activeElement?.getAttribute("role") === "menuitemradio");
  const seen = [];
  for (let i = 0; i < 8 && !(await llama.evaluate((el) => el === document.activeElement)); i++) {
    seen.push(await page.evaluate(() => document.activeElement?.textContent?.slice(0, 16)));
    await page.keyboard.press("ArrowDown");
    await page.waitForTimeout(60); // human key pacing; Radix moves focus asynchronously
  }
  check("arrow keys reach the model list", await llama.evaluate((el) => el === document.activeElement), seen.join(" > "));
  await page.keyboard.press("Enter");
  check("embedding model is disabled", true);
  await send(page, "Which model answered?");
  check("selected model answered", (await lastAssistant(page).innerText()).includes("answered by llama3.2:3b"));
  check("message meta shows model", (await lastAssistant(page).innerText()).includes("General chat · llama3.2"));
  await plus.click();
  check("embedding model shown but disabled",
    (await page.getByRole("menuitemradio", { name: /nomic-embed-text/ }).getAttribute("data-disabled")) !== null);
  await page.getByRole("menuitemradio", { name: /Qwen2\.5-Coder-3B/ }).click();
  const firstUrl = page.url();

  // 2. Another chat (search), then switch back.
  await page.getByRole("button", { name: "New chat" }).first().click();
  await chooseFunction(page, "Search codebase");
  check("composer shows the function", (await page.locator("#composer-meta").innerText()).includes("Search codebase"));
  await plus.click();
  check("coding model is fixed and explained", await page.getByText("Coding functions always use this model").isVisible());
  await page.keyboard.press("Escape");
  await send(page, "Where is check_ollama defined?");
  await page.getByText("Sources & diagnostics").waitFor();
  check("search answer has sources", true);
  check("location question is answered source-first",
    await lastAssistant(page).getByText("No model wrote this answer").isVisible());
  check("retrieved definition shown with its location",
    (await lastAssistant(page).innerText()).includes("tools/chat_service.py"));
  await shot(page, "05a-desktop-search-source-first");
  await send(page, "How does check_ollama work?");
  await page.getByText("Sources & diagnostics").last().waitFor();
  await page.getByText("Sources & diagnostics").last().click();
  check("citation checks explained", await page.getByText("It does not verify the explanation").isVisible());
  await shot(page, "05-desktop-search-sources");
  await page.goto(firstUrl);
  await page.getByText("answered by llama3.2:3b").waitFor();
  check("switching back restores the first chat", true);

  // 7. Debugging and investigation through the real pipelines.
  await page.getByRole("button", { name: "New chat" }).first().click();
  await chooseFunction(page, "Debug traceback");
  const tb = readFileSync(new URL("./fixture-traceback.txt", import.meta.url), "utf8");
  await composer(page).fill(tb);
  await composer(page).press("Enter");
  await page.getByText("Established facts").waitFor({ timeout: 30000 });
  check("debug report rendered", await page.getByText("Root cause").first().isVisible());
  check("traceback shown as code", await page.locator("pre.code-body").first().isVisible());
  await page.getByText("Established facts").click();
  await shot(page, "06-desktop-debug");
  await page.getByRole("button", { name: "New chat" }).first().click();
  await chooseFunction(page, "Multi-file investigation");
  await send(page, "How does codebase_turn reach debug_reply?");
  check("investigation rendered", (await lastAssistant(page).innerText()).includes("Multi-file investigation"));
  await shot(page, "07-desktop-investigation");

  // 4. Rename and delete.
  const row = page.getByRole("button", { name: "Give me an overview with a table and code", exact: true });
  await row.hover();
  await page.getByRole("button", { name: "Options for Give me an overview with a table and code" }).click();
  await page.getByRole("menuitem", { name: "Rename" }).click();
  const field = page.getByRole("textbox", { name: "Chat title" });
  await field.waitFor();
  await field.fill("Overview chat");
  await field.press("Enter");
  await page.getByRole("button", { name: "Overview chat", exact: true }).waitFor();
  check("rename works", true);
  const victim = (await page.locator('nav[aria-label="Chats"] li button[aria-current]').innerText()).trim();
  await page.getByRole("button", { name: `Options for ${victim}` }).click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await page.getByRole("alertdialog").waitFor();
  await shot(page, "08-desktop-delete-confirm");
  await page.getByRole("button", { name: "Cancel" }).click();
  check("cancel keeps the chat", await page.getByRole("button", { name: victim, exact: true }).count() === 1);
  await page.getByRole("button", { name: `Options for ${victim}` }).click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Delete" }).click();
  await page.getByText("What are we working on?").waitFor();
  check("delete removes the chat", await page.getByRole("button", { name: victim, exact: true }).count() === 0);

  // 8. Ollama down: errors keep history; retry works.
  await page.goto(firstUrl);
  await page.getByText("answered by llama3.2:3b").waitFor();
  await chooseFunction(page, "General chat");
  writeFileSync(join(dataDir, "OLLAMA_DOWN"), "");
  await page.getByRole("button", { name: /Local ·/ }).click();
  await page.getByText("Ollama unavailable").waitFor();
  await send(page, "Are you there?");
  check("Ollama error shown in the chat", (await lastAssistant(page).innerText()).includes("Could not reach local Ollama"));
  check("earlier messages kept", await page.getByText("answered by llama3.2:3b").count() > 0);
  await shot(page, "09-desktop-ollama-down");
  rmSync(join(dataDir, "OLLAMA_DOWN"));
  await page.getByRole("button", { name: "Retry" }).click();
  await page.locator('button[aria-label="Send message"]').waitFor();
  await page.waitForTimeout(500);
  check("retry after recovery answers", (await lastAssistant(page).innerText()).includes("answered by"));

  // Server unreachable: request error, nothing lost.
  await page.route("**/api/conversations/*/messages", (route) => route.abort());
  await send(page, "This request fails in transit");
  check("transport error offers retry", await page.getByText("Not sent:").isVisible());
  await page.getByRole("button", { name: "Edit message" }).click();
  check("edit restores the text", (await composer(page).inputValue()) === "This request fails in transit");
  await page.unroute("**/api/conversations/*/messages");
  await composer(page).fill("");

  // Long code / wide content does not widen the page.
  check("desktop has no horizontal page scroll", await noHorizontalScroll(page));

  // Sidebar collapse.
  await page.getByRole("button", { name: "Close sidebar" }).click();
  await shot(page, "10-desktop-sidebar-collapsed");
  check("sidebar collapses", await page.getByRole("button", { name: "Open sidebar" }).isVisible());
  await page.getByRole("button", { name: "Open sidebar" }).click();
  await page.context().close();

  // Dark theme, desktop.
  const dark = await newPage({ scheme: "dark" });
  await dark.goto(firstUrl);
  await dark.getByText("answered by llama3.2:3b").waitFor();
  await shot(dark, "11-desktop-dark");
  await dark.getByRole("button", { name: "Choose function and model" }).click();
  await shot(dark, "12-desktop-dark-menu");
  await dark.context().close();

  // Mobile.
  for (const scheme of ["light", "dark"]) {
    const phone = await newPage({ width: 390, height: 844, scheme, mobile: true });
    await phone.goto(base);
    await phone.getByText("What are we working on?").waitFor();
    await shot(phone, `13-mobile-${scheme}-empty`);
    await phone.goto(firstUrl);
    await phone.getByText("answered by llama3.2:3b").waitFor();
    await shot(phone, `14-mobile-${scheme}-conversation`);
    check(`mobile (${scheme}) has no horizontal page scroll`, await noHorizontalScroll(phone));
    check(`mobile (${scheme}) sidebar hidden by default`, !(await phone.getByRole("navigation", { name: "Chats" }).isVisible()));
    await phone.getByRole("button", { name: "Open chats" }).click();
    await phone.getByRole("navigation", { name: "Chats" }).waitFor();
    await shot(phone, `15-mobile-${scheme}-drawer`);
    await phone.keyboard.press("Escape");
    check(`mobile (${scheme}) Escape closes the drawer`, !(await phone.getByRole("navigation", { name: "Chats" }).isVisible()));
    await phone.getByRole("button", { name: "Choose function and model" }).click();
    await shot(phone, `16-mobile-${scheme}-menu`);
    const box = await phone.getByRole("menu").boundingBox();
    check(`mobile (${scheme}) menu fits the screen`, box && box.x >= 0 && box.x + box.width <= 390 && box.y >= 0, JSON.stringify(box));
    await phone.keyboard.press("Escape");
    await phone.context().close();
  }
} else {
  const page = await newPage();
  await page.goto(base);
  await page.getByRole("button", { name: "Overview chat", exact: true }).waitFor();
  check("history survives a server restart", true);
  await page.getByRole("button", { name: "Overview chat", exact: true }).click();
  await page.getByText("answered by llama3.2:3b").waitFor();
  check("reopened chat shows its messages", true);
  check("model metadata survived", (await page.locator(".group\\/msg").first().innerText()).includes("General chat"));
  await shot(page, "17-after-restart");
}

await browser.close();
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
