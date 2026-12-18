import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import test from "node:test";
import { focusReturned } from "./focus.mjs";

test("focus on another button cannot satisfy the restoration check", async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage();
    await page.setContent("<button>Trigger</button><button>Other</button>");
    const trigger = page.getByText("Trigger");
    await trigger.focus();
    await page.getByText("Other").focus();
    assert.equal(await focusReturned(page, trigger), false);
    await trigger.focus();
    assert.equal(await focusReturned(page, trigger), true);
  } finally {
    await browser.close();
  }
});
