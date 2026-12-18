import { errors } from "playwright-core";

// Radix restores focus asynchronously after menu unmount.
export async function focusReturned(page, trigger, timeout = 1000) {
  const element = await trigger.elementHandle({ timeout });
  try {
    const result = await page.waitForFunction(el => document.activeElement === el, element, { timeout });
    await result.dispose();
    return true;
  } catch (error) {
    if (error instanceof errors.TimeoutError) return false;
    throw error;
  } finally {
    await element.dispose();
  }
}
