import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const browser = await chromium.launch({ executablePath: process.env.ORIGAMI_CHROMIUM_PATH });
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 1360, height: 850 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.setDefaultTimeout(4000);
  const html = await readFile(process.argv[2], 'utf8');
  const match = /<script[^>]*id="snapshot"[^>]*>([\s\S]*?)<\/script>/.exec(html);
  const data = JSON.parse(match[1]);
  const open = async (source) => {
    await page.goto('about:blank');
    await page.setContent(source);
    assert.deepEqual(errors, []);
  };
  await open(html);
  const panel = page.locator('#thought');
  const reveal = page.locator('#reveal33');
  const start = data.thought.rows.find((r) => r.registration) || data.thought.rows.find((r) => r.choice);
  assert.match(await panel.innerText(), /Paused before selection/);
  assert(!(await panel.innerText()).includes('Prediction ·'));
  await reveal.click();
  let text = await panel.innerText();
  assert(text.includes(start.choice.cue + ' → ' + start.choice.id));
  assert(text.includes('score ' + start.choice.score.toFixed(4)));
  assert(text.includes(start.after.A.mask.join(' + ')));
  assert(text.includes('sheet ' + start.after.A.sheet));
  await page.keyboard.press('Space');
  assert((await panel.innerText()).includes('Decision ' + (start.decision + 1) + ' ·'));
  if (process.env.SCREENSHOT) await page.screenshot({ path: process.env.SCREENSHOT });
  await panel.getByText('Source movement', { exact: false }).first().click();
  assert(await page.locator('main').isVisible());
  await page.getByRole('button', { name: 'Thought', exact: true }).click();
  await page.keyboard.press('ArrowRight');
  assert((await panel.innerText()).includes('Decision ' + (start.decision + 1)));
  await panel.locator('select').selectOption({ label: 'Quiet' });
  await reveal.click();
  assert.match(await panel.innerText(), /Quiet · no association/);
  const render = () => html.replace(match[1], () => JSON.stringify(data).replaceAll('<', '\\u003c'));
  start.after.A.id = '<img src=x onerror=alert(1)></script>';
  data.thought.frames = {};
  await open(render());
  await reveal.click();
  text = await panel.innerText();
  assert(
    text.includes(start.after.A.id) && text.includes('Source evicted') && text.includes('frame missing'),
  );
  assert.equal(await panel.locator('img').count(), 0);
  data.thought.rows = [];
  data.thought.missing = true;
  await open(render());
  assert.match(await panel.innerText(), /Counts retained/);
  assert.deepEqual(errors, []);
  console.log('Offline thought navigation, reveal, source, missing evidence and inert text passed');
} finally {
  await browser.close();
}
