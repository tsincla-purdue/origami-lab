import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

const browser = await chromium.launch({ executablePath: process.env.ORIGAMI_CHROMIUM_PATH });
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 1366, height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => {
    errors.push(e);
    console.error(e);
  });
  page.setDefaultTimeout(3000);
  for (const file of process.argv.slice(2)) {
    const open = async (hash = '') => {
      if (process.env.OFFLINE_CONTENT) {
        await page.goto('about:blank' + hash);
        await page.reload();
        await page.setContent(await readFile(file, 'utf8'));
      } else {
        await page.goto(pathToFileURL(file).href + hash);
        await page.reload();
      }
    };
    await open();
    assert.deepEqual(errors, []);
    const card = page.locator('.card[aria-current=true]');
    if (!(await card.count())) {
      assert.match(await page.locator('#detail').innerText(), /No memories/);
      continue;
    }
    await card.click();
    if (!(await page.locator('#reveal').count())) continue;
    const html = await readFile(file, 'utf8');
    const data = JSON.parse(html.match(/<script id="snapshot" type="application\/json">([^<]+)<\/script>/)[1]);
    if (data.calibration) assert.ok((await page.locator('#meta').innerText()).includes(data.calibration));
    const [id, start] = new URL(page.url()).hash.slice(1).split('/');
    const item = data.items.find((m) => m.id === decodeURIComponent(id));
    const event = item.events.find((e) => e.start === Number(start));
    const row = event.rows[Number(await page.locator('#range1').inputValue())];
    assert.equal(await page.locator('#choice h2').innerText(), 'Choice ' + row.decision);
    assert.equal(
      await page.locator('#choice tr').nth(3).locator('td').nth(6).innerText(),
      row.winners[2].augmented.toFixed(4),
    );
    assert.equal(await page.locator('.panel details[open]').count(), 0);
    assert.equal(await page.locator('img').count(), 0);
    assert.equal(await page.locator('#ending').count(), 0);
    const decision = await page.locator('#choice h2').innerText();
    const hash = new URL(page.url()).hash;
    await page.locator('#reveal').click();
    assert.match(await page.locator('#ending').innerText(), /Recall/);
    if (event.outcome) {
      const ending = await page.locator('#ending').innerText();
      assert.ok(ending.includes(event.outcome) && ending.includes(event.reason));
      if (event.id === 'M00004' && event.start === 542 && data.arm === 'full') {
        if (data.calibration === 'stage282-touch-v2') {
          assert.match(ending, /maintenance .*stalled after action 544 .*already present touch, vision .*recovered none/);
        } else {
          assert.match(ending, /complete .*after action 543 .*already present vision .*recovered touch/);
        }
      }
    }
    await page.keyboard.press('ArrowRight');
    if (data.scripted) {
      assert.match(await page.locator('#sense1').innerText(), /4\/0 · Blind/);
      assert.match(await page.locator('#reason').innerText(), /Spontaneous/);
    }
    await page.keyboard.press('Shift+ArrowRight');
    assert.equal(new URL(page.url()).hash, hash);
    await open(hash);
    assert.equal(await page.locator('#choice h2').innerText(), decision);
    if (data.scripted) {
      await page.locator('#filter').selectOption({ label: 'miss' });
      assert.equal(await page.locator('.card').count(), 1);
      await page.locator('.card').first().click();
      await page.locator('#reveal').click();
      assert.match(await page.locator('#ending').innerText(), /miss .*stalled/);
    }
    await page.locator('#filter').selectOption({ label: 'never recalled' });
    if (await page.locator('.card').count()) {
      await page.locator('.card').first().click();
      assert.match(await page.locator('#gap').innerText(), /Never recalled/);
    }
    assert.deepEqual(errors, []);
  }
} finally {
  await browser.close();
}
