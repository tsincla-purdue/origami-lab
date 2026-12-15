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
  const counts = data.thought.counts;
  const kind = data.thought.mode === 'shadow' ? 'Hypothetical' : 'Live';
  const later = data.thought.rows.find((r) => r.decision === start.decision + 1);
  if (process.argv[3]) {
    const report = JSON.parse(await readFile(process.argv[3], 'utf8'));
    assert.deepEqual(Object.keys(counts).sort(), Object.keys(report.counts).sort());
    for (const [key, value] of Object.entries(counts))
      assert(Math.abs(value - report.counts[key]) < 1e-10, key);
    assert.equal(report.sustained.kind, kind === 'Live' ? 'actual' : 'hypothetical');
    assert.equal(report.sustained.seeded, counts.seed);
    assert.equal(report.sustained.registered, counts.registered);
    assert.equal(report.sustained.count, counts['registered/sustained']);
    assert.equal(report.sustained.strict, counts['registered/strict']);
    assert.equal(report.sustained.direct, counts['registered/direct']);
    assert.equal(report.archivedChoices.changes.length, 0);
  }
  const paused = await panel.innerText();
  assert.match(paused, /Paused before selection/);
  assert(paused.includes(kind + ' changed winners 0'));
  assert(paused.includes('Sustained 0 of ' + counts.seed + ' seeded threads'));
  assert(paused.includes('0 of ' + counts.registered + ' registered'));
  assert(!paused.includes('Pre-choice baseline'));
  assert(!(await panel.innerText()).includes('Prediction ·'));
  await reveal.click();
  let text = await panel.innerText();
  assert(text.includes(start.choice.cue + ' → ' + start.choice.id));
  assert(text.includes('score ' + start.choice.score.toFixed(4)));
  assert(text.includes(start.after.A.mask.join(' + ')));
  assert(text.includes('sheet ' + start.after.A.sheet));
  assert(text.includes('Registered ' + start.registration.case.id));
  assert(!text.includes('Pre-choice baseline'));
  await page.keyboard.press('Space');
  assert.equal(later.baseline.promotion, start.decision);
  assert.equal(later.baseline.id, start.registration.case.id);
  assert((await panel.innerText()).includes('Pre-choice baseline for ' + later.baseline.id));
  assert((await panel.innerText()).includes('control ' + (later.baseline.other?.id || 'unmatched')));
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
  // Inject positive changes only in the in-memory viewer fixture.
  start.incoming = { kind: 'associative', id: start.choice.id };
  start.overlap = true;
  start.reminder = true;
  start.after.A.directAt = start.decision;
  start.physical.changed = true;
  start.physical.live = kind === 'Live';
  counts['promoted/' + (kind === 'Live' ? 'live' : 'shadow')] = 2;
  counts['registered/sustained'] = 1;
  counts['registered/direct'] = 1;
  counts.overlap = 1;
  start.compatible = false;
  start.direct = true;
  start.resolution = [
    {
      decision: 42,
      outcome: 'miss',
      control: 'unmatched',
      sustained: true,
      strict: false,
      direct: true,
      changes: 2,
    },
  ];
  for (const [matched, label, checked] of [
    [null, 'unknown', 1],
    [true, 'yes', 8],
    [false, 'no', 8],
  ]) {
    start.recentCue = {
      matched,
      checked,
      expected: 8,
      missing: matched == null ? [1, 2, 3, 4, 5, 6, 7] : [],
      matches: matched ? [8] : [],
    };
    await open(render());
    assert(!(await panel.innerText()).includes(start.choice.id + ' · direct reminder'));
    await reveal.click();
    text = await panel.innerText();
    assert(text.includes(kind + ' changed winners 2'));
    assert(text.includes('Sustained 1 of ' + counts.seed + ' seeded threads'));
    assert(text.includes('1 of ' + counts.registered + ' registered'));
    assert(text.includes('Strict 0 · Registered with direct reminders 1 · Same-tick overlaps 1'));
    assert(text.includes('Recent cue match · ' + label + ' · ' + checked + ' of 8 checked'));
    if (matched == null) assert(text.includes('unchecked decisions 1, 2, 3, 4, 5, 6, 7'));
    assert(text.includes('Current cue match · no · direct reminder · yes'));
    assert(text.includes('Recall and association reached ' + start.choice.id + ' together'));
    assert(text.includes('Direct reminder at decision ' + start.decision));
    assert(text.includes('sustained yes · strict no · direct reminder yes'));
  }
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
