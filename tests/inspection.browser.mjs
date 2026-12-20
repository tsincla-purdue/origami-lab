import {test,expect} from '@playwright/test';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';

test('inspect a folded edge without lifting, then open and trace the retained crease', async ({page}, info) => {
  const file=info.outputPath('look.html');
  execFileSync(process.execPath,['scripts/inspection-viewer.mjs',file]);
  await page.setContent(await readFile(file, 'utf8'));
  const sense=page.locator('#sense');
  await expect(sense).toContainText('2 facets');
  await expect(page.locator('#meta')).toContainText('tracing');
  const prior=await sense.textContent();
  await page.getByRole('button',{name:'Take a copy',exact:true}).click();
  await page.getByRole('button',{name:'Begin inspection',exact:true}).click();
  await expect(sense).toHaveText(prior);
  await expect(page.locator('#count')).toContainText('5 physical');
  await page.getByLabel('Hand tool').selectOption('move');
  const box=await page.locator('#geometry').boundingBox();
  const point=(x,y)=>[box.x+box.width*(x+.25)/1.5,box.y+box.height*(1.25-y)/1.5];
  await page.mouse.click(...point(0,.44));
  await expect(page.locator('#meta')).toContainText('tracing');
  await expect(sense).toContainText('edge');
  await page.getByRole('button',{name:'End inspection',exact:true}).click();
  await page.getByRole('button',{name:'Release',exact:true}).click();
  await page.getByRole('button',{name:'Pull open',exact:true}).click();
  await expect(sense).toContainText('under tension');
  await expect(page.locator('#switch')).toBeDisabled();
  await page.getByRole('button',{name:'Pull open',exact:true}).click();
  await expect(sense).toContainText('1 facet');
  await expect(sense).toContainText('1 crease');
  await page.getByLabel('Hand tool').selectOption('beginTrace');
  await page.mouse.move(...point(.4,.42));
  await page.mouse.down();
  await page.mouse.move(...point(.5,.42));
  await page.mouse.up();
  await expect(sense).toContainText('crease');
  await page.getByRole('button',{name:'Begin inspection',exact:true}).click();
  await page.getByRole('button',{name:'Return to replay',exact:true}).click();
  await expect(sense).toHaveText(prior);
  await page.getByRole('button',{name:'Next',exact:true}).click();
  await expect(page.locator('#title')).toContainText('Begin inspection');
  await page.getByRole('button',{name:'Next touch'}).click();
  await expect(page.locator('#count')).toContainText('6 physical');
});

// Seed 17 fixture31 trace. The example's first nine choices, move to (0, .5),
// inspect, release. Retain the actual forecasts at 7, 9 and 12 plus all sensor hashes.
test('attribute only scored pre-action looks, including a release that closes the view', async ({page}, info) => {
  const file = info.outputPath('forecast.html');
  execFileSync(process.execPath, ['node_modules/vite/bin/vite.js', 'build', '--ssr',
    'src/worldmodel/index.ts', '--outDir', '.worldmodel-build']);
  execFileSync(process.execPath, ['scripts/inspection-viewer.mjs', file, 'tests/fixtures/inspection-forecast.json']);
  await page.setContent(await readFile(file, 'utf8'));
  const next = async n => {
    await page.getByRole('button', {name:'Next', exact:true}).click();
    await expect(page.locator('#count')).toContainText(n+' choices');
  };
  const loss = page.locator('#loss');
  const hidden = async () => {
    await expect(loss).toContainText('outcome hidden');
    await expect(loss).not.toContainText('Reduction');
    await expect(page.locator('#numbers')).not.toContainText('target');
  };
  await next(6);
  await hidden();
  await next(7);
  await expect(loss).toContainText('Reduction 0.000');
  await expect(page.locator('#numbers')).toContainText('target');
  await next(8);
  await hidden();
  await expect(loss).toContainText('no local input');
  await next(9);
  await expect(loss).toContainText('no local input');
  await expect(loss).not.toContainText('Reduction');
  await expect(loss).not.toContainText('Wide + local');
  await next(10);
  await next(11);
  await hidden();
  await next(12);
  await expect(page.locator('#title')).toContainText('Release · inspection closed');
  await expect(loss).toContainText('Reduction -4.308e-8');
});
