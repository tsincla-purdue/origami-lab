import {readFile} from 'node:fs/promises';
import {expect, test} from '@playwright/test';

test('disposable pursuit viewer pauses before action and outcome', async ({page}) => {
  const html = await readFile(new URL('../docs/encounters/pursuit.html', import.meta.url), 'utf8');
  await page.setContent(html);
  const select = page.getByLabel('Offer');
  await select.selectOption({label: await select.locator('option').filter({hasText: 'M00008'}).first().innerText()});
  await expect(page.locator('#source')).toContainText('touch → view');
  await expect(page.locator('#title')).toContainText('804');
  await expect(page.locator('#before')).toContainText('recall');
  await page.getByText('Next', {exact:true}).click();
  await expect(page.locator('#title')).toContainText('805');
  await expect(page.locator('#before')).toContainText('0.00552');
  await expect(page.locator('#answer')).toBeHidden();
  await page.getByText('Reveal choice').click();
  await expect(page.locator('#answer')).toContainText('0.47748');
  await expect(page.locator('#answer')).not.toContainText('Observed');
  await page.getByText('Reveal consequence').click();
  await expect(page.locator('#answer')).toContainText('0.47816');
  await expect(page.locator('#answer')).toContainText('0.00715');
  await expect(page.locator('canvas')).toBeVisible();
});

test('scripted timeline shows release and realization on the fourth check', async ({page}) => {
  await page.setContent(await readFile(new URL('../docs/encounters/pursuit-scripted.html', import.meta.url), 'utf8'));
  await expect(page.locator('#meta')).toContainText('artificial inputs');
  for (const [offer, message] of [['101', 'two surprising consequences'], ['111', 'recovering the target']]) {
    const choice = page.locator('option').filter({hasText: offer});
    await page.selectOption('select', {label: await choice.innerText()});
    for (let i = 0; i < 3; i++) await page.click('#next');
    await expect(page.locator('#before')).toContainText('3 checks');
    await page.click('#reveal');
    await page.click('#reveal');
    await expect(page.locator('#answer')).toContainText(message);
  }
});
