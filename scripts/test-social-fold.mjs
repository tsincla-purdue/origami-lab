/** A representative folded-paper gesture through the actual private pilot. */
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright';

const [port, secretFile, screenshot] = process.argv.slice(2);
if (!port || !secretFile) throw new Error('Provide a disposable pilot port and secret file.');
const browser = await chromium.launch({executablePath:process.env.ORIGAMI_CHROMIUM_PATH});
try {
  const page=await browser.newPage();
  await page.goto(`http://127.0.0.1:${Number(port)}`);
  await page.getByLabel('Pilot access key').fill((await readFile(secretFile,'utf8')).trim());
  await page.getByRole('button',{name:'Sign in'}).click();
  await page.getByRole('button',{name:'Invite Clydie to play'}).click();
  await page.waitForFunction(() => document.querySelector('#status').value.startsWith('Your turn'));
  await page.getByLabel('Drag',{exact:true}).check();
  const canvas=await page.locator('canvas').boundingBox();
  const at=(x,y)=>[canvas.x+(x+1)*canvas.width/3,canvas.y+(2-y)*canvas.height/3];
  async function drag(from,to) {
    await page.mouse.move(...at(...from));
    await page.mouse.down();
    await page.mouse.move(...at(...to),{steps:16});
    await page.mouse.up();
  }
  // A legal interior grasp should fail. It uses exactly the same physical path as the corner.
  await drag([.43,.48],[.51,.54]);
  await page.waitForFunction(() => document.querySelector('#status').value.startsWith('Your turn') &&
    Number(document.querySelector('#moves').textContent) === 9);
  await drag([1,0],[.02,.007]);
  await page.waitForFunction(() => document.querySelector('#feedback').textContent.includes('accepted'));
  if (screenshot) await page.screenshot({path:screenshot});
  await page.getByRole('button',{name:'Leave turn'}).click();
  console.log('Browser corner drag produced a verified accepted material operation after an attempted interior grasp.');
} finally { await browser.close(); }
