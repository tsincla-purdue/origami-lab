import {readFile, writeFile} from 'node:fs/promises';
import {build} from 'vite';

// Single file, no server, remote dependencies or access to a running hand.
const [output, trace] = process.argv.slice(2);
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const data = trace ? await read(trace) : {seed:17, mode:'script', rows:
  (await read('scripts/inspection-example.json')).map(choice => ({choice}))};
const result = await build({logLevel:'error', build:{write:false,
  lib:{entry:'src/inspection/viewer.ts', name:'Viewer', formats:['iife']}}});
const js = result[0].output.find(item => item.type === 'chunk').code;
const html = await readFile('src/inspection/viewer.html', 'utf8');
await writeFile(output, html.replace('</body>', () =>
  '<script id="record" type="application/json">' + JSON.stringify(data).replaceAll('<','\\u003c') +
  '</script><script>' + js.replace(/<\/script/gi,'<\\/script') + '</script></body>'), {flag:'wx'});
