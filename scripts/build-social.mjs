import {copyFile,mkdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const root = new URL('../',import.meta.url);
const directory = new URL('.social-build/',root);
await mkdir(directory,{recursive:true});
await Promise.all(['index.html','pilot.css','pilot.js'].map(name =>
  copyFile(new URL('src/social/'+name,root),fileURLToPath(new URL(name,directory)))));
