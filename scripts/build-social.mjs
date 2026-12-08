import {fileURLToPath} from 'node:url';
import {build} from 'vite';
const root = new URL('../',import.meta.url);
await build({root:fileURLToPath(new URL('src/social/',root)), configFile:fileURLToPath(new URL('vite.config.mjs',root)),
  base:'/', build:{outDir:fileURLToPath(new URL('.social-build/',root)),emptyOutDir:true,cssCodeSplit:false,
    rolldownOptions:{output:{entryFileNames:'pilot.js', assetFileNames:'pilot.[ext]'}}}});
