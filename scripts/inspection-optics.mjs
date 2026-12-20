// Evaluator only. Synthetic displacement sweeps cannot be used as a live sensor.
import {camera, rasterize, retinalSchedule} from '../.worldmodel-build/index.js';

const center = {x:.5, y:.5};
const edge = x => [{gray:153, polygon:[{x,y:.5},{x:x+.1,y:.5},{x:x+.1,y:.6},{x,y:.6}]}];
const rms = (a,b) => Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0)/a.length);
function image(x, scale, seed) {
  const extent = camera.extent/scale;
  const view = {extent,minX:center.x-extent/2,maxY:center.y+extent/2};
  const offsets = retinalSchedule(seed,0);
  return offsets.flatMap(o=>Array.from(rasterize(edge(x),o,64,8,view)));
}
const enlarged = pixels => pixels.map((_,i) => Math.floor(i/4096)*4096 +
  (28+Math.floor(i%4096/512))*64+28+Math.floor(i%64/8)).map(i=>pixels[i]);
const measurements={};
for (const scale of [1,2,4,8,'enlarged']) {
  const sample = (x,seed=17) => scale==='enlarged'?enlarged(image(x,1,seed)):image(x,scale,seed);
  const ref=sample(.5);
  measurements[scale]={offsetRms:rms(ref,sample(.5,18)),fineShiftRms:rms(ref,sample(.5001)),
    shiftRms:rms(ref,sample(.508))};
}
console.log(JSON.stringify(measurements,null,2));
