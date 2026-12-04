import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {camera, rasterize, retinalSchedule, seededDraw} from '../.worldmodel-build/index.js';
import {digest, packFrame} from './retinal-replay.mjs';

const [output, featureDirectory] = process.argv.slice(2);
if (!output) throw new Error('Pass the optical audit JSON output path.');
const pitch = camera.extent / camera.resolution;
const lo = camera.minX, hi = camera.maxY;
const square = [{x: lo, y: lo}, {x: hi, y: lo}, {x: hi, y: hi}, {x: lo, y: hi}];
const signal = 221 - 24;
const ordinary = [0, 0];
const clamp = x => Math.min(1, Math.max(0, x));

function clip(poly, vector, threshold) {
  const result = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const u = vector[0] * a.x + vector[1] * a.y - threshold;
    const v = vector[0] * b.x + vector[1] * b.y - threshold;
    if (u >= 0) result.push(a);
    if ((u >= 0) !== (v >= 0)) {
      const t = u / (u - v);
      result.push({x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y)});
    }
  }
  return result;
}

function scene(normal, intercept, width) {
  const polygon = clip(square, normal, intercept - (width ?? 0) / 2);
  return [{gray: 221, polygon: width ? clip(polygon, normal.map(n => -n), -intercept - width / 2) : polygon}];
}

// Area of a square pixel to one side of an oriented line, in pixel units.
function areaAbove(center, intercept, normal) {
  const [a, b] = normal.map(Math.abs).sort((a, b) => b - a);
  const t = intercept - center + (a + b) / 2;
  if (b < 1e-9) return clamp(1 - t / a);
  if (t <= 0) return 1;
  if (t >= a + b) return 0;
  const squarePositive = x => Math.max(x, 0) ** 2;
  return clamp(1 - (squarePositive(t) - squarePositive(t - a) - squarePositive(t - b)) / (2 * a * b));
}

function estimate(images, offsets, normal, anchor, width) {
  const data = [];
  for (const [i, image] of images.entries()) {
    const [dx, dy] = offsets[i];
    for (let row = 12; row < 52; row++) for (let col = 12; col < 52; col++) {
      const x = lo + (col + .5 + dx) * pitch, y = hi - (row + .5 + dy) * pitch;
      const center = (normal[0] * x + normal[1] * y - anchor) / pitch;
      if (Math.abs(center) < 2) data.push([center, (image[row * 64 + col] - 24) / signal]);
    }
  }
  let bestError = Infinity, best = 0;
  const thickness = (width ?? 0) / pitch;
  for (let i = -70; i <= 70; i++) {
    const candidate = i / 100;
    let squared = 0;
    for (const [center, observed] of data) {
      const predicted = areaAbove(center, candidate - thickness / 2, normal)
        - (width ? areaAbove(center, candidate + thickness / 2, normal) : 0);
      squared += (observed - predicted) ** 2;
    }
    if (squared < bestError) { bestError = squared; best = candidate; }
  }
  return anchor + best * pitch;
}

const measures = {ordinary: [], identical: [], displaced: []};
const resolution = 256;
for (const [n, degrees] of [0, 15, 30, 45, 60, 75, 90, 125].entries()) {
  const theta = degrees * Math.PI / 180;
  const normal = [Math.cos(theta), Math.sin(theta)];
  const anchor = (normal[0] + normal[1]) * .5;
  for (const [j, phase] of [-.41, -.23, -.04, .17, .36].entries()) {
    for (const width of [undefined, .72 * pitch]) {
      const edge = anchor + phase * pitch;
      const faces = scene(normal, edge, width);
      const reference = rasterize(faces, ordinary, resolution, 16);
      const base = rasterize(faces, ordinary);
      const offsets = retinalSchedule(17 + Number(Boolean(width)), n * 5 + j);
      const inputs = {ordinary: [[base], [ordinary]], identical: [Array(4).fill(base), Array(4).fill(ordinary)],
        displaced: [offsets.map(offset => rasterize(faces, offset)), offsets]};
      for (const [name, [images, phases]] of Object.entries(inputs)) {
        const fit = estimate(images, phases, normal, anchor, width);
        const reconstructed = rasterize(scene(normal, fit, width), ordinary, resolution, 16);
        let error = 0;
        for (let i = 0; i < reference.length; i++) error += ((reference[i] - reconstructed[i]) / 255) ** 2;
        measures[name].push({feature: width ? 'strip' : 'edge', degrees, phase, localization: Math.abs(fit - edge) / pitch,
          reconstruction: error / reference.length});
      }
    }
  }
}
function aggregate(rows) {
  return {trials: rows.length, localizationMAEPixels: rows.reduce((sum, row) => sum + row.localization, 0) / rows.length,
    reconstructionMSE: rows.reduce((sum, row) => sum + row.reconstruction, 0) / rows.length};
}
const result = {camera, referenceResolution: resolution, referenceSamplesPerAxis: 16,
  estimator: 'known-orientation edge or strip with unknown subpixel translation, fit by pixel area',
  metrics: Object.fromEntries(Object.entries(measures).map(([name, rows]) => [name, {
    ...aggregate(rows), edge: aggregate(rows.filter(row => row.feature === 'edge')), strip: aggregate(rows.filter(row => row.feature === 'strip')),
  }])), trials: measures};
await writeFile(output, JSON.stringify(result, null, 2), {flag: 'wx'});
console.log(JSON.stringify(result.metrics));

if (featureDirectory) {
  await mkdir(featureDirectory);
  const featureFiles = {};
  const angles = [0, 15, 30, 45, 60, 75, 90, 125];
  for (const [split, seed, count] of [['calibration', 7667, 64], ['test', 1877, 32]]) {
    const draw = seededDraw(seed);
    const features = [], rows = [], alternate = [];
    for (const kind of ['edge', 'strip']) for (const degrees of angles) {
      const theta = degrees * Math.PI / 180;
      const normal = [Math.cos(theta), Math.sin(theta)];
      for (let i = 0; i < count; i++) {
        const anchor = [.5 + pitch * Math.floor(13 * draw() - 6), .5 + pitch * Math.floor(13 * draw() - 6)];
        const phase = draw() - .5;
        const intercept = normal[0] * anchor[0] + normal[1] * anchor[1] + phase * pitch;
        const faces = scene(normal, intercept, kind === 'strip' ? .72 * pitch : undefined);
        const frame = offsets => packFrame({available: true, offsets,
          pixels: Buffer.concat(offsets.map(offset => Buffer.from(rasterize(faces, offset))))});
        const index = rows.length;
        features.push(frame(retinalSchedule(seed, index)));
        if (split === 'test') alternate.push(frame(retinalSchedule(seed ^ 0x123ea2, index)));
        rows.push({kind, degrees, anchor, normal, phase});
      }
    }
    const bytes = Buffer.concat(features);
    await writeFile(join(featureDirectory, split + '.bin'), bytes, {flag: 'wx'});
    featureFiles[split] = {rows, sha256: digest(bytes)};
    if (alternate.length) {
      const data = Buffer.concat(alternate);
      await writeFile(join(featureDirectory, 'test-alternate.bin'), data, {flag: 'wx'});
      featureFiles[split].alternateSha256 = digest(data);
    }
  }
  await writeFile(join(featureDirectory, 'manifest.json'), JSON.stringify(featureFiles), {flag: 'wx'});
}
