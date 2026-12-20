import {apply, intersectConvex, type Polygon, type Vec} from '../../vendor/origamio/src/geometry';
import {currentPolygon, isFlipped} from '../../vendor/origamio/src/paper';
import {paperInView, type PaperState} from '../lab/paper-pose';
import {seededDraw} from './controller';

export const camera = Object.freeze({
  resolution: 64, minX: -1.0625, maxY: 2.0625, extent: 3.125, exposures: 4, version: 1,
});

export type Window = {minX: number; maxY: number; extent: number};
export type Offset = readonly [number, number];
export type OpticalFace = {polygon: Polygon; gray: number; marks?: readonly Vec[]; interior?: Polygon};
export type RetinalFrame = {pixels: Uint8Array; offsets: Offset[]; available: boolean};

const background = 24;
const ink = 52;
const dotRadius = .008;
const samples = 8;
const surfaceCache = new WeakMap<PaperState, OpticalFace[]>();

const outlinedCache = new WeakMap<PaperState, OpticalFace[]>();
// An inward band on the original material perimeter. Facet subdivisions add no lines.
const borderWidth = .023;
const interior = [{x: borderWidth, y: borderWidth}, {x: 1 - borderWidth, y: borderWidth},
  {x: 1 - borderWidth, y: 1 - borderWidth}, {x: borderWidth, y: 1 - borderWidth}];

export function surfaces(paper: PaperState, outlined = false): OpticalFace[] {
  const cache = outlined ? outlinedCache : surfaceCache;
  const existing = cache.get(paper);
  if (existing) return existing;
  const state = paperInView(paper);
  const faces = [...state.facets].sort((a, b) => a.z - b.z || a.id - b.id).map(facet => ({
    polygon: currentPolygon(facet),
    gray: isFlipped(facet) ? 153 : 221,
    ...(outlined && {interior: intersectConvex(facet.poly, interior).map(p => apply(facet.transform, p))}),
    // Ink belongs to material. Clip it per face and cover it with nearer paper.
    marks: state.marks?.filter(({point}) => polygonContains(facet.poly, point))
      .map(({point}) => apply(facet.transform, point)),
  }));
  cache.set(paper, faces);
  return faces;
}

function polygonContains(poly: Polygon, point: Vec) {
  let positive = false, negative = false;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const cross = (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
    positive ||= cross > 1e-9;
    negative ||= cross < -1e-9;
  }
  return !(positive && negative);
}

function span(poly: Polygon, y: number, bounds: Float64Array) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    if ((a.y > y) === (b.y > y)) continue;
    const x = a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y);
    lo = Math.min(lo, x);
    hi = Math.max(hi, x);
  }
  bounds[0] = lo;
  bounds[1] = hi;
  return hi > lo;
}

/** Rasterize optical surfaces, ordered back to front, directly on a displaced grid.
 * Row and offset y increase downwards. Visibility is selected at each optical sample. */
export function rasterize(faces: readonly OpticalFace[], offset: Offset, resolution: number = camera.resolution, rate = samples,
  view: Window = camera) {
  const pixels = new Uint8Array(resolution * resolution).fill(background);
  if (!faces.length) return pixels;
  const subpixels = resolution * rate;
  const pitch = view.extent / subpixels;
  const left = view.minX + offset[0] * pitch * rate;
  const top = view.maxY - offset[1] * pitch * rate;
  const line = new Uint8Array(subpixels);
  const sums = new Int32Array(resolution);
  const bounds = new Float64Array(2);
  const column = (x: number) => Math.max(0, Math.min(subpixels, Math.ceil((x - left) / pitch - .5)));
  const ys = faces.flatMap(face => face.polygon.map(p => p.y));
  const first = Math.max(0, Math.floor((top - Math.max(...ys)) / pitch / rate));
  const last = Math.min(resolution, Math.ceil((top - Math.min(...ys)) / pitch / rate));
  for (let row = first; row < last; row++) {
    sums.fill(0);
    for (let dy = 0; dy < rate; dy++) {
      const y = top - (row * rate + dy + .5) * pitch;
      line.fill(background);
      let firstColumn = subpixels, lastColumn = 0;
      for (const {polygon, gray, marks, interior} of faces) {
        if (!span(polygon, y, bounds)) continue;
        const start = column(bounds[0]), end = column(bounds[1]);
        if (end <= start) continue;
        line.fill(interior ? 0 : gray, start, end);
        if (interior && span(interior, y, bounds)) {
          line.fill(gray, Math.max(start, column(bounds[0])), Math.min(end, column(bounds[1])));
        }
        firstColumn = Math.min(firstColumn, start);
        lastColumn = Math.max(lastColumn, end);
        for (const mark of marks ?? []) {
          const squared = dotRadius ** 2 - (y - mark.y) ** 2;
          if (squared <= 0) continue;
          const half = Math.sqrt(squared);
          const from = Math.max(start, column(mark.x - half)), to = Math.min(end, column(mark.x + half));
          if (to > from) line.fill(ink, from, to);
        }
      }
      for (let x = firstColumn; x < lastColumn; x++) sums[Math.floor(x / rate)] += line[x] - background;
    }
    for (let x = 0; x < resolution; x++) pixels[row * resolution + x] = Math.round(background + sums[x] / (rate * rate));
  }
  return pixels;
}

export function retinalSchedule(seed: number, sequence: number) {
  // A single domain-separated stream per episode and random access by decision index.
  // Each observation has a fixed draw count, independent of the scene and availability.
  const draw = seededDraw((seed ^ 0x52e71a1) >>> 0);
  for (let i = 0; i < sequence * 11; i++) draw();
  const offsets: Offset[] = [];
  for (const y of [-.5, 0]) {
    for (const x of [-.5, 0]) offsets.push([Math.fround(x + .5 * draw()), Math.fround(y + .5 * draw())]);
  }
  for (let i = offsets.length - 1; i > 0; i--) {
    const j = Math.floor(draw() * (i + 1));
    [offsets[i], offsets[j]] = [offsets[j], offsets[i]];
  }
  return offsets;
}

export function retinalFrame(paper: PaperState | undefined, offsets: Offset[], outlined = false,
  view: Window = camera): RetinalFrame {
  const length = camera.resolution ** 2;
  const pixels = new Uint8Array(camera.exposures * length);
  if (paper) {
    const faces = surfaces(paper, outlined);
    for (const [i, offset] of offsets.entries()) pixels.set(rasterize(faces, offset, camera.resolution, samples, view), i * length);
  }
  return {pixels, offsets, available: paper !== undefined};
}

/** Evaluator-only centered image for grouping visually stationary observations. */
export function centeredRetina(paper: PaperState, outlined = false) {
  return rasterize(surfaces(paper, outlined), [0, 0]);
}
