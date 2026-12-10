import {add, applyToLine, dot, length, scale, signedDistance, sub, type Line} from '../../vendor/origamio/src/geometry';
import {hinges} from '../../vendor/origamio/src/rigid';
import {foldMotion, type PaperState} from './engine';

const axisTolerance = 1e-8;
const lengthTolerance = 1e-8;
const onAxis = (axis: Line, line: Line) =>
  Math.max(Math.abs(signedDistance(axis, line.a)), Math.abs(signedDistance(axis, line.b))) <= axisTolerance;

function unit(line: Line) {
  const delta = sub(line.b, line.a);
  return scale(delta, 1 / length(delta));
}

function span(axis: Line, line: Line) {
  const direction = unit(axis);
  const a = dot(sub(line.a, axis.a), direction), b = dot(sub(line.b, axis.a), direction);
  return [Math.min(a, b), Math.max(a, b)] as const;
}

function merge(intervals: readonly (readonly [number, number])[]) {
  const merged: [number, number][] = [];
  for (const [low, high] of [...intervals].sort((a, b) => a[0] - b[0])) {
    if (high - low <= lengthTolerance) continue;
    const last = merged.at(-1);
    if (last && low <= last[1] + lengthTolerance) last[1] = Math.max(last[1], high);
    else merged.push([low, high]);
  }
  return merged;
}

export function distinctSegments(lines: readonly Line[]) {
  const groups: {axis: Line; lines: Line[]}[] = [];
  for (const line of lines) {
    if (length(sub(line.a, line.b)) <= lengthTolerance) continue;
    const group = groups.find(({axis}) => onAxis(axis, line) && onAxis(line, axis));
    if (group) group.lines.push(line);
    else groups.push({axis: line, lines: [line]});
  }
  return groups.flatMap(({axis, lines}) => {
    const direction = unit(axis);
    return merge(lines.map(line => span(axis, line))).map(([a, b]) =>
      ({a: add(axis.a, scale(direction, a)), b: add(axis.a, scale(direction, b))}));
  });
}

/** Coverage on the original sheet. Collinear disjoint segments have zero overlap. */
export function materialOverlap(hinge: readonly Line[], old: readonly Line[]) {
  let covered = 0, total = 0;
  for (const segment of distinctSegments(hinge)) {
    const extent = length(sub(segment.b, segment.a));
    total += extent;
    const intersections = old.filter(line => onAxis(segment, line)).map(line => {
      const [a, b] = span(segment, line);
      return [Math.max(0, a), Math.min(extent, b)] as const;
    });
    covered += merge(intersections).reduce((sum, [a, b]) => sum + b - a, 0);
  }
  return total ? Math.min(1, covered / total) : 0;
}

export function foldSegments(before: PaperState, folded: PaperState) {
  const cut = folded.creases.slice(before.creases.length);
  const motion = foldMotion(folded);
  if (!motion) throw new Error('A verified fold is required for material coverage.');
  const moving = new Set(motion.packet.facetIds);
  const facets = new Map(before.facets.map(facet => [facet.id, facet]));
  const seams = hinges(before).flatMap(({p, q, a, b}) => {
    if (moving.has(p) === moving.has(q)) return [];
    return onAxis(motion.line, applyToLine(facets.get(p)!.transform, {a, b})) ? [{a, b}] : [];
  });
  return {hinge: distinctSegments([...cut, ...seams]), distinct: distinctSegments(cut).length};
}
