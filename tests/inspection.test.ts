import {expect, it} from 'vitest';
import {closeCamera, Inspection} from '../src/worldmodel/inspection';
import {camera, rasterize, retinalSchedule} from '../src/worldmodel/retina';

const trace = {action:'beginTrace', at:{x:0, y:.2}};
const move = {action:'move', at:{x:0, y:.35}};
const enter = {action:'beginInspect'};
const exit = {action:'endInspect'};
const release = {action:'release'};
const drag = {action:'beginDrag', at:{x:1, y:0}};

it('inserts paid stationary looks without touching the motor history or global stream', () => {
  const a = new Inspection(9), b = new Inspection(9);
  for (const action of [trace, move, {action:'mark'}, move, release, {action:'flip'}]) {
    if (action === move) {
      const before = b.observation, frame = b.wide;
      const result = b.step(b.inspecting ? exit : enter);
      expect(result.readings).toEqual([]);
      expect(b.observation).toBe(before);
      expect(b.wide).toBe(frame);
      expect(b.commands).toBe(a.commands);
    }
    expect(b.step(action)).toEqual(a.step(action));
    expect(b.observation).toEqual(a.observation);
    expect(b.session.checkpoint()).toEqual(a.session.checkpoint());
    expect(b.session.experiment()).toEqual(a.session.experiment());
    expect(b.wide.pixels).toEqual(a.wide.pixels);
    if (b.inspecting) expect(b.local).toEqual(b.sample());
  }
  expect([b.B, b.M, b.I]).toEqual([8, 6, 2]);
});

it('masks switches before use and distinguishes a blank view from no channel', () => {
  const h = new Inspection(17, 4);
  expect(h.legal(true)).toBeNull();
  for (const bad of [exit, {...enter, at:trace.at}, {...enter, note:1}]) expect(() => h.step(bad)).toThrow();
  expect(h.B).toBe(0);
  h.step({action:'move', at:{x:2, y:2}});
  h.step(enter);
  expect(h.local?.available).toBe(true);
  expect(h.local?.pixels.every(p => p === 24)).toBe(true);
  expect(() => h.step(enter)).toThrow();
  expect(h.handoff(true)).toBe('handoff');
  expect(h.local).toBeUndefined();
  expect(h.legal()).toBeNull();
  h.handoff(false);
  h.step(enter);
  expect(h.step(release).closure).toBe('release');
  expect(h.done).toBe(true);
});

it('ends before a failed grasp, masks during a blind drag and preserves two-pull opening', () => {
  const h = new Inspection(41);
  h.step(enter);
  expect(h.step({action:'beginDrag', at:{x:.5,y:.5}})).toMatchObject({closure:'beginDrag',
    readings:[{handMode:'idle', sense:{outcome:'rejected'}}]});
  expect(h.local).toBeUndefined();
  h.step(enter);
  expect(h.step(drag).closure).toBe('beginDrag');
  expect(h.legal()).toBeNull();
  h.step({action:'move', at:{x:0, y:0}});
  h.step(release);
  expect(h.session.experiment().final.facets).toHaveLength(2);
  h.step(enter);
  h.step({action:'unfold'});
  expect(h.legal()).toBeNull();
  expect(() => h.step(exit)).toThrow();
  h.step({action:'unfold'});
  expect(h.session.experiment().final.creases).toHaveLength(1);
  expect(h.session.experiment().final.facets).toHaveLength(1);
  expect(h.legal()).toBe('endInspect');
  h.step({action:'beginDrag', at:{x:.5,y:0}});
  h.step({action:'move', at:{x:.6,y:.2}});
  expect(h.wide.available).toBe(false);
  expect(h.local).toBeUndefined();
});

it('bounds switches and never samples the partial endpoint', () => {
  const h = new Inspection(18, 3);
  for (const a of [enter, exit, enter]) h.step(a);
  expect([h.B,h.I,h.M,h.commands]).toEqual([3,3,0,0]);
  expect(() => h.step(exit)).toThrow();
  expect(h.boundary()).toBe('sheet');
  const limited = new Inspection(18, 4, 2);
  limited.step(enter);
  limited.step(trace);
  const prior = limited.wide;
  expect(limited.step(move)).toMatchObject({complete:false, closure:'partial'});
  expect(limited.local).toBeUndefined();
  expect(limited.wide).toBe(prior);
  expect([limited.B, limited.M]).toEqual([2,1]);
});

it('resolves distinct edges invisible to all four wide exposures, outside and inside the wide frame', () => {
  const offsets = retinalSchedule(17, 0);
  const face = (x:number) => ({gray:153, polygon:[{x,y:.5},{x:x+.1,y:.5},{x:x+.1,y:.6},{x,y:.6}]});
  const view = closeCamera({x:.5,y:.5});
  expect(view).toEqual({minX:.3046875,maxY:.6953125,extent:.390625,scale:8});
  const image = (x:number, local:boolean) => offsets.map(o =>
    rasterize([face(x)],o,64,8,local ? view : camera));
  // Two different appearances that collapse to the same measured global pixels.
  const left = image(.5,false);
  expect(image(.5001,false)).toEqual(left);
  expect(image(.5001,true)).not.toEqual(image(.5,true));
  const off = closeCamera({x:2,y:.5});
  const behind = {...face(2.07), gray:221, marks:[{x:2.1,y:.55}]};
  const shot = rasterize([behind,face(2.07)],[0,0],64,8,off);
  expect(shot).toEqual(rasterize([face(2.07)],[0,0],64,8,off));
  expect(shot[24*64+48]).toBe(153);
  expect(shot[40*64+48]).toBe(24);
  expect(rasterize([face(2.07)],[0,0]).every(p => p === 24)).toBe(true);
});
