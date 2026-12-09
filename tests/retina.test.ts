import {describe, expect, it} from 'vitest';
import {runEpisode, replayEpisode, type AppearanceObserver} from '../src/clydie/episode';
import {camera, centeredRetina, rasterize, retinalFrame, retinalSchedule, type OpticalFace} from '../src/worldmodel/retina';

function rectangle(x: number, y: number, width: number, height: number, gray = 221): OpticalFace {
  return {gray, polygon: [{x, y}, {x: x + width, y}, {x: x + width, y: y + height}, {x, y: y + height}]};
}

describe('Stage 1.5 retinal capture', () => {
  it('records one exposure in each quadrant and uses new optical samples', () => {
    const offsets = retinalSchedule(17, 7);
    expect(offsets).toEqual(retinalSchedule(17, 7));
    expect(offsets).not.toEqual(retinalSchedule(17, 8));
    expect(new Set(offsets.map(([x, y]) => `${x >= 0}/${y >= 0}`)).size).toBe(4);
    expect(offsets.flat().every(x => Math.abs(x) <= .5)).toBe(true);
    const pitch = camera.extent / camera.resolution;
    const x = camera.minX + 31 * pitch;
    const left = rectangle(x + .073 * pitch, .15, .45, .7);
    const right = rectangle(x + .093 * pitch, .15, .45, .7);
    // Both scenes have the same ordinary raster. A shifted optical grid can distinguish them.
    expect(rasterize([left], [0, 0])).toEqual(rasterize([right], [0, 0]));
    expect(rasterize([left], [.02, 0])).not.toEqual(rasterize([right], [.02, 0]));
  });

  it('occludes lower surfaces, ink and seams before averaging', () => {
    const cover = rectangle(0, 0, 1, 1);
    const left = {...rectangle(.1, .1, .4, .7, 155), marks: [{x: .24, y: .24}]};
    const right = rectangle(.5, .1, .4, .7, 175);
    expect(rasterize([left, right, cover], [.23, -.18])).toEqual(rasterize([cover], [.23, -.18]));
    expect(rasterize([left, cover], [.23, -.18])).not.toEqual(rasterize([cover, left], [.23, -.18]));
  });

  it('captures the active fold preview without changing feedback, material history or controller view', async () => {
    const actions = [
      {action: 'beginTrace', at: {x: .98, y: .3}},
      {action: 'release'},
      {action: 'beginDrag', at: {x: 1, y: 0}},
      {action: 'move', at: {x: 0, y: 0}},
      {action: 'release'},
      {action: 'unfold'},
    ];
    type Capture = {frame: ReturnType<typeof retinalFrame>; result: Parameters<AppearanceObserver>[1]};
    const captures: Capture[] = [], replayed: Capture[] = [];
    const capture = (target: Capture[]): AppearanceObserver => (paper, result) => {
      target.push({frame: retinalFrame(paper, retinalSchedule(18, target.length)), result});
    };
    function play(observer?: AppearanceObserver) {
      let i = 0;
      return runEpisode({metadata: {type: 'scripted'}, async decide() {
        if (observer) expect(captures).toHaveLength(i + 1);
        return {raw: JSON.stringify(actions[i++])};
      }}, {maxDecisions: actions.length, maxCommands: 1000, step: .01}, undefined, undefined, undefined, observer);
    }
    const episode = await play(capture(captures));
    const tactileOnly = await play();
    expect(episode.decisions).toEqual(tactileOnly.decisions);
    expect(episode.trajectory).toEqual(tactileOnly.trajectory);
    expect(episode.experiment).toEqual(tactileOnly.experiment);
    const centered: Array<Uint8Array | undefined> = [];
    expect(replayEpisode(episode, undefined, (paper, readings) => {
      capture(replayed)(paper, readings);
      centered.push(paper && centeredRetina(paper));
    }).status).toBe('verified');
    expect(captures).toEqual(replayed);
    expect(captures[4].result?.readings.at(-1)?.handMode).toBe('dragging');
    expect(captures[4].frame.available).toBe(true);
    expect(centered[3]).toEqual(centered[0]);
    expect(centered[4]).not.toEqual(centered[0]);
    expect(centered[4]).toEqual(centered[5]);
    expect(centered[6]).not.toEqual(centered[5]);
    expect(captures[6].result?.readings.at(-1)?.sense.motor).toEqual({x: 0, y: 0});
  });

  it('excludes an interrupted movement from completed visual observations', async () => {
    const actions = [{action: 'beginTrace', at: {x: 0, y: 0}}, {action: 'move', at: {x: 1, y: 1}}];
    const live: Array<number | undefined> = [], replay: Array<number | undefined> = [];
    const episode = await runEpisode({metadata: {type: 'scripted'}, async decide() {
      return {raw: JSON.stringify(actions.shift())};
    }}, {maxCommands: 2, step: .01}, undefined, undefined, undefined, (_, row) => live.push(row?.decisionIndex));
    expect(replayEpisode(episode, undefined, (_, row) => replay.push(row?.decisionIndex)).status).toBe('verified');
    expect(live).toEqual([undefined, 0]);
    expect(replay).toEqual(live);
  });

  it('records an unresolved moving grip as unavailable', async () => {
    const choices = [{action: 'beginDrag', at: {x: .5, y: 0}}, {action: 'move', at: {x: .6, y: .2}}];
    const frames: ReturnType<typeof retinalFrame>[] = [];
    const episode = await runEpisode({metadata: {type: 'scripted'}, async decide() {
      return {raw: JSON.stringify(choices.shift())};
    }}, {maxDecisions: 2, step: .01}, undefined, undefined, undefined, (paper, result) => {
      frames.push(retinalFrame(paper, retinalSchedule(17, frames.length)));
      if (result?.decisionIndex === 1) expect(result.readings.at(-1)?.handMode).toBe('dragging');
    });
    expect(frames.map(frame => frame.available)).toEqual([true, true, false]);
    expect(frames[2].offsets).toHaveLength(4);
    expect(frames[2].pixels.every(value => value === 0)).toBe(true);
    expect(episode.experiment.attempts).toHaveLength(0);
  });
});

it('outlines the exposed paper perimeter while folds occlude ink and flat creases stay invisible', async () => {
  const {createExperiment, createTactileSession} = await import('../src/lab');
  const {surfaces} = await import('../src/worldmodel/retina');
  const session = createTactileSession(createExperiment());
  const fresh = session.experiment().final;
  const offsets = retinalSchedule(23, 0);
  const ordinary = centeredRetina(fresh);
  const outlined = centeredRetina(fresh, true);
  expect(outlined).not.toEqual(ordinary);
  session.hand.beginDrag({x: 0, y: 0});
  session.hand.move({x: .5, y: .5});
  expect(session.hand.release().validation?.status).toBe('accepted');
  const folded = session.experiment().final;
  // Flatten the pigment difference to isolate the exposed free edge of the flap.
  const faces = surfaces(folded, true).map(face => ({...face, gray: 221}));
  const index = (x: number, y: number) =>
    Math.floor((camera.maxY-y)*64/camera.extent)*64 + Math.floor((x-camera.minX)*64/camera.extent);
  const frame = rasterize(faces, [0,0]);
  expect(frame[index(.49,.35)]).toBeLessThan(221);
  expect(frame[index(.4,.35)]).toBe(221);
  const cover = {polygon: [{x: 0,y: 0},{x: 1,y: 0},{x: 1,y: 1},{x: 0,y: 1}], gray: 221};
  expect(rasterize([...faces,cover],[0,0])[index(.49,.35)]).toBe(221);
  expect(session.hand.unfold().validation?.status).toBe('accepted');
  const reopened = session.experiment().final;
  expect(reopened.creases.length).toBeGreaterThan(0);
  expect(retinalFrame(reopened,offsets,true)).toEqual(retinalFrame(fresh,offsets,true));
});
