import {expect, it} from 'vitest';
import {observe, replayEpisode, runEpisode, type PaperHand} from '../src/clydie/episode';
import type {Action} from '../src/clydie/protocol';
import {createExperiment, createTactileSession, importExperiment, recordFlip, recordMove, recordUnfold, replayTactileTrajectory,
  type Experiment, type TactileHand} from '../src/lab';
import {foldSegments, materialOverlap} from '../src/lab/construction';
import {compactExperiment, openingMotions} from '../src/lab/experiment';
import {LEGACY_MECHANICS_VERSION, MECHANICS_VERSION, type Mechanics, type MechanicsVersion} from '../src/lab/mechanics';
import {interpretGesture} from '../src/playground/intent';
import {createMotorMirror} from '../src/social/mirror';
import {explorationMetrics} from '../src/worldmodel/research';
import type {Vec} from '../vendor/origamio/src/geometry';

const at = (x: number, y: number): Vec => ({x, y});
const half = {line: [[.5, 0], [.5, 1]], side: -1} as const;
const resistance = {mechanics: 'resistance' as const};
const unfold = {action: 'unfold' as const};
const pull = {kind: 'unfold' as const};
const folded = () => recordMove(createExperiment(), half);

function drag(hand: TactileHand, from: Vec, to: Vec) {
  expect(hand.beginDrag(from).validation).toBeUndefined();
  const move = hand.move(to);
  const release = hand.release();
  expect(release.validation?.status).toBe('accepted');
  return move;
}

it('feels a first pull, settles without changing the sheet and revalidates a repeated pull', () => {
  const initial = folded();
  const session = createTactileSession(initial, resistance);
  session.hand.beginTrace(at(.15, .35));
  const first = session.hand.unfold();
  expect(observe(first, pull)).toMatchObject({outcome: null, events: [{kind: 'contact-lost'},
    {kind: 'resistance', outcome: 'unverified'}]});
  expect(session.presentation().handMode).toBe('idle');
  expect(session.underTension()).toBe(true);
  expect(session.experiment()).toBe(initial);
  expect(session.noOpReason({kind: 'release'})).toBeUndefined();
  expect(session.preview(() => session.hand.unfold()).validation?.code).toBe('unfold');
  expect(session.experiment()).toBe(initial);
  expect(session.hand.release().opening?.phase).toBe('relaxed');
  expect(session.noOpReason({kind: 'release'})).toBe('idle-release');
  expect(session.hand.unfold().opening?.phase).toBe('pull');
  expect(session.hand.move(at(.2, .3)).opening?.phase).toBe('relaxed');
  expect(session.hand.unfold().opening?.phase).toBe('pull');
  expect(session.hand.unfold().opening?.phase).toBe('opened');
  expect(session.experiment().attempts).toHaveLength(2);
  expect(session.hand.unfold().validation?.code).toBe('no-active-fold');
  const stacked = createTactileSession(recordMove(initial, {line: [[0, .5], [1, .5]], side: -1}), resistance);
  expect(stacked.hand.unfold().opening?.phase).toBe('pull');
  expect(stacked.hand.unfold().opening?.phase).toBe('opened');
  expect(stacked.experiment().final.foldCount).toBe(1);
  expect(stacked.hand.unfold().opening?.phase).toBe('pull');
  expect(stacked.experiment().final.foldCount).toBe(1);
});

it('preserves a flat grip and its snap after a failed pull, then refolds from that grip', () => {
  const initial = recordUnfold(folded());
  const session = createTactileSession(initial, resistance);
  session.hand.beginDrag(at(1, 0));
  session.hand.move(at(.008, .005));
  const before = session.checkpoint();
  expect(before.lock).toBeDefined();
  const failure = session.hand.unfold();
  expect(observe(failure, pull)).toMatchObject({outcome: 'rejected', snapped: true,
    events: [{kind: 'resistance', outcome: 'rejected'}]});
  expect(session.checkpoint()).toEqual({...before, verdict: failure.validation});
  expect(session.experiment()).toBe(initial);
  session.hand.move(at(-.011, .003));
  expect(session.hand.release().validation?.status).toBe('accepted');
  expect(materialOverlap(session.experiment().final.creases.slice(1), initial.final.creases)).toBeCloseTo(1, 12);

  let full = folded();
  for (let i = 1; i < 256; i++) full = recordFlip(full);
  const blocked = createTactileSession(full, resistance);
  const traced = blocked.hand.beginTrace(at(.25, .25));
  const rejected = blocked.hand.unfold();
  expect(rejected.validation?.code).toBe('history-limit');
  expect(rejected.contact).toBe(traced.contact);
  expect(blocked.presentation().handMode).toBe('tracing');
  expect(blocked.experiment()).toBe(full);
});

const controller = (actions: Action[], mechanics: Mechanics = 'resistance', mechanicsVersion: MechanicsVersion = MECHANICS_VERSION) => ({
  metadata: {type: 'fixture', mechanics, mechanicsVersion},
  async decide() { return {raw: JSON.stringify(actions.shift())}; },
});

const armSettings = {maxCommands: 1000, step: .01, pixelsPerUnit: 400};
const halfFoldDrag: Action[] = [{action: 'beginDrag', at: at(1, 0)}, {action: 'move', at: at(0, 0)}, {action: 'release'}];
const openingGrip: Action = {action: 'beginDrag', at: at(0, 0)};
const openingLanding: Action = {action: 'move', at: at(.98, 0)};
const conditionedLanding: Action = {action: 'move', at: at(.958, 0)};
const release: Action = {action: 'release'};

it.each<Mechanics>(['baseline', 'resistance', 'crease', 'both'])(
  'commits a drag opening over a same-axis snap in the %s arm', async mechanics => {
    const actions = [...halfFoldDrag, openingGrip, openingLanding, release];
    const episode = await runEpisode(controller(actions, mechanics), {...armSettings, maxDecisions: actions.length});
    expect(episode.decisions[4].motorCount).toBeGreaterThan(90);
    expect(replayEpisode(episode).status).toBe('verified');
    expect(episode.experiment.attempts.map(a => [a.operation ?? 'fold', a.state.foldCount])).toEqual([['fold', 1], ['unfold', 0]]);
    expect(episode.experiment.final.facets).toEqual(episode.initial.final.facets);
    expect(episode.experiment.final.creases).toEqual(episode.experiment.attempts[0].state.creases);
    expect(episode.experiment.final.creases).toHaveLength(1);
  });

it.each([['baseline', 960], ['resistance', 960], ['crease', 957], ['both', 957]] as const)(
  'separates new folds from exact reversals in the interpolated %s sweep', async (mechanics, firstOpening) => {
    for (let landing = 945; landing <= 980; landing++) {
      const x = landing / 1000;
      const actions: Action[] = [...halfFoldDrag, openingGrip, {action: 'move', at: at(x, 0)}, release];
      const episode = await runEpisode(controller(actions, mechanics), {...armSettings, maxDecisions: actions.length});
      const {attempts, final} = episode.experiment;
      expect(attempts).toHaveLength(2);
      if (landing >= firstOpening) {
        expect(attempts[1].operation, `landing ${x}`).toBe('unfold');
        expect(final.facets).toEqual(episode.initial.final.facets);
        expect(final.foldCount).toBe(0);
        expect(final.creases).toEqual(attempts[0].state.creases);
        expect(final.creases).toHaveLength(1);
      } else {
        expect(attempts[1].validation.code, `landing ${x}`).toBe('packet-fold');
        expect(final.foldCount).toBe(2);
        expect(final.creases).toHaveLength(2);
      }
    }
  }, 30_000);

it.each<Mechanics>(['crease', 'both'])('opens from a restored %s crease lock on release or retreat', async mechanics => {
  const prefix = [...halfFoldDrag, openingGrip, conditionedLanding];
  const first = await runEpisode(controller([...prefix], mechanics), {...armSettings, maxDecisions: prefix.length},
    createExperiment(), undefined, undefined, undefined, undefined, {});
  const saved: {initial: ReturnType<typeof compactExperiment>; origin: PaperHand} =
    JSON.parse(JSON.stringify({initial: compactExperiment(first.experiment), origin: first.material!.end}));
  expect(saved.origin.checkpoint.lock).toMatch(/^axis\/crease\//);
  const initial = importExperiment(JSON.stringify(saved.initial));
  for (const move of [undefined, at(.945, 0), at(.98, 0)]) {
    const continuation: Action[] = move ? [{action: 'move', at: move}, release] : [release];
    const options = {...armSettings, maxDecisions: continuation.length};
    const resumed = await runEpisode(controller([...continuation], mechanics), options, initial,
      undefined, undefined, undefined, undefined, {origin: saved.origin});
    const uninterrupted = await runEpisode(controller([...prefix, ...continuation], mechanics),
      {...armSettings, maxDecisions: prefix.length + continuation.length});
    expect(resumed.trajectory.entries).toEqual(uninterrupted.trajectory.entries.slice(first.trajectory.entries.length));
    expect(replayEpisode(JSON.parse(JSON.stringify(resumed))).status).toBe('verified');
    const mirror = createMotorMirror({...saved, offset: 0, end: 0, next: 0, entries: [], episode: 'fixture', revision: '0',
      sensoryVersion: resumed.trajectory.version, step: .01, pixelsPerUnit: 400, mechanics, mechanicsVersion: MECHANICS_VERSION});
    for (const entry of resumed.trajectory.entries.slice(0, -1)) expect(mirror.apply(entry)).toBe(true);
    if (move?.x === .98) {
      expect(resumed.trajectory.entries.slice(0, -1).flatMap(entry => entry.feedback.events)).toEqual(expect.arrayContaining([
        expect.objectContaining({kind: 'snap-lost'}),
        expect.objectContaining({kind: 'snap-acquired', constraint: 'opening'}),
      ]));
    }
    expect(mirror.trial({kind: 'release'}).after.experiment.final.foldCount).toBe(0);
    expect(mirror.apply(resumed.trajectory.entries.at(-1)!)).toBe(true);
    expect(mirror.experiment().final).toEqual(resumed.experiment.final);
    expect(resumed.experiment.final.foldCount).toBe(0);
    expect(resumed.experiment.attempts.at(-1)?.operation).toBe('unfold');
  }

  const direct = createTactileSession(initial, {mechanics, pixelsPerUnit: 400});
  direct.hand.beginDrag(at(0, 0));
  direct.hand.move(at(.958, 0));
  expect(direct.checkpoint().lock).toMatch(/^axis\/crease\//);
  direct.hand.move(at(.98, 0));
  expect(direct.checkpoint().lock).toMatch(/^opening\//);
  expect(direct.hand.release().validation?.code).toBe('unfold');
});

it('leaves the sheet flat on later pulls and replays the original version by its recorded rules', async () => {
  const actions = [...halfFoldDrag, openingGrip, conditionedLanding, release, unfold, unfold];
  const config = {...armSettings, maxDecisions: actions.length};
  const revised = await runEpisode(controller([...actions], 'both'), config);
  expect(revised.trajectory.entries.slice(-2).map(entry => entry.feedback.opening?.phase)).toEqual(['impossible', 'impossible']);
  expect(revised.experiment.attempts.map(a => a.operation ?? 'fold')).toEqual(['fold', 'unfold']);
  expect(revised.experiment.final.facets).toEqual(revised.initial.final.facets);
  expect(replayEpisode(revised).status).toBe('verified');

  const old = await runEpisode(controller([...actions], 'both', LEGACY_MECHANICS_VERSION), config);
  const {mechanicsVersion: _, ...legacyTrajectory} = old.trajectory;
  const legacy = {...old, trajectory: legacyTrajectory};
  expect(legacy.experiment.attempts.map(a => a.operation ?? 'fold')).toEqual(['fold', 'fold', 'unfold']);
  expect(legacy.experiment.final.facets).toEqual(legacy.experiment.attempts[0].state.facets);
  expect(replayEpisode(legacy).status).toBe('verified');
  expect(replayTactileTrajectory(legacy.initial, legacyTrajectory).experiment).toEqual(old.experiment);
  expect(() => replayEpisode({...legacy, controller: revised.controller})).toThrow(/mechanics disagree/);
});

it('distinguishes a different packet on the same hinge and preserves blocked reversal verdicts', () => {
  const first = recordMove(createExperiment(), {...half, side: 1});
  const second = recordMove(first, {line: [[.75, 0], [.75, 1]], side: 1});
  const stack = createTactileSession(second, {mechanics: 'both'});
  stack.hand.beginDrag(at(1, 1));
  stack.hand.move(at(.535, 1));
  expect(stack.checkpoint().lock).toMatch(/^axis\//);
  const draft = stack.checkpoint().draft!;
  const {line, packet, foldAttempt} = openingMotions(second)[0];
  const options = interpretGesture(second, draft, [{...draft, line, packet, opening: {foldAttempt}}]);
  expect(options[0]).toMatchObject({draft: {opening: {foldAttempt}}, result: {validation: {code: 'unfold'}}});
  const alternative = options.find(option => option.move && option.result.validation.status === 'accepted');
  expect(alternative?.move?.packet?.facetIds).toEqual([1, 2, 3]);
  expect(alternative?.draft.line).toEqual(draft.line);
  expect(alternative?.result.state.foldCount).toBe(3);
  expect(stack.hand.release().validation?.code).toBe('competing-interpretations');
  expect(stack.experiment()).toBe(second);

  const covered = recordMove(createExperiment(), {line: [[.75, 0], [.75, 1]], side: 1, placement: 'bottom'});
  const ordered = recordMove(recordMove(createExperiment(), {line: [[.5, 1], [1, .5]], side: 1}),
    {line: [[0, .25], [.25, 0]], side: -1});
  for (const [paper, from, to, code] of [[covered, at(1.5, 0), at(.035, 0), 'opening-covered'],
    [ordered, at(.5, .5), at(.975, .975), 'unfold-order']] as const) {
    const blocked = createTactileSession(paper, {mechanics: 'both'});
    blocked.hand.beginDrag(from);
    expect(blocked.hand.move(to).validation?.code).toBe(code);
    expect(blocked.checkpoint().lock).toMatch(/^axis\//);
    expect(blocked.hand.release().validation?.code).toBe(code);
    expect(blocked.experiment()).toBe(paper);
  }
});

it('scores a first pull as progress while keeping impossible pulls and grip failures', async () => {
  const episode = await runEpisode(controller([unfold, unfold, unfold]), {maxDecisions: 3}, folded());
  expect(episode.trajectory.entries.map(entry => entry.feedback.opening?.phase)).toEqual(['pull', 'opened', 'impossible']);
  expect(explorationMetrics(episode).decisionDetails.map(row => row.failed)).toEqual([false, false, true]);

  const repeated = await runEpisode(controller([release, unfold, release, unfold, release,
    {action: 'beginDrag', at: at(-.4, -.4)}]), {maxDecisions: 6}, folded());
  const details = explorationMetrics(repeated).decisionDetails;
  expect(details[1].before).toEqual(details[3].before);
  expect(details.map(row => row.failed)).toEqual([false, false, false, false, false, true]);
  expect(repeated.experiment.attempts).toHaveLength(1);
  const legacy = await runEpisode({metadata: {type: 'fixture'}, async decide() { return {raw: JSON.stringify(unfold)}; }},
    {maxDecisions: 2}, folded());
  expect(explorationMetrics(legacy).decisionDetails.map(row => row.failed)).toEqual([false, true]);
});

it('carries tension in an ordinary handoff and mirrors it without consuming speculative pulls', async () => {
  const first = await runEpisode(controller([unfold]), {maxDecisions: 1}, folded(), undefined,
    undefined, undefined, undefined, {});
  const initial = importExperiment(JSON.stringify(compactExperiment(first.experiment)));
  const origin = JSON.parse(JSON.stringify(first.material!.end)) as PaperHand;
  const mirror = createMotorMirror({offset: 0, end: 0, next: 0, entries: [], episode: 'fixture', revision: '0',
    initial, origin, sensoryVersion: 3, step: .125, pixelsPerUnit: 400, ...resistance});
  expect(mirror.view().underTension).toBe(true);
  expect(mirror.trial(pull).after.experiment.final.foldCount).toBe(0);
  expect(mirror.trial({kind: 'release'}).after.experiment.final.foldCount).toBe(1);
  expect(mirror.view().underTension).toBe(true);
  const second = await runEpisode(controller([unfold]), {maxDecisions: 1}, initial, undefined,
    undefined, undefined, undefined, {origin});
  expect(second.experiment.final.foldCount).toBe(0);
  expect(replayEpisode(JSON.parse(JSON.stringify(second))).status).toBe('verified');
  expect(mirror.apply(second.trajectory.entries[0])).toBe(true);

  const transfer = await runEpisode(controller([unfold, unfold]), {maxDecisions: 2}, folded(), undefined,
    undefined, undefined, {
      async before(boundary, _, relax) { if (boundary.physical === 1) relax!(); return undefined; },
      async forecast() {},
    }, {});
  expect(transfer.experiment.final.foldCount).toBe(1);
  expect(transfer.openingRelaxations).toEqual([1]);
  expect(replayEpisode(transfer).status).toBe('verified');

  const interrupted = await runEpisode(controller([unfold]), {maxDecisions: 2, maxCommands: 1}, folded(), undefined,
    undefined, undefined, undefined, {});
  expect(interrupted.ending).toBe('motor-limit');
  expect(interrupted.material!.end.checkpoint.tension).toBeUndefined();
  expect(interrupted.openingRelaxations).toEqual([1]);
  expect(replayEpisode(interrupted).status).toBe('verified');
});

it('keeps a real retinal gap open through a failed pull until the held corner moves back over paper', async () => {
  const initial = recordUnfold(folded());
  const poses: Action[] = [{action: 'beginDrag', at: at(1, 0)}, {action: 'move', at: at(1.3, -.1)}, unfold,
    {action: 'move', at: at(.042, 0)}, {action: 'release'}];
  const available: boolean[] = [];
  const modes: string[] = [];
  const controls = controller(poses);
  controls.metadata.mechanics = 'both';
  const episode = await runEpisode(controls, {maxDecisions: 5}, initial, undefined, undefined, (paper, result) => {
    available.push(Boolean(paper));
    if (result) modes.push(result.readings.at(-1)!.handMode);
  });
  expect(available).toEqual([true, true, false, false, true, true]);
  expect(modes).toEqual(['dragging', 'dragging', 'dragging', 'dragging', 'idle']);
  expect(episode.experiment.final.foldCount).toBe(1);
  expect(materialOverlap(episode.experiment.final.creases.slice(1), initial.final.creases)).toBeCloseTo(1, 12);
  expect(replayEpisode(episode).status).toBe('verified');
});

it('widens only a supported exposed crease and releases at the original threshold', () => {
  const initial = recordUnfold(folded());
  const results = (paper: Experiment, x: number, mechanics: Mechanics) => {
    const session = createTactileSession(paper, {mechanics});
    const reading = drag(session.hand, at(1, 0), at(x, 0));
    return {reading, final: session.experiment().final,
      reuse: materialOverlap(session.experiment().final.creases.slice(paper.final.creases.length), initial.final.creases)};
  };
  for (const x of [.041, .042, .043]) {
    expect(results(initial, x, 'baseline').reuse).toBe(0);
    expect(results(initial, x, 'crease').reuse).toBeCloseTo(1, 12);
    const pristine = createExperiment();
    expect(results(pristine, x, 'crease')).toEqual(results(pristine, x, 'baseline'));
  }
  expect(results(initial, .046, 'crease')).toEqual(results(initial, .046, 'baseline'));
  expect(results(initial, .046, 'crease').reuse).toBe(0);
  const session = createTactileSession(initial, {mechanics: 'crease'});
  session.hand.beginDrag(at(1, 0));
  expect(session.hand.move(at(.043, 0)).snapped).toBe(true);
  expect(session.hand.move(at(.059, 0)).snapped).toBe(true);
  expect(session.hand.move(at(.062, 0)).events).toEqual(expect.arrayContaining([{kind: 'snap-lost', motor: expect.anything()}]));
  expect(session.hand.move(at(.042, 0)).snapped).toBe(true);
  expect(session.hand.release().validation?.status).toBe('accepted');

  const line = (a: number, b: number) => ({a: at(a, .5), b: at(b, .5)});
  expect(materialOverlap([line(0, .5)], [line(.5, 1), line(.6, .8)])).toBe(0);
  expect(materialOverlap([line(0, 1)], [line(.1, .4), line(.4, .1), line(.3, .6)])).toBeCloseTo(.5, 12);
});

it('reproduces the twice-opened coarse sweep on both faces', () => {
  const paper = createTactileSession(createExperiment(), {mechanics: 'both'});
  for (const [from, to] of [[at(1, 0), at(.29, .43)], [at(0, 1), at(0, 0)]]) {
    drag(paper.hand, from, to);
    expect(paper.hand.unfold().opening?.phase).toBe('pull');
    expect(paper.hand.unfold().opening?.phase).toBe('opened');
  }
  const initial = paper.experiment();
  const axis = initial.final.creases.slice(0, 1);
  const outcomes = (sheet: Experiment, reverse: boolean, mechanics: Mechanics) => {
    const results = [];
    for (let j = -15; j <= 15; j++) {
      const session = createTactileSession(reverse ? recordFlip(sheet) : sheet, {mechanics});
      const face = ({x, y}: Vec) => at(reverse ? 1 - x : x, y);
      session.hand.beginDrag(face(at(1, 0)));
      const snapped = session.hand.move(face(at(.29 + .006 * j, .43 + .007 * j))).snapped;
      const released = session.hand.release();
      const overlap = materialOverlap(session.experiment().final.creases.slice(sheet.final.creases.length), axis);
      results.push({j, snapped, repeated: released.validation?.status === 'accepted' && overlap > .999,
        status: released.validation?.status});
    }
    return results;
  };
  for (const reverse of [false, true]) {
    const baseline = outcomes(initial, reverse, 'baseline');
    expect(baseline.filter(row => row.repeated).map(row => row.j)).toEqual([-4, -3, -2, -1, 0, 1]);
    expect(baseline.filter(row => row.snapped)).toHaveLength(15);
    expect(outcomes(initial, reverse, 'crease')).toEqual(baseline);
    const pristine = createExperiment();
    expect(outcomes(pristine, reverse, 'crease')).toEqual(outcomes(pristine, reverse, 'baseline'));
  }
});

it('reconstructs a verified four-fold prefix even after the excursion opens to flat', () => {
  const moves = [
    {line: [[1, 0], [.5, 1]], side: -1},
    {line: [[0, .46299578663349317], [.8344705453937015, .3310589092125971]], side: 1},
    {line: [[0, .3503786632338638], [.9584405805109013, 0]], side: 1},
    {line: [[-.09916072508232415, .15725042021472968], [.07213726772771858, -.12494106352829126]], side: 1},
  ] as const;
  const initial = createExperiment();
  let current = initial;
  for (const [index, move] of moves.entries()) {
    const before = current.final;
    current = recordMove(current, move);
    expect(current.final.facets).toHaveLength([2, 4, 7, 8][index]);
    expect(current.final.creases).toHaveLength([1, 3, 6, 7][index]);
    expect(foldSegments(before, current.final).distinct).toBe([1, 2, 3, 1][index]);
  }
  const peak = JSON.stringify(compactExperiment(current));
  for (let i = 0; i < 4; i++) current = recordUnfold(current);
  expect(current.final.foldCount).toBe(0);
  const retained = importExperiment(peak);
  expect(retained.final).toEqual(current.attempts[3].state);
  expect(retained.final.foldCount).toBe(4);
});
