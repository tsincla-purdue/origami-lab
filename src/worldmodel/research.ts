import {apply, containsPoint, distance, IDENTITY, invert} from '../../vendor/origamio/src/geometry';
import {currentPolygon} from '../../vendor/origamio/src/paper';
import {replayEpisode, type Episode} from '../clydie/episode';
import {observe} from '../clydie/protocol';
import {activeFoldAttempts, paperInView} from '../lab';
import {nearestLine, paperGeometry} from '../playground/geometry';

// Offline only. Decision i's quantities describe the sheet after decision i.
export function auditEpisode(episode: Episode) {
  const rows: object[] = [];
  const replay = replayEpisode(episode, (decision, experiment, motor) => {
    const state = experiment.final;
    const geometry = paperGeometry(state, true);
    const facets = paperInView(state).facets;
    const exposed = facets.find(facet => facet.id === geometry.exposedFacet(motor));
    const boundary = nearestLine(geometry.grabLines().filter(line => !geometry.creaseReference(line)),
      motor, IDENTITY, Infinity);
    rows.push({
      decision, foldDepth: activeFoldAttempts(experiment).length,
      retainedCreases: state.creases.length, reversed: state.pose?.reversed ?? false,
      layerMultiplicity: facets.filter(facet => containsPoint(currentPolygon(facet), motor)).length,
      exposedMaterial: exposed ? {
        facetId: exposed.id,
        point: apply(invert(exposed.transform), motor),
        face: exposed.transform.a * exposed.transform.d - exposed.transform.b * exposed.transform.c < 0 ? 'back' : 'front',
      } : null,
      accessibleBoundaryDistance: boundary ? distance(boundary.point, motor) : null,
    });
  });
  if (replay.status !== 'verified') throw new Error('Research measurements require a verified episode.');
  return rows;
}

export function explorationMetrics(episode: Episode) {
  const contacts = new Map<string, number>(), actions = new Map<string, number>(), outcomes = new Map<string, number>();
  const transformations = new Map<string, number>(), afterGripActions = new Map<string, number>();
  const cells = new Set<string>(), sequences = new Set<string>();
  const increment = (counts: Map<string, number>, category: string) =>
    counts.set(category, (counts.get(category) ?? 0) + 1);
  const entries = episode.trajectory.entries;
  const decisionDetails = [];
  let previous: string | undefined;
  let previousGrip = false;
  let contactDecisions = 0;
  let decisions = 0, repeats = 0, grips = 0, successfulGrips = 0, folds = 0, unfolds = 0, marks = 0, snaps = 0;
  for (const [decision, {choice, motorStart, motorCount, view}] of episode.decisions.entries()) {
    if (!choice || !motorCount) continue;
    decisions++;
    increment(actions, choice.action);
    const current = JSON.stringify(choice);
    repeats += Number(current === previous);
    previous = current;
    const sequence = [];
    let contact = false, failed = false, acquired = false;
    if (previousGrip) increment(afterGripActions, choice.action);
    for (let i = motorStart; i < motorStart + motorCount; i++) {
      const {command, feedback} = entries[i];
      const sense = observe(feedback, command);
      const {x, y} = sense.motor;
      const cell = (n: number) => Math.min(23, Math.max(0, Math.floor((n + 1) * 8)));
      cells.add(`${cell(x)},${cell(y)}`);
      if (sense.contact) increment(contacts, sense.contact);
      contact ||= sense.contact !== null || sense.events.some(e => e.kind === 'contact');
      if (sense.outcome) increment(outcomes, sense.outcome);
      failed ||= sense.outcome === 'rejected' || sense.outcome === 'unverified' ||
        sense.events.some(e => e.kind === 'grip-failed' || (e.kind === 'resistance' && feedback.opening?.phase !== 'pull'));
      if (command.kind === 'drag') {
        grips++;
        acquired = sense.events.some(e => e.kind === 'grip-acquired');
        successfulGrips += Number(acquired);
      }
      if (command.kind === 'release' && sense.outcome) folds++;
      if (command.kind === 'unfold') unfolds++;
      if (command.kind === 'mark' && sense.outcome === 'accepted') marks++;
      snaps += sense.events.filter(e => e.kind === 'snap-acquired').length;
      sequence.push(sense.events);
    }
    contactDecisions += Number(contact);
    previousGrip = acquired;
    decisionDetails.push({
      decision, action: choice, before: {motor: view.motor, handMode: view.handMode, sense: view.recent.at(-1)?.sense ?? null},
      contact, failed, acquired,
    });
    sequences.add(JSON.stringify(sequence));
  }
  for (const attempt of episode.experiment.attempts.slice(episode.initial.attempts.length)) {
    const operation = attempt.operation ?? 'fold';
    if (attempt.validation.status === 'accepted' && ['fold', 'unfold', 'flip'].includes(operation)) {
      increment(transformations, operation);
    }
  }
  return {
    decisions, actions: Object.fromEntries(actions), contactCategories: Object.fromEntries(contacts),
    contactDiversity: contacts.size, workspaceCellsOf576: cells.size, consecutiveIdenticalActions: repeats,
    validationOutcomes: Object.fromEntries(outcomes), distinctTactileEventSequences: sequences.size,
    gripAttempts: grips, successfulGrips, foldAttempts: folds, unfoldAttempts: unfolds, marksMade: marks, snapAcquisitions: snaps,
    contactDecisions, contactDecisionFraction: decisions ? contactDecisions / decisions : 0,
    afterGripActions: Object.fromEntries(afterGripActions), acceptedMaterialTransformations: Object.fromEntries(transformations),
    decisionDetails,
  };
}
