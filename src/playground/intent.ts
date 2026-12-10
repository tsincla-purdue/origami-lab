import { EPS, ON_LINE_EPS, signedDistance } from '../../vendor/origamio/src/geometry';
import { currentPolygon } from '../../vendor/origamio/src/paper';
import { apply, foldMotion, type Move, type PaperState } from '../lab/engine';
import { previewUnfold, recordGestureMove, recordUnfold, type Experiment } from '../lab/experiment';
import { packetCandidates } from '../lab/packet-intent';
import { paperInView } from '../lab/paper-pose';
import { sameAxis } from './crease-snap';
import { draftCapture, draftMove, type Draft } from './gestures';

interface FoldInterpretation {
  readonly draft: Draft;
  readonly move: Move;
  readonly result: ReturnType<typeof apply>;
}

interface OpeningInterpretation {
  readonly draft: Draft;
  readonly move?: undefined;
  readonly result: ReturnType<typeof previewUnfold>;
  readonly fromProposedMotion?: true;
}

export type Interpretation = FoldInterpretation | OpeningInterpretation;

/** A failed edge-snap rival need not hold up the only accepted interpretation. */
export function uniqueAccepted(draft: Draft, interpretations: readonly Interpretation[]) {
  const first = interpretations[0];
  if (interpretations.some(option => option.draft.opening)) {
    const accepted = interpretations.filter(option => option.result.validation.status === 'accepted');
    // A refused opening remains the primary verdict when the gripper is on that hinge.
    const primaryOpening = draft.opening || (first && !first.move && first.fromProposedMotion);
    return accepted.length === 1 && (!primaryOpening || accepted[0].draft.opening) ? accepted[0] : undefined;
  }
  if (first?.result.validation.status !== 'accepted') return;
  const edgeSnap = draft.source || draft.lineIntent?.kind === 'align-lines';
  const unambiguous = edgeSnap
    ? interpretations.filter(option => option.result.validation.status === 'accepted').length === 1
    : !draft.alternatives?.length && interpretations.length === 1;
  return unambiguous ? first : undefined;
}

function interpretOpening(experiment: Experiment, draft: Draft): OpeningInterpretation {
  const {foldAttempt, obstruction} = draft.opening!;
  const result: ReturnType<typeof previewUnfold> = obstruction ? {state: experiment.final, validation: obstruction === 'covered'
    ? {status: 'rejected', code: 'opening-covered', reason: 'Stationary paper covers the flap on this side.'}
    : {status: 'unverified', code: 'opening-disconnected', reason: 'The grab cannot move all the joined flaps as one packet.'}}
    : previewUnfold(experiment, foldAttempt);
  return {draft, result};
}

/** A resolved packet reverses an active flap only if its entire moving material swings on that hinge. */
function activeReversal(state: PaperState, proposal: Draft, knownOpenings: readonly Draft[]): Draft | undefined {
  if (proposal.side === undefined || !proposal.packet) return;
  const ids = new Set(proposal.packet.facetIds);
  const opening = knownOpenings.find(candidate => sameAxis(candidate.line, proposal.line) &&
    candidate.packet?.facetIds.length === ids.size && candidate.packet.facetIds.every(id => ids.has(id)));
  if (!opening) return;
  const {side, line} = proposal;
  const facets = paperInView(state).facets.filter(facet => ids.has(facet.id));
  if (facets.length === ids.size && facets.every(facet => {
    const distances = currentPolygon(facet).map(point => signedDistance(line, point) * side);
    return distances.some(value => value > ON_LINE_EPS) &&
      distances.every(value => Math.abs(value) <= EPS || value > ON_LINE_EPS);
  })) return opening;
}

export function interpretGesture(experiment: Experiment, draft: Draft, knownOpenings: readonly Draft[] = []): Interpretation[] {
  if (!knownOpenings.length && !draft.opening && !draft.alternatives?.some(option => option.opening)) {
    return interpretDraft(experiment.final, draft);
  }
  const choices = [draft, ...draft.alternatives ?? []].flatMap<Interpretation>(option => {
    const preview = {...option, alternatives: undefined};
    if (!option.opening) return interpretPlacements<Interpretation>(experiment.final, preview, (proposal, move) => {
      const reversal = activeReversal(experiment.final, proposal, knownOpenings);
      return reversal ? {...interpretOpening(experiment, reversal), fromProposedMotion: true}
        : {draft: proposal, move, result: apply(experiment.final, move)};
    });
    const opening = interpretOpening(experiment, preview);
    if (!preview.inferFrom) return [opening];
    // A cut through a thicker packet can use the same axis while moving different material.
    const openingIds = new Set(preview.packet?.facetIds);
    const folds = interpretDraft(experiment.final, {...preview, opening: undefined, snapLabel: undefined}).filter(fold => {
      if (fold.result.validation.status !== 'accepted') return false;
      const moved = foldMotion(fold.result.state)!.packet.facetIds;
      return moved.length !== openingIds.size || moved.some(id => !openingIds.has(id));
    });
    return [opening, ...folds];
  });
  if (!choices.some(option => !option.move && option.fromProposedMotion)) return choices;
  const reversals = new Set<number>();
  return choices.filter(({draft: {opening}}) => {
    if (!opening) return true;
    if (reversals.has(opening.foldAttempt)) return false;
    reversals.add(opening.foldAttempt);
    return true;
  });
}

export function commitInterpretation(experiment: Experiment, option: Interpretation): Experiment {
  if (option.move) return recordGestureMove(experiment, option.move, draftCapture(option.draft));
  if (option.result.validation.status !== 'accepted') throw new Error('The grabbed fold cannot be opened.');
  return recordUnfold(experiment, option.draft.opening!.foldAttempt);
}

/** Choose among approved material identities without changing the gesture's geometric solutions. */
export function interpretDraft(state: PaperState, draft: Draft): FoldInterpretation[] {
  return interpretPlacements(state, draft, (proposal, move) => ({draft: proposal, move, result: apply(state, move)}));
}

function interpretPlacements<T extends Interpretation>(state: PaperState, draft: Draft,
  interpret: (proposal: Draft, move: Move) => T): T[] {
  if (draft.side === undefined || draft.opening) return [];
  if (draft.alternatives?.length) {
    return [draft, ...draft.alternatives].flatMap(option => interpretPlacements(state, {...option, alternatives: undefined}, interpret));
  }
  const constraint = draft.constraint;
  const geometry = constraint
    ? [constraint.index, ...constraint.solutions.keys()].filter((index, i) => i === 0 || index !== constraint.index)
        .map(index => ({
          ...draft, ...constraint.solutions[index], snapped: [constraint.solutions[index].destination],
          constraint: { ...constraint, index },
        }))
    : [draft];
  const retained: T[] = [];
  let failed: T | undefined;
  for (const placement of geometry) {
    const candidates = placement.inferFrom && placement.side !== undefined
      ? packetCandidates(state, placement.inferFrom, placement.line, placement.side)
      : [];
    for (const packet of candidates.length ? candidates : [placement.packet]) {
      const proposal = { ...placement, packet };
      const move = draftMove(proposal)!;
      const interpretation = interpret(proposal, move);
      const {result} = interpretation;
      if (interpretation.draft.opening || result.validation.status === 'accepted') retained.push(interpretation);
      // Ruling out one packet does not rule out another whose motion is unverified.
      else if (!failed || (result.validation.status === 'unverified' && failed.result.validation.status === 'rejected')) {
        failed = interpretation;
      }
    }
  }
  return retained.length ? retained : failed ? [failed] : [];
}
