// The learner sees only the proposed motor choice and Clydie-facing observations.
import type {Choice, View} from './protocol';

const outcomes = ['grip-failed', 'grip-acquired', 'resistance', 'rejected', 'unverified', 'accepted',
  'snap-acquired', 'contact', 'other-event', 'no-event'] as const;
type Outcome = typeof outcomes[number];
type Sense = View['recent'][number]['sense'];
export const curiosityConfig = {model: 'categorical-dirichlet-v1', alpha: 1, nearDistance: .25, outcomes} as const;
export const boredomPolicy = 'three-low-gains-v1';

function context(view: View, choice: Choice) {
  const key: string[] = [view.handMode, view.recent.at(-1)?.sense.contact ?? 'none', choice.action];
  if ('at' in choice) {
    const dx = choice.at.x - view.motor.x, dy = choice.at.y - view.motor.y;
    // A broad destination region plus distance and dominant direction. Never alter the actual choice.
    const region = (n: number) => n < 0 ? 'low' : n > 1 ? 'high' : 'inside';
    const distance = Math.hypot(dx, dy);
    const span = distance === 0 ? 'zero' : distance <= curiosityConfig.nearDistance ? 'near' : 'far';
    let direction = 'still';
    if (distance > 0) {
      if (Math.abs(dx) >= Math.abs(dy)) direction = dx < 0 ? 'left' : 'right';
      else direction = dy < 0 ? 'down' : 'up';
    }
    key.push(region(choice.at.x), region(choice.at.y), span, direction);
  }
  return key.join('/');
}

function classify(senses: readonly Sense[]): Outcome {
  const reported = new Set<string>();
  for (const sense of senses) {
    if (sense.outcome) reported.add(sense.outcome);
    for (const event of sense.events) {
      reported.add(event.kind);
      reported.add('other-event');
    }
    if (sense.omittedEvents) reported.add('other-event');
  }
  return outcomes.find(outcome => reported.has(outcome)) ?? 'no-event';
}

export type Prediction = {
  context: string; priorObservations: number; probabilities: number[]; expectedInformationGainBits: number;
};
export type Learning = {
  outcome: Outcome; priorObservations: number; expectedInformationGainBits: number; realizedInformationGainBits: number;
  boring?: true;
};

export function createBoredomTracker() {
  let consecutiveLowScores = 0;
  return (realizedInformationGainBits: number) => {
    consecutiveLowScores = realizedInformationGainBits < .05 ? consecutiveLowScores + 1 : 0;
    return consecutiveLowScores >= 3;
  };
}

export function createCuriosity(reportBoredom = false) {
  const contexts = new Map<string, number[]>();
  const isBoring = reportBoredom ? createBoredomTracker() : undefined;
  const priorTotal = outcomes.length * curiosityConfig.alpha;
  const harmonic = [0];
  function H(n: number) {
    for (let i = harmonic.length; i <= n; i++) harmonic.push(harmonic[i - 1] + 1 / i);
    return harmonic[n];
  }
  // KL(Dir(alpha + e_i) || Dir(alpha)); the digamma difference is H(a_i) - H(A) for integer counts.
  function gain(a: number, total: number) {
    return (Math.log(total / a) + H(a) - H(total)) / Math.LN2;
  }
  // Canonicalize the recorded bits so last-place logarithm differences don't change tool messages.
  const recordedBits = (bits: number) => Number(bits.toFixed(12));
  function predict(view: View, choice: Choice): Prediction {
    const key = context(view, choice);
    const alpha = contexts.get(key) ?? outcomes.map<number>(() => curiosityConfig.alpha);
    contexts.set(key, alpha);
    const total = alpha.reduce((sum, a) => sum + a, 0);
    const probabilities = alpha.map(a => a / total);
    return {context: key, priorObservations: total - priorTotal, probabilities,
      expectedInformationGainBits: recordedBits(alpha.reduce((sum, a, i) => sum + probabilities[i] * gain(a, total), 0))};
  }
  function update(prediction: Prediction, senses: readonly Sense[]): Learning {
    if (!senses.length) throw new Error('A Bayesian update requires an executed motor sample.');
    const outcome = classify(senses);
    const alpha = contexts.get(prediction.context);
    const total = prediction.priorObservations + priorTotal;
    if (!alpha || alpha.reduce((sum, a) => sum + a, 0) !== total) {
      throw new Error('Bayesian update requires a prediction from the current posterior.');
    }
    const i = outcomes.indexOf(outcome);
    const realizedInformationGainBits = recordedBits(gain(alpha[i], total));
    alpha[i]++;
    return {outcome, priorObservations: prediction.priorObservations,
      expectedInformationGainBits: prediction.expectedInformationGainBits, realizedInformationGainBits,
      ...(isBoring?.(realizedInformationGainBits) && {boring: true})};
  }
  return {predict, update};
}
