export const MECHANICS_VERSION = 'opening-refold-v1';
export type Mechanics = 'baseline' | 'resistance' | 'crease' | 'both';

export function recordedMechanics(record: Record<string, unknown>): Mechanics | undefined {
  const {mechanics, mechanicsVersion} = record;
  if (mechanics === undefined && mechanicsVersion === undefined) return;
  if (mechanicsVersion !== MECHANICS_VERSION ||
      (mechanics !== 'baseline' && mechanics !== 'resistance' && mechanics !== 'crease' && mechanics !== 'both')) {
    throw new Error('Unsupported recorded paper mechanics.');
  }
  return mechanics;
}

export const openingResistance = (mode?: Mechanics) => mode === 'resistance' || mode === 'both';
export const creaseResponse = (mode?: Mechanics) => mode === 'crease' || mode === 'both';
