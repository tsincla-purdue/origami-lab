export const LEGACY_MECHANICS_VERSION = 'opening-refold-v1';
export const MECHANICS_VERSION = 'opening-refold-v2';
export type MechanicsVersion = typeof MECHANICS_VERSION | typeof LEGACY_MECHANICS_VERSION;
export type Mechanics = 'baseline' | 'resistance' | 'crease' | 'both';

export function recordedMechanics(record: {readonly mechanics?: unknown; readonly mechanicsVersion?: unknown},
  defaultVersion?: MechanicsVersion): {mechanics?: Mechanics; mechanicsVersion?: MechanicsVersion} {
  const {mechanics, mechanicsVersion = mechanics === undefined ? undefined : defaultVersion} = record;
  if (mechanics === undefined && mechanicsVersion === undefined) return {};
  if ((mechanicsVersion !== MECHANICS_VERSION && mechanicsVersion !== LEGACY_MECHANICS_VERSION) ||
      (mechanics !== 'baseline' && mechanics !== 'resistance' && mechanics !== 'crease' && mechanics !== 'both')) {
    throw new Error('Unsupported recorded paper mechanics.');
  }
  return {mechanics, mechanicsVersion};
}

export const openingResistance = (mode?: Mechanics) => mode === 'resistance' || mode === 'both';
export const creaseResponse = (mode?: Mechanics) => mode === 'crease' || mode === 'both';
