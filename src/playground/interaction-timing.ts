// Opt-in browser measurements. The live pilot and its worker need no telemetry.
const enabled = typeof window !== 'undefined' && new URLSearchParams(window.location.search).has('profile-tactile');

export function timeInteraction<T>(name: string, run: () => T, start?: number): T {
  if (!enabled) return run();
  const began = start ?? performance.now();
  try { return run(); }
  finally { performance.measure(`tactile:${name}`, {start:began, end:performance.now()}); }
}
