import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import storagePolicy from './social-storage.json' with {type: 'json'};

const numbers = {
  threads: '2', seed: '17', 'episode-decisions': '250', 'paper-decisions': '250', 'max-commands': '32768',
  'train-every': '4', 'optimizer-steps': '8', 'learning-rate': '0.0001', 'self-weight': '0.5',
  'replay-decisions': '50000', 'trace-every': '40', 'retain-traces': '20', 'retain-diagnostics': '10',
  'storage-mib': '4096', 'min-free-mib': '1024', 'social-storage-mib': String(storagePolicy.defaultSocialMiB),
};
const strings = ['output', 'foundation', 'bayes', 'temporal', 'cache', 'stage15-cases', 'python', 'decisions', 'from-decisions', 'pilot-secret-file', 'pilot-port', 'probe-decisions', 'mechanics', 'stage31',
  'stage33', 'stage34', 'pursuit-calibration', 'pursuit-sheet', 'thought-33b-experiment', 'thought-exclusions', 'thought-archive-mib', 'thought-cutoffs'];
const adminFlags = ['authorize-extension', 'check-extension', 'validate-plan', 'authorize-social-storage', 'authorize-paper-lifetime'];
const {values} = parseArgs({options: {
  ...Object.fromEntries(Object.entries(numbers).map(([name, fallback]) => [name, {type: 'string', default: fallback}])),
  ...Object.fromEntries(strings.map(name => [name, {type: 'string'}])),
  ...Object.fromEntries(adminFlags.map(name => [name, {type: 'boolean'}])),
  milestones: {type: 'string', default: '10000,50000,100000'},
  stage28: {type: 'boolean'}, stage281: {type: 'boolean'}, social: {type: 'boolean'}, 'retrieval-off': {type: 'boolean'},
  stage282: {type: 'boolean'}, 'no-construction-gallery': {type: 'boolean'},
  continuation35: {type: 'boolean'},
  'invitations-disabled': {type: 'boolean'},
  indefinite: {type: 'boolean'}, 'skip-diagnostics': {type: 'boolean'}, inspect: {type: 'boolean'},
}});
const admin = adminFlags.filter(flag => values[flag]);
if ([values.stage28, values.stage281, values.stage282].filter(Boolean).length > 1) throw new Error('Choose one intervention.');
const mechanics = values.stage282 ? values.mechanics ?? 'both' : undefined;
if ((values.mechanics || values['no-construction-gallery']) && !values.stage282 ||
    (mechanics && !['baseline', 'resistance', 'crease', 'both'].includes(mechanics))) {
  throw new Error('Choose baseline, resistance, crease or both with --stage282.');
}
if (values.stage31 !== undefined && (!['control', 'motor', 'full'].includes(values.stage31) ||
    mechanics !== 'both' || values['retrieval-off'] || values['pilot-secret-file'] || values['pilot-port'] ||
    (values.social && !values['invitations-disabled']))) {
  throw new Error('Stage 3.1 requires control, motor or full with --stage282 --mechanics both and listener-free social retrieval with invitations disabled.');
}
if ((values.stage34 !== undefined && values.stage33 !== 'full') ||
    (!values.stage34 && (values['pursuit-sheet'] !== undefined || values['pursuit-calibration'] !== undefined))) {
  throw new Error('Stage 3.4 requires --stage33 full and a pursuit mode.');
}
const thoughtOptions = ['stage34', 'pursuit-calibration', 'pursuit-sheet', 'thought-33b-experiment', 'thought-exclusions', 'thought-archive-mib', 'thought-cutoffs'];
if (values.stage33 !== undefined && (!['shadow', 'comparison', 'full'].includes(values.stage33) ||
    values.stage31 !== 'full' || !values.social || !values['invitations-disabled'] ||
    values['probe-decisions'] !== undefined || values.indefinite) ||
    !values.stage33 && thoughtOptions.some(k => values[k] !== undefined)) {
  throw new Error('Stage 3.3 requires shadow, comparison or full with --stage31 full --stage282 --mechanics both --social --invitations-disabled.');
}
if (admin.length > 1 || (values.inspect && admin.length)) throw new Error('Choose one administrative operation.');
if (values.inspect) {
  if (!values.output) throw new Error('Provide --output.');
  console.log(await readFile(resolve(values.output, 'status.json'), 'utf8'));
  process.exit(0);
}
for (const name of ['output', 'foundation', 'bayes', 'temporal', 'cache']) {
  if (!values[name]) throw new Error(`Provide --${name}.`);
}
const target = values.indefinite ? Infinity : Number(values.decisions);
if (values.indefinite ? values.decisions !== undefined : !Number.isSafeInteger(target) || target < 1) {
  throw new Error('Provide a positive --decisions lifetime total or explicitly pass --indefinite.');
}
if (!values['skip-diagnostics'] && !values['stage15-cases']) {
  throw new Error('Provide --stage15-cases for the retention battery.');
}
const probe = values['probe-decisions'] === undefined ? null : Number(values['probe-decisions']);
if (probe !== null && (!Number.isSafeInteger(probe) || probe < 1 || probe > Number(values['episode-decisions']) ||
    values['pilot-secret-file'])) throw new Error('A human-free probe has at most one episode and no listener.');
if ((values['pilot-secret-file'] || values['pilot-port'] || values['retrieval-off'] || values['invitations-disabled'] || probe) && !values.social) {
  throw new Error('Private pilot options require --social on a fork.');
}
if (values.social && (values.indefinite || admin.length)) throw new Error('Use a finite, separately authorized plan for a social worker.');
const root = resolve(values.output);
const args = ['--output', root, '--node', process.execPath, '--run-target', values.indefinite ? 'indefinite' : String(target)];
if (values['from-decisions'] !== undefined) args.push('--from-decisions', values['from-decisions']);
for (const name of ['foundation', 'bayes', 'temporal', 'cache', 'stage15-cases']) {
  if (values[name]) args.push(`--${name}`, resolve(values[name]));
}
for (const name of [...Object.keys(numbers), 'milestones']) args.push(`--${name}`, values[name]);
if (values['skip-diagnostics']) args.push('--skip-diagnostics');
if (values.continuation35) {
  if (admin.length || !values.social || !values['invitations-disabled'] || values.stage34 !== 'guided' ||
      values['pursuit-sheet'] !== undefined || values['pilot-secret-file'] || probe !== null) {
    throw new Error('Use the verified listener-free Guided continuation.');
  }
  args.push('--continuation35');
}
if (values.social) args.push('--social');
if (values.stage28) args.push('--stage28');
if (values.stage281) args.push('--stage281');
if (values.stage31) args.push('--stage31', values.stage31);
if (values.stage33) {
  args.push('--stage33', values.stage33, '--invitations-disabled');
  for (const option of thoughtOptions) if (values[option] !== undefined) args.push('--' + option, values[option]);
}
if (mechanics) args.push('--stage282', '--mechanics', mechanics);
if (values['no-construction-gallery']) args.push('--no-construction-gallery');
if (values['retrieval-off']) args.push('--retrieval-off');
if (probe !== null) args.push('--observational-probe');
if (admin.length) {
  const worker = spawn(values.python ?? process.env.WORLDMODEL_PYTHON ?? 'python',
    ['-m', 'worldmodel.continual_lifetime', ...args, '--' + admin[0]], {stdio: ['ignore', 'inherit', 'inherit']});
  const [code] = await once(worker, 'exit');
  process.exit(code ?? 1);
}
let stop = false, pilot;
const lifetime = {args, stage31: values.stage31, materialEdges: Boolean(values.stage28 || values.stage281 || values.stage282),
  ...((values.stage281 || values.stage282) && {visualPredictor: 'next-view-v1'}),
  ...(mechanics && {mechanics, constructionGallery: !values['no-construction-gallery']})};
for (const event of ['SIGINT', 'SIGTERM']) process.on(event, () => {
  stop = true;
  lifetime.social?.disable();
});
if (values.social) process.on('SIGHUP', () => lifetime.social?.disable('operator-disabled'));
const allowed = Number(values['episode-decisions']);
const {createPlayer} = await import('./worldmodel-bridge.mjs');
const player = await createPlayer({
  visuotactile: true, seed: Number(values.seed), output: resolve(root, '_capture'),
  model: resolve(values.foundation), bayes: resolve(values.bayes),
  maxDecisions: allowed, maxCommands: Number(values['max-commands']),
  python: values.python, threads: Number(values.threads), lifetime,
});
try {
  let {status, paper} = await player.lifetimeStatus();
  if (values.social) {
    const {SocialTurns} = await import('./social-turns.mjs');
    const {lineageId, anchor} = JSON.parse(await readFile(resolve(root,'lineage.json'),'utf8'));
    if (probe !== null && status.decisions !== anchor.decisions) throw new Error('A probe runs once from its recorded anchor.');
    lifetime.social = new SocialTurns(root,lineageId,{enabled:Boolean(values['pilot-secret-file'] && !values['invitations-disabled']),
      presenting:Boolean(values['pilot-secret-file'])});
    if (values['pilot-secret-file']) {
      const {startPilot} = await import('./social-http.mjs');
      pilot = await startPilot(lifetime.social,{port:Number(values['pilot-port'] ?? 8787),secretFile:resolve(values['pilot-secret-file']),
        assetsDirectory:fileURLToPath(new URL('../.social-build/', import.meta.url))});
    }
  }
  // Leave the approved plan intact. A diagnostic copy stops at the selected sheet boundary.
  const trialStop = values['pursuit-sheet'] === undefined ? Infinity :
    Number(values['pursuit-sheet']) + Number(values['paper-decisions']);
  const end = Math.min(target, trialStop, probe === null ? Infinity : status.decisions + probe);
  const remaining = () => values.continuation35 ? status.continuation35.until - status.stage35.B : Infinity;
  while (!stop && status.decisions < end && remaining() > 0) {
    const cap = Math.min(allowed, remaining(), end - status.decisions, status.recoveryEpisodeDecisions ?? Infinity, paper?.remaining ?? Infinity);
    lifetime.social?.begin(status.episodes+1,status.decisions,status.disk,paper);
    const episode = await player.playEpisode(undefined, undefined, 'compact', {
      episodeIndex: status.episodes, start: status.decisions, maxDecisions: cap, paper, eye35: status.stage35,
    });
    ({status, paper} = await player.commitEpisode(episode.directory));
    console.log(JSON.stringify({episodes: status.episodes, decisions: status.decisions,
      optimizerSteps: status.optimizerSteps, B: status.stage35?.B, report: resolve(root, 'report.html')}));
    if (!stop && status.decisions < end && remaining() > 0) ({status, paper} = await player.lifetimeStatus());
  }
  console.log(JSON.stringify({episodes: status.episodes, decisions: status.decisions,
    optimizerSteps: status.optimizerSteps, paper:status.paper, status: resolve(root, 'status.json')}));
} finally {
  await pilot?.close();
  lifetime.social?.db.close();
  await player.close();
}
