import {readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {auditEpisode, replayEpisode, importExperiment} from '../.worldmodel-build/index.js';

const [directory, mode] = process.argv.slice(2);
if (!directory || (mode && mode !== '--research')) {
  throw new Error('Use worldmodel:replay -- DIR [--research].');
}
const episode = JSON.parse(await readFile(join(directory, 'episode.json'), 'utf8'));
const canonical = importExperiment(await readFile(join(directory, 'experiment.json'), 'utf8'));
if (JSON.stringify(canonical) !== JSON.stringify(importExperiment(JSON.stringify(episode.experiment))) ||
    replayEpisode(episode).status !== 'verified') throw new Error('Motor or material replay failed.');
if (mode) {
  const log = JSON.parse(await readFile(join(directory, 'worldmodel.json'), 'utf8'));
  if (log.logMode === 'compact') throw new Error('Research export requires a full model log.');
  const states = new Map(log.decisions.map(row => [row.decision, row.stateAfter]));
  const rows = auditEpisode(episode).filter(row => states.get(row.decision))
    .map(row => ({...row, state: states.get(row.decision)}));
  await writeFile(join(directory, 'research.json'), JSON.stringify({version: 1, rows}, null, 2));
}
console.log('Motor and canonical material replay verified.');
