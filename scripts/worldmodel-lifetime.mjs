import {createHash} from 'node:crypto';
import {copyFile, mkdtemp, readFile, rm} from 'node:fs/promises';
import {join} from 'node:path';
import {createPlayer} from './worldmodel-bridge.mjs';

export const fingerprint = async file => createHash('sha256').update(await readFile(file)).digest('hex');

// A staged learner never resumes from uncommitted writes. The caller publishes its manifest last.
export async function stagedPlayer(root, output, last, options) {
  const stage = await mkdtemp(join(output, '.stage-'));
  const resume = join(stage, 'state.pt');
  let player;
  async function close() {
    try { await player?.close(); }
    finally { await rm(stage, {recursive: true, force: true}); }
  }
  try {
    if (last) {
      const saved = join(root, last.checkpoint);
      if (await fingerprint(saved) !== last.checkpointFingerprint) throw new Error(`Changed checkpoint: ${saved}.`);
      await copyFile(saved, resume);
    }
    player = await createPlayer({...options, output, resume, durable: true});
    return {playEpisode: player.playEpisode, close, async archive(directory) {
      const path = join(directory, 'checkpoint.pt');
      await copyFile(resume, path);
      return {path, fingerprint: await fingerprint(path)};
    }};
  } catch (error) {
    await close();
    throw error;
  }
}
