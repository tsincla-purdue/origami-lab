import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {expect, it, vi} from 'vitest';
import {lmstudioController, replayEpisode, runEpisode} from '../src/clydie/episode';

for (const path of ['../docs/verification/clydie-v0/a.json.gz', './fixtures/clydie-v01-replay.json.gz']) {
  it(`replays historical sensations in ${path}`, () => {
    const record = JSON.parse(gunzipSync(readFileSync(new URL(path, import.meta.url))));
    expect(record.trajectory.version).toBe(1);
    expect(record.trajectory.entries[0].feedback.contact).toBe('edge');
    expect(replayEpisode(record).status).toBe('verified');
    const relabeled = {...record, trajectory: {...record.trajectory, version: 2}};
    expect(() => replayEpisode(relabeled)).toThrow(/disagrees/);
  });
}

it('replays a frozen version 2 episode with its original stationary corner recontacts', () => {
  const path = new URL('./fixtures/clydie-v02-stationary.json.gz', import.meta.url);
  const record = JSON.parse(gunzipSync(readFileSync(path)));
  expect(record.trajectory.version).toBe(2);
  expect(record.trajectory.entries[1].feedback).toMatchObject({
    contact: 'corner', landmark: {kind: 'corner', intensity: 1},
    events: [{kind: 'contact-lost'}, {kind: 'contact', contact: 'corner'}],
  });
  expect(replayEpisode(record).status).toBe('verified');
  expect(() => replayEpisode({...record, trajectory: {...record.trajectory, version: 3}})).toThrow(/disagrees/);
});

it('replays version 3 native calls with their original endpoint-only tool results', () => {
  const path = new URL('./fixtures/clydie-v3-native.json.gz', import.meta.url);
  const record = JSON.parse(gunzipSync(readFileSync(path)));
  expect(record.version).toBe(3);
  expect(JSON.parse(record.decisions[0].tool.result.content)).not.toHaveProperty('positions');
  expect(replayEpisode(record).status).toBe('verified');
  expect(() => replayEpisode({...record, version: 4})).toThrow(/recorded tool call or host result/);
});

it('reproduces the pre-curiosity v4 baseline messages and motor trajectory', async () => {
  const path = new URL('./fixtures/clydie-v4-baseline.json.gz', import.meta.url);
  const record = JSON.parse(gunzipSync(readFileSync(path)));
  expect(replayEpisode(record).status).toBe('verified');
  let i = 0;
  const requests = [];
  vi.stubGlobal('fetch', async (_url, init) => {
    requests.push(JSON.parse(init.body).messages);
    return Response.json({choices: [{message: JSON.parse(record.decisions[i++].raw)}]});
  });
  try {
    const controller = lmstudioController('mock', {interaction: 'native-tools', toolChoice: 'auto', context: record.controller.context});
    const current = await runEpisode(controller, record.settings, record.initial);
    expect(current.version).toBe(6);
    expect(requests).toEqual(record.decisions.map(d => d.responseMetadata.messages));
    expect(current.controller).toEqual(record.controller);
    expect(current.trajectory).toEqual(record.trajectory);
    expect(current.experiment).toEqual(record.experiment);
  } finally { vi.unstubAllGlobals(); }
});

it.each([4, 5])('replays original correction messages in archived v%i native history', version => {
  const path = new URL(`./fixtures/clydie-v${version}-corrections.json.gz`, import.meta.url);
  const record = JSON.parse(gunzipSync(readFileSync(path)));
  const messages = record.decisions[3].responseMetadata.messages;
  expect(messages.map(m => m.role)).toEqual(['system', 'user', 'assistant', 'tool', version === 5 ? 'system' : 'user']);
  expect(replayEpisode(record).status).toBe('verified');
  expect(() => replayEpisode({...record, version: 6})).toThrow(/recorded model input/);
  messages.pop();
  expect(() => replayEpisode(record)).toThrow(/recorded model input/);
});

it('replays early v6 episodes that compacted the snapshot before rejected prose', () => {
  const path = new URL('./fixtures/clydie-v6-prose-compaction.json.gz', import.meta.url);
  const record = JSON.parse(gunzipSync(readFileSync(path)));
  expect(replayEpisode(record).status).toBe('verified');
  record.memoryPolicy.rejectedProse = 'truncate-before-observations';
  expect(() => replayEpisode(record)).toThrow(/recorded model input/);
});
