import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createModelDownloads} from '../web_dist/model-downloads.mjs';
import {environments} from '../web_dist/environments.mjs';

const manifest = JSON.parse(fs.readFileSync(new URL('../web_dist/downloads/manifest.json', import.meta.url)));
let reads = 0;
const downloads = createModelDownloads(async () => { reads++; return manifest; });
for (const env of Object.values(environments)) {
  const raw = JSON.parse(fs.readFileSync(new URL('../web_dist/' + env.file, import.meta.url)));
  const policy = env.decode(raw);
  const found = await downloads.forPolicy(env.name, policy.sha256);
  assert(found && found.checkpoint_sha256 === policy.sha256, env.name);
  assert.equal(await downloads.forPolicy(env.name, '0'.repeat(64)), null);
}
assert.equal(reads, 1, 'Metadata is shared, not model weights loaded eagerly');
assert.equal(await downloads.forPolicy('Unknown-v1', '1'.repeat(64)), null);
assert.equal(await downloads.forPolicy('CartPole-v1', null), null);
const example = manifest.models['CartPole-v1'];
for (const file of ['https://example.com/model.zip', 'downloads/../private.zip', 'javascript:alert(1)']) {
  const bad = createModelDownloads(async () => ({...manifest, models: {'CartPole-v1': {...example, file}}}));
  await assert.rejects(bad.forPolicy('CartPole-v1', example.checkpoint_sha256));
}
let attempts = 0;
const retry = createModelDownloads(async () => { if (!attempts++) throw new Error('offline'); return manifest; });
await assert.rejects(retry.forPolicy('CartPole-v1', example.checkpoint_sha256));
assert(await retry.forPolicy('CartPole-v1', example.checkpoint_sha256));
console.log('14 matching download links; mismatched policies, invalid paths, lazy metadata caching and retry checked.');
