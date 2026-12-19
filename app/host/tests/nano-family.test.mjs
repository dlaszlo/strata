import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { KNOWN_KEYS, checkRunConfig } from '../server/run-config-check.mjs';
import { isNano } from '../server/nano.mjs';

const nano = extra => JSON.stringify({ exe: 'strata-nano', arch: 'nano', args: ['--model', 'm.gguf', '--ctx', '262144'], ...extra });
const problems = text => checkRunConfig(text).issues.filter(i => i.level === 'error' || i.level === 'warning');

test('isNano reads the arch', () => {
  assert.equal(isNano({ arch: 'nano' }), true);
  assert.equal(isNano({ arch: 'comet' }), false);
  assert.equal(isNano(null), false);
});

test('nano_history is a known true/false key', () => {
  assert.ok(KNOWN_KEYS.has('nano_history'));
  assert.deepEqual(problems(nano({ nano_history: false })), []);
  assert.ok(problems(nano({ nano_history: 'no' })).some(i => i.key === 'nano_history'));
});

test("Nano's reasoning words", () => {
  for (const word of ['none', 'off', 'low', 'medium', 'high', 'xhigh', 'max']) {
    assert.deepEqual(problems(nano({ reasoning_effort: word })), [], word);
  }
  assert.ok(problems(nano({ reasoning_effort: 'extreme' })).some(i => i.key === 'reasoning_effort'));
  // max is a Nano level, not a level of the other models
  assert.ok(problems(JSON.stringify({ exe: 'strata', args: [], reasoning_effort: 'max' })).some(i => i.key === 'reasoning_effort'));
});

test('the profile draft passes the checker', async () => {
  const text = await readFile(new URL('../../../engine/src/nano/nano-profile.draft.json', import.meta.url), 'utf8');
  assert.deepEqual(problems(text), []);
});
