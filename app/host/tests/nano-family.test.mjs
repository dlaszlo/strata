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
  for (const word of ['none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']) {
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

test('Nano CPU vision needs a reader and weights with a bounded image size', () => {
  const vision = { python: 'converter/bin/python', weights: 'vision.safetensors' };
  assert.deepEqual(problems(nano({ nano_vision: vision })), []);
  assert.deepEqual(problems(nano({ nano_vision: { ...vision, max_edge: 448, threads: 4 } })), []);
  for (const bad of [false, {}, { ...vision, max_edge: 1541 }, { ...vision, threads: 0 }]) {
    assert.ok(problems(nano({ nano_vision: bad })).some(i => i.key === 'nano_vision'));
  }
});
