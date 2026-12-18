import test from 'node:test';
import assert from 'node:assert/strict';
import { checkRunConfig } from '../server/run-config-check.mjs';

function issues(key, value) {
  const { issues } = checkRunConfig(JSON.stringify({ exe: 'test', args: [], [key]: value }));
  return issues.filter(i => i.key === key).map(i => i.code);
}

for (const key of ['comet_history', 'qwen4_history']) {
  test(`${key} is a boolean run setting`, () => {
    for (const value of [false, true, null]) assert.deepEqual(issues(key, value), []);
    for (const value of [0, 'true', {}]) assert.deepEqual(issues(key, value), ['bool']);
  });
}

for (const key of ['conversation_cache_gb', 'conversation_disk_total_gb']) {
  test(`${key} accepts zero and fractional GiB`, () => {
    for (const value of [0, 0.5, 8, null]) assert.deepEqual(issues(key, value), []);
    for (const value of [-1, true, '8']) assert.deepEqual(issues(key, value), ['number-range']);
  });
}
