/**
 * What a person sees when several parts work together: the real page modules over one real chat library, with a scripted host (helpers/two-windows-rig.mjs).
 *  - a plan of a Read only chat starts at the first press: nothing but its message goes to the host;
 *  - a chat whose background command still runs goes to Trash, although the end of the command comes in that moment;
 *  - the board, its count and the sound tell a paused goal and a stopped answer from finished work;
 *  - a message into a running answer copies no card;
 *  - an answer that another window asked for is followed by a window that shows the chat, and that window changes nothing in it meanwhile;
 *  - a message for a chat that another window works in is not sent: it stays in the box and the chat stays as it is;
 *  - messages that wait go out one after the other; a window that only looks on keeps the words in the box;
 *  - a page of the assistant's browser that was closed while the event stream was away is not shown any longer;
 *  - the steps of the browser, the button of the helpers and the name of a branch are in the language of the page;
 *  - every text names a mode as the menu does;
 *  - a choice in the settings outlives the choices of another open window.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';
import { mount } from './helpers/small-react.mjs';
import { MODE_PRESETS } from '../server/agent/profile.mjs';
import { PLAN_ONLY, planDecision } from '../server/agent/plugins/strata-gate.mjs';

const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] } };
const plan = (state, updatedAt) => ({ id: 'plan_1', title: 'Pagoda', state, updatedAt, steps: [{ id: 's1', text: 'Build it' }] });

for (const [name, press] of [['Approve & run', (w, id) => w.approvePlan(id, 'plan_1')], ['Start as goal', (w, id) => w.startPlanGoal('plan_1', id)]])
  test(`a plan of a Read only chat starts at the first press of "${name}"`, async t => {
    const sent = [], { open } = await profile(t, {
      get: path => BOOT[path] ?? null,
      post: async path => { if (/chat|plan/.test(path)) sent.push(path); return /plan/.test(path) ? { plan: plan('approved', '2026-12-25T10:01:00Z'), prompt: 'Carry out the plan.' } : {}; },
      stream: async (path, body, frame) => { sent.push(`${path} ${body.mode}`); frame(start); if (sent.length === 1) frame({ type: 'plan', plan: plan('proposed', '2026-12-25T10:00:00Z') }); frame({ type: 'delta', text: 'ready' }); frame(done); },
    });
    const w = await open(); await w.bootstrap(); const { id } = w.newSession(); w.setChatPreferences(id, { mode: 'plan' });
    await w.sendMessage('/plan build a pagoda'); assert.deepEqual(sent, ['/api/chat/stream plan']);
    await press(w, id);
    assert.match(sent.at(-1), /^\/api\/(chat\/stream|plan\/start-goal) manual$/);
    assert.ok(!sent.includes('/api/chat/mode'), 'no change of the mode beside the message, the host would refuse the message: ' + sent.join());
    assert.equal(w.chat(id).preferences.mode, 'manual');
  });

test('a chat goes to Trash while its background command ends, and its card is right after Undo', async t => {
  const END = { state: 'done', verb: 'Ran a command', exit: 0, note: 'It was stopped.' }, host = { jobs: { job_1: null },
    get: path => BOOT[path] ?? (path.startsWith('/api/agent/pending') ? { jobs: host.jobs, pending: [] } : null),
    stream: async (path, body, frame) => { frame(start); frame({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state: 'done', background: 'job_1', result: 'It runs in the background.' } }); frame({ type: 'delta', text: 'started' }); frame(done); } };
  const { open, store } = await profile(t, host), w = await open(); await w.bootstrap();
  const { id } = w.newSession(); await w.sendMessage('serve'); await w.flushSessions();
  // The host ends the commands of the chat first, and tells every window.
  const files = globalThis.fetch; let ends = true;
  globalThis.fetch = async (url, init) => { if (url === '/api/chats/trash' && ends) { ends = false; host.jobs = { job_1: END }; host.event({ event: 'agent-card', data: { chatId: id, job: 'job_1', ...END } }); await wait(20); } return files(url, init); };
  assert.equal(await w.changeTrash(id), true, JSON.stringify(w.getState().toasts));
  await w.flushSessions();
  assert.ok(w.chat(id).trashedAt); assert.equal(w.getState().activeSession, null);
  assert.deepEqual([w.said().at(-1), w.getState().sessionSave, (await store.listVersions(id)).length], ['Moved to Trash', null, 0]);
  w.getState().toasts.at(-1).action.run(); await until(() => !w.chat(id).trashedAt, 'Undo');
  await until(() => w.chat(id).messages.at(-1).tools[0].exit === 0, 'the end of the command');
  await w.flushSessions(); assert.equal((await store.listVersions(id)).length, 0);
});

test('the board: a paused goal waits for the person and a stopped answer is no finished one, also after a restart', async t => {
  const ends = { Pause: { goalPhase: 'paused' }, Stop: { finishReason: 'aborted', cancelled: true }, Good: { goalPhase: 'complete' } }, sounds = [];
  t.after(() => { delete globalThis.Audio; }); globalThis.Audio = class { play() { sounds.push(1); } };
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'The work.' }); await wait(20); frame({ ...done, durationMs: 60_000, ...ends[body.message] }); } });
  const w = await open(); await w.bootstrap(); w.setDoneSound(true);
  const chats = {}, heard = [];
  for (const name of Object.keys(ends)) { chats[w.newSession().id] = name; const run = w.sendMessage(name); w.newSession(); await run; heard.push(sounds.length); }
  await w.flushSessions(); assert.deepEqual(heard, [0, 0, 1], 'only the finished work is told by the sound');
  const board = page => { const b = page.boardCards({ tasks: [], sessions: page.getState().sessions, liveChats: [], loopChats: [], pending: [], activeSession: null, now: Date.now() }); return [b.need, b.columns.attention.map(c => [chats[c.id], c.reason.kind]), b.columns.done.map(c => `${chats[c.id]}: ${c.chip.text}`).sort()]; };
  for (const page of [w, await open()]) assert.deepEqual(board(page), [1, [['Pause', 'goal-paused']], ['Good: Finished', 'Stop: Stopped by you']]);
});

test('a message into a running answer leaves the card of the running command where it is: one card', async t => {
  const card = state => ({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state } });
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'one' }); frame(card('running')); frame({ type: 'agent-follow-up', message: { id: 'f1', text: 'hurry', at: new Date().toISOString() } }); frame(card('done')); frame({ type: 'delta', text: 'two' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('build'); await w.flushSessions();
  const b = await open(); await b.bootstrap(); b.selectSession(id); await until(() => b.chat(id).messages.length === 4, 'the next start reads the chat');
  for (const page of [w, b]) assert.deepEqual(page.chat(id).messages.map(m => [m.content, (m.tools ?? []).map(x => x.state).join()]), [['build', ''], ['one', 'done'], ['hurry', ''], ['two', '']]);
});

/** A host that runs one answer; every window that attaches hears it. `finish()` ends it. */
async function answering(t) {
  const host = { posts: [], turn: null,
    get: path => path === '/api/chat/active' ? { turns: host.turn ? [{ chatId: host.turn.id, requestId: host.turn.requestId, attached: true }] : [], woken: [] } : BOOT[path] ?? null,
    post: async (path, body) => { host.posts.push([path, body]); if (path === '/api/chat/stop') finish(true); return path === '/api/chat/mode' ? { applied: true } : {}; },
    stream: async (path, body, frame, ApiError) => {
      const { requestId, sessionId } = body, attached = path === '/api/chat/attach', turn = host.turn;
      if (attached && turn?.requestId !== requestId) throw new ApiError('There is no turn to take over.', 404);
      if (!attached) host.turn = { id: sessionId, requestId, over: Promise.withResolvers() };
      const { over } = host.turn;
      frame({ ...start, requestId, ...(attached ? { resumed: true, follower: true } : {}) });
      frame(attached ? { type: 'resync', requestId, content: 'one', reasoning: '' } : { type: 'delta', text: 'one' });
      const cancelled = await over.promise;
      if (!cancelled) frame({ type: 'delta', text: ' two' });
      frame({ ...done, requestId, ...(cancelled ? { cancelled: true } : {}) });
    } };
  const finish = stopped => { host.turn?.over.resolve(stopped); host.turn = null; };
  t.after(() => finish());
  const p = await profile(t, host), a = await p.open(); await a.bootstrap(); const { id } = a.newSession(); await a.flushSessions();
  const b = await p.open(); await b.bootstrap();
  return { ...p, host, finish, a, b, id };
}
const both = x => [x.a, x.b].map(w => [w.rows(x.id).at(-1), !!w.chat(x.id).messages.at(-1).streaming, w.getState().sessionSave]);

test('what another window answers is changed by nobody else: rename, pin, archive, Trash and the model wait', async t => {
  const x = await answering(t), { a, b, id, store } = x;
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B has read the chat'); b.newSession(); await b.flushSessions();   // B knows it and looks at another one
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers'); await until(() => b.chat(id).messages.length === 2, 'B knows');
  const rev = store.rev(id);
  b.setChatPreferences(id, { mode: 'plan' }); assert.deepEqual([b.chat(id).preferences.mode, x.host.posts.filter(p => p[0] === '/api/chat/mode').map(p => p[1].mode), b.getState().toasts.length], ['plan', ['plan'], 0], 'a mode may be picked in every window: the host has it');
  for (const change of [() => b.renameSession(id, 'Other'), () => b.togglePin(id), () => b.toggleArchive(id), () => b.changeTrash(id), () => b.setChatPreferences(id, { thinking: 'High' })]) {
    for (const s of b.getState().toasts) b.dismissToast(s.id);
    await change(); assert.deepEqual(b.getState().toasts.filter(s => !s.leaving).map(s => s.title), ['Wait for this chat to finish.'], String(change));
  }
  await b.flushSessions(); assert.equal(store.rev(id), rev, 'B saved nothing');
  a.renameSession(id, 'Mine'); assert.equal(a.chat(id).title, 'Mine', 'the window of the answer may');
  x.finish(); await answer; await a.flushSessions(); await until(() => b.rows(id).at(-1) === 'one two' && !b.liveChatIds().length, 'B has the answer');
  assert.deepEqual(both(x), [['one two', false, null], ['one two', false, null]]);
  b.renameSession(id, 'Other'); await b.flushSessions(); await until(() => a.chat(id).title === 'Other', 'now B may');
  assert.equal((await store.listVersions(id)).length, 0);
});

for (const early of [true, false]) test(`a window that shows the chat ${early ? 'when another one asks' : 'later'} follows the answer, and its Stop works`, async t => {
  const x = await answering(t), { a, b, id, host, store } = x;
  if (early) { b.selectSession(id); await until(() => b.getState().activeSession === id, 'B shows the chat'); }
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers');
  if (!early) { assert.deepEqual(b.liveChatIds(), []); b.selectSession(id); }
  await until(() => b.liveChatIds().includes(id) && b.getState().streaming && b.rows(id).at(-1) === 'one', 'B follows');
  b.setChatPreferences(id, { mode: 'plan' }); await until(() => b.chat(id).preferences.mode === 'plan', 'the mode');
  assert.deepEqual(host.posts.filter(p => p[0] === '/api/chat/mode').map(([, p]) => [p.sessionId, p.mode]), [[id, 'plan']], 'the host is told');
  b.stopSession(id); await answer; await a.flushSessions(); await until(() => !b.liveChatIds().length, 'B is over');
  assert.deepEqual(both(x), [['one', false, null], ['one', false, null]]);
  assert.equal((await store.listVersions(id)).length, 0);
});

test('a message for a chat that another window works in: nothing is sent or saved, and it stays in the box', async t => {
  const x = await answering(t), { a, b, id, host, store } = x, sent = []; let taken = false;
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B has read the chat'); b.newSession(); await b.flushSessions();
  const { stream } = host; host.stream = (path, body, frame, ...more) => { sent.push(body.message); if (body.message !== 'and mine') return stream(path, body, frame, ...more); frame(start); frame(done); };
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers'); await until(() => b.chat(id).messages.length === 2, 'B knows');
  await b.sendMessage('and mine', { target: id, onAccepted: () => { taken = true; } });
  assert.ok(b.said().includes('The assistant is still answering'), b.said().join()); assert.equal(taken, false, 'the box keeps the text');
  x.finish(); await answer; await a.flushSessions(); await until(() => b.rows(id).at(-1) === 'one two', 'B has the answer'); await b.flushSessions();
  assert.deepEqual([a.rows(id), b.rows(id), (await store.listVersions(id)).length], [['count', 'one two'], ['count', 'one two'], 0]);
  assert.ok(!sent.includes('and mine'));
});

for (const other of [false, true]) test(`three messages wait for the end of an answer: ${other ? 'another window answers by then, all three are offered back' : 'all go out, in order'}`, async t => {
  const sent = [], host = { get: async path => { if (path !== '/api/chat/active') return BOOT[path] ?? null; await wait(20); return { turns: other && sent.length ? [{ chatId: 'x' + id, requestId: 'r', attached: true }, { chatId: id, requestId: 'r', attached: true }] : [], woken: [] }; },
    stream: async (path, body, frame, ApiError) => { if (path === '/api/chat/attach') throw new ApiError('There is no turn to take over.', 404); sent.push(body.message); frame({ ...start, requestId: body.requestId });
      if (sent.length === 1) for (const text of ['one', 'two', 'three']) w.parkMessage(id, text, body.requestId);
      frame({ type: 'delta', text: 'ready' }); frame({ ...done, requestId: body.requestId }); } };
  const { open } = await profile(t, host), w = await open(); await w.bootstrap(); const { id } = w.newSession();
  await w.sendMessage('go');
  if (other) { await until(() => w.said().includes('The assistant is still answering'), 'the refusal'); await wait(50); } else await until(() => sent.length === 4 && !w.liveChatIds().length, 'all four, not only ' + sent);
  assert.deepEqual(sent, other ? ['go'] : ['go', 'one', 'two', 'three']);
  assert.deepEqual([w.getState().parked[id], (w.chat(id).waitingInputs ?? []).map(m => m.text)], [undefined, other ? ['one', 'two', 'three'] : []]);
});

for (const whileBusy of ['queue', 'interject']) test(`a message written in the window that looks on (${whileBusy}) stays in its box`, async t => {
  const x = await answering(t), { a, b, id, host } = x, post = host.post;
  host.post = async (path, body) => { if (/steer|queue/.test(path)) throw new host.ApiError('Nothing to join.', 409); return post(path, body); };
  const stream = host.stream; host.stream = (path, body, frame, ApiError) => { host.ApiError = ApiError; return stream(path, body, frame, ApiError); };
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B shows the chat'); b.setWhileBusy(whileBusy);
  const answer = a.sendMessage('count'); await until(() => b.liveChatIds().includes(id) && b.rows(id).at(-1) === 'one', 'B follows');
  const screen = mount(b.ChatScreen); t.after(() => screen.close());
  const { composerRef, onSubmit } = screen.find('Composer')[0].props, box = composerRef.current;
  box.setDraft('and the tests too'); onSubmit('and the tests too', box);
  await until(() => b.said().length, 'a word about it'); await wait(50); screen.settle();
  assert.equal(box.getDraft(), 'and the tests too'); assert.deepEqual(b.said(), ['Wait for this chat to finish.']);
  x.finish(); await answer; await until(() => !b.liveChatIds().length, 'the end'); assert.equal(box.getDraft(), 'and the tests too');
});

test('a page of the browser that was closed while the event stream was away goes away; one that is still open stays', async t => {
  const page = sessionId => ({ sessionId, active: true, title: 'Shop', steps: [] }), host = { get: path => path.startsWith('/api/visual-browser/state') ? { state: path.endsWith('=open') ? page('open') : null } : BOOT[path] ?? null };
  const { open } = await profile(t, host), w = await open(); await w.bootstrap();
  for (const id of ['open', 'closed']) w.applyBrowserViewEvent(page(id));
  host.status('offline'); assert.ok(w.getBrowserViewState('closed'), 'nobody knows yet'); host.status('live');
  await until(() => !w.getBrowserViewState('closed'), 'the closed page'); assert.equal(w.getBrowserViewState('open').active, true);
});

test('in German: the steps of the browser panel, the button of the helpers and the name of a branch', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame({ type: 'agent', agent: { id: 'h1', name: 'Scanner', status: 'completed', description: 'Look' } }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('go'); w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words');
  const screen = mount(w.ChatScreen); t.after(() => screen.close());
  const words = n => [n.props.children].flat(9).filter(x => typeof x === 'string').join('');
  w.applyBrowserViewEvent({ sessionId: id, active: true, title: 'Shop', displayUrl: 'shop.html', steps: [{ id: 's1', at: 1, label: 'Opening a page in the browser', detail: 'shop.html' }] });
  await until(() => screen.find('span').some(n => n.props.className === 'vb-footer__latest'), 'the panel');
  assert.equal(words(screen.find('span').find(n => n.props.className === 'vb-footer__latest')), 'Eine Seite im Browser wird geöffnet · shop.html');
  const helpers = screen.find('button').find(n => n.props.className === 'chat-agents').props;
  assert.deepEqual([helpers.title, helpers['aria-label']], Array(2).fill(`${w.tr('{0} working / {1} not working', [0, 1])} · ${w.tr('View subagent overview')}`)); assert.doesNotMatch(helpers.title, /working|overview/);
  const branch = w.branchFrom(w.chat(id).messages.at(-1).id); assert.match(w.chat(branch).title, / \(2\)$/, 'a number, the same in every language');
});

test('a skill is saved with the words that its form was opened with: the host sees a change of another window', async t => {
  const skill = { id: 'my-notes', name: 'Notes', description: '', body: 'Old words.', triggers: ['note'], enabled: true, source: 'created' }, sent = [];
  const { open } = await profile(t, { patch: async (path, body) => { sent.push([path, body]); return [{ ...skill, body: body.body }]; } }), w = await open();
  await w.editSkill(skill, { body: 'New words.' });
  assert.deepEqual(sent, [['/api/skills/my-notes', { body: 'New words.', was: { body: 'Old words.' } }]]); assert.equal(w.getState().skills[0].body, 'New words.');
});

test('texts for the person and the model name a mode as the menu does', () => {
  const dir = new URL('../src/locales/', import.meta.url), menu = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');
  for (const mode of ['manual', 'plan', 'bypass']) assert.ok(menu.includes(`value: '${mode}'`) && menu.includes(`label: '${MODE_PRESETS[mode].name}'`), mode);
  const texts = readdirSync(dir).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(new URL(f, dir), 'utf8'))));
  assert.deepEqual([...texts, PLAN_ONLY, planDecision({ name: 'mcp__x__y' }).reason].filter(x => /\b(?:Manual|Bypass|Plan) mode\b|\b(?:in|to|or|and) (?:Manual|Bypass|Plan)\b|\bBypass permissions\b/.test(x)), []);
});

/** The words that a drawn element holds. */
test('a choice in the settings stays when another open window saves one of its own; how new chats start counts in every window', async t => {
  const tell = [], before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (name, f) => { if (name === 'storage') tell.push(f); };
  const { open } = await profile(t); (await open()).setChatDefaults({ mode: 'bypass' });
  const a = await open(), b = await open();
  a.setChatDefaults({ mode: 'manual' }); a.setWhileBusy('queue'); a.setTheme('dark'); a.setNumberQuotes(true); a.setHideFailedTools(true);
  b.toggleRail();
  const { chatDefaults, whileBusy, theme, numberQuotes, hideFailedTools, rail } = (await open()).getState();
  assert.deepEqual([chatDefaults.mode, whileBusy, theme, numberQuotes, hideFailedTools, rail], ['manual', 'queue', 'dark', true, true, true]);
  for (const f of tell) f({ key: 'strata.prefs.v2' });   // the browser tells the other windows
  assert.equal(b.newSession().preferences.mode, 'manual');
  b.setChatDefaults({ thinking: 'High' }); assert.deepEqual((await open()).getState().chatDefaults, { ...chatDefaults, thinking: 'High' });
});
