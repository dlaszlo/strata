/**
 * Page flows around queued messages and goals. Node caches one module per window,
 * so run these in their own test process to bound the heap on smaller runners.
 *  - words that wait and words that do not are told apart, also after a look into another chat or a reload;
 *  - a message that the host still keeps behind a goal stands there once, and goes away once;
 *  - "/goal pause" and the like reach the goal that runs, also when messages wait for the end of the reply;
 *  - a chat is named after the words of the person, its export keeps the letters of the name, and one in Trash says so.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';
import { mount, problems } from './helpers/small-react.mjs';

const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] } };
const say = e => Array.isArray(e) ? e.map(say).join('') : typeof e === 'string' ? e : e?.$ ? say(e.props.children) : '';

for (const back of ['a look into another chat', 'a reload']) test(`after ${back} waiting words say "Unsent" at once, and what is queued then waits and goes out`, async t => {
  location.hash = ''; const reload = back === 'a reload', sent = [], ends = []; let turn, ApiError;
  const host = { get: path => path === '/api/chat/active' ? { turns: turn ? [{ ...turn, attached: !reload }] : [], woken: [] } : BOOT[path] ?? null,
    post: async path => { if (/queue|steer/.test(path)) throw new ApiError('Nothing to join.', 409); return {}; },
    stream: async (path, { message, requestId, sessionId: chatId }, frame, E) => {
      ApiError = E; const again = path === '/api/chat/attach'; if (!again) sent.push(message);
      frame({ ...start, requestId, ...(again ? { resumed: true, follower: !reload } : {}) });
      if (sent.length === 1) { frame(again ? { type: 'resync', requestId, content: 'one', reasoning: '' } : { type: 'delta', text: 'one' }); turn = { chatId, requestId }; await new Promise(r => { if (again || !reload) ends.push(r); }); turn = null; }
      frame({ type: 'delta', text: ' two' }); frame({ ...done, requestId });
    } };
  const { open, down } = await profile(t, host); let w = await open(); await w.bootstrap(); w.setWhileBusy('queue'); const { id } = w.newSession();
  const show = page => { const s = mount(page.ChatScreen); t.after(() => s.close()); return { waiting: () => s.find('div').filter(n => n.props.className === 'parked__item').map(n => say(n.props.children)),
    async type(text) { const { composerRef, onSubmit } = s.find('Composer')[0].props, box = composerRef.current; box.setDraft(text); onSubmit(text, box); await until(() => !box.getDraft(), 'the box is empty'); } }; };
  void w.sendMessage('go'); await until(() => w.rows(id).at(-1) === 'one', 'it answers');
  let screen = show(w); await screen.type('first'); assert.deepEqual(screen.waiting(), ['Waiting to sendfirst']);
  if (reload) { down.add(w.WINDOW_ID); w = await open(); await w.bootstrap(); } else w.newSession();
  w.selectSession(id); await until(() => w.getState().activeSession === id && w.liveChatIds().includes(id), 'the chat is shown and answers');
  screen = show(w); assert.deepEqual(screen.waiting(), ['UnsentfirstRestore draft']);
  await screen.type('second'); assert.deepEqual(screen.waiting(), ['UnsentfirstRestore draft', 'Waiting to sendsecond']);
  if (!reload) {   // what another window does with its words is not known here
    const b = await open(); await b.bootstrap(); b.selectSession(id); await until(() => b.liveChatIds().includes(id) && b.rows(id).at(-1) === 'one', 'B follows');
    assert.equal(b.chat(id).waitingInputs.length, 2); assert.deepEqual(show(b).waiting(), []);
  }
  for (const end of ends) end(); await until(() => sent.length === 2 && !w.liveChatIds().length, 'the second message, not only ' + sent);
  assert.deepEqual([sent, screen.waiting()], [['go', 'second'], ['UnsentfirstRestore draft']]);
});

test('a message that waits in the host behind a paused goal has one row, not a second one with "Restore draft"; taken back, it is gone', async t => {
  location.hash = ''; const q = { id: 'q1', text: 'the moon page', deliverAt: 'end' }; let queue = [];
  const { open } = await profile(t, { get: path => path.startsWith('/api/chat/queue') ? { queue } : BOOT[path] ?? null, post: async path => path === '/api/chat/queue/cancel' ? { queue: queue = [] } : {},
    stream: async (_, body, frame) => { frame(start); queue = [q]; frame({ type: 'queued-message', state: 'queued', message: q, queue }); frame({ type: 'delta', text: 'one' }); frame({ ...done, goalPhase: 'paused' }); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('/goal x'); assert.equal(w.chat(id).waitingInputs.length, 1, 'the page keeps its own copy');
  const screen = mount(w.ChatScreen); t.after(() => screen.close()); const rows = () => ['queued__bubble', 'parked__item'].map(c => screen.find('div').filter(n => n.props.className === c).map(n => say(n.props.children)));
  await until(() => rows()[0].length, 'the row'); assert.deepEqual(rows(), [['the moon page'], []]);
  screen.find('IconBtn').find(n => n.props.title === 'Cancel this message').props.onClick(); await until(() => !rows()[0].length, 'taken back'); await wait(20); screen.settle(); assert.deepEqual(rows(), [[], []]);
});

/** A host with one goal behind which words wait. `end(frames)` ends it with these frames; every further message is answered, with `hold` when its `frees` is called. `first(profile)` runs before the window opens; `turns`: what the host says that runs. Another window only looks on until the goal ends. */
async function goalEnds(t, first) {
  location.hash = ''; const sent = [], x = { sent, queue: [], goals: [], end: null, last: {}, hold: false, frees: [], turns: [], asked: 0 }, host = { get: path => path === '/api/chat/active' ? (x.asked++, { turns: x.turns, woken: [] }) : path.startsWith('/api/chat/queue') ? { queue: x.queue } : path === '/api/agent/pending' ? { chats: [], goals: x.goals } : path === '/api/tasks' ? { tasks: [] } : BOOT[path] ?? null,
    stream: async (path, { message, requestId }, frame) => { if (!message && (!x.hold || x.turns[0]?.attached)) { frame({ ...start, requestId, resumed: true, follower: true }); await (x.next ?? x.run); return frame({ ...done, requestId }); } if (message) sent.push(message); frame({ ...start, requestId, ...(message ? {} : { resumed: true, follower: false }) }); if (message === 'go') for (const f of await new Promise(r => { x.requestId = requestId; x.say = frame; x.end = r; })) frame(f); else if (x.hold) await new Promise(r => x.frees.push(r)); frame({ type: 'delta', text: 'ready' }); frame({ ...done, requestId, ...x.last }); } };
  const p = await profile(t, host); await first?.(p); sent.length = 0; const w = await p.open(); await w.bootstrap(); const { id } = w.newSession(), run = w.sendMessage('go'); await until(() => x.end, 'the goal runs'); return Object.assign(x, { ...p, w, id, run, host });
}
const WORDS = [{ id: 'q1', text: 'first' }, { id: 'q2', text: '/plan write a file' }], RELEASE = { type: 'queued-release', messages: WORDS, queue: [] };

for (const how of ['opened again', 'open when the app starts again', 'stopped before']) test(`a goal ends while another chat is open: the words behind it go out when its chat is ${how === 'stopped before' ? 'opened, but not when the person had stopped it' : how}`, async t => {
  const x = await goalEnds(t), { id, sent } = x; let { w } = x; if (how === 'opened again') w.parkMessage(id, 'mine', x.requestId); const own = how === 'opened again' ? ['mine'] : []; w.newSession(); if (how === 'stopped before') x.last = { cancelled: true, finishReason: 'aborted' }; x.end([RELEASE]); await x.run; await w.flushSessions(); await wait(50); const left = () => (w.chat(id).waitingInputs ?? []).map(m => m.text);
  assert.deepEqual([sent, left()], [['go'], [...own, ...WORDS.map(m => m.text)]], 'nothing is sent into a chat that nobody sees'); if (how.includes('start')) { w = await x.open(); w.selectSession(id); await wait(50); assert.equal(sent.length, 1, 'the app does not know its models yet'); await w.bootstrap(); x.host.status('offline'); x.host.status('live'); } else w.selectSession(id);
  if (how === 'stopped before') { await wait(100); assert.deepEqual([sent.length, left().length], [1, 2]); return; }
  await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, left(), w.getState().parked[id]], [['go', 'first', '/plan write a file'], own, undefined], 'what this page had parked itself is offered back, as always');
  w.newSession(); w.selectSession(id); await wait(50); assert.equal(sent.length, 3, 'once');
});

const texts = (w, id) => (w.chat(id).waitingInputs ?? []).map(m => m.text), BOTH = WORDS.map(m => m.text);
for (const how of ['ends', 'is stopped', 'is stopped while he is elsewhere']) test(`the next goal of the list works when the person comes back, and it ${how}: the words behind the first one ${how === 'ends' ? 'go out at its end' : 'stay unsent'}`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x; w.newSession(); x.end([RELEASE]); await x.run; await w.flushSessions(); x.hold = true; const next = w.sendMessage('goal 2', { target: id }); await until(() => x.frees.length, 'goal 2 works');
  if (!how.includes('elsewhere')) { w.setChatPreferences(id, { mode: 'bypass' }); w.selectSession(id); assert.deepEqual(w.getState().parked[id]?.map(m => m.text), BOTH, 'they say "Waiting to send"'); } x.hold = false; if (how !== 'ends') w.stopSession(id); x.frees[0](); await next;
  if (how === 'ends') { await until(() => sent.length === 4 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', 'goal 2', ...BOTH], []]); return; }
  await wait(50); w.newSession(); w.selectSession(id); await wait(100); assert.deepEqual([sent, texts(w, id)], [['go', 'goal 2'], BOTH]);
});

for (const how of ['the chat was opened again', 'the chat stood open at the end of the goal', 'the first answer fails']) test(`the person leaves while the first of the words behind a goal is being answered (${how}): the others ${how.includes('fails') ? 'stay unsent' : 'go out when he is back'}`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x, fails = how.includes('fails'), open = how.includes('stood'); if (!open) w.newSession(); x.hold = true; x.end([RELEASE]); await x.run; if (!open) { await w.flushSessions(); await wait(20); w.selectSession(id); }
  await until(() => x.frees.length, 'the first is being answered'); w.newSession(); x.hold = false; if (fails) x.last = { type: 'error', message: 'no' }; x.frees[0](); await until(() => !w.liveChatIds().length, 'answered'); x.last = {}; await wait(50);
  assert.deepEqual([sent, texts(w, id)], [['go', 'first'], [BOTH[1]]], 'nothing is sent into a chat that nobody sees'); w.selectSession(id); if (fails) await wait(100); else await until(() => sent.length === 3 && !w.liveChatIds().length, 'the second');
  assert.deepEqual([sent, texts(w, id)], fails ? [['go', 'first'], [BOTH[1]]] : [['go', ...BOTH], []]);
});

test('a goal ends while another chat is open and the host cannot say whether its last words arrived: nothing goes out by itself', async t => {
  const x = await goalEnds(t), { w, id, sent } = x; w.newSession(); x.end([{ ...RELEASE, messages: [WORDS[0]] }, { type: 'queued-release', uncertain: true, messages: [WORDS[1]], queue: [] }]); await x.run; await w.flushSessions(); await wait(20); w.selectSession(id); await wait(100);
  assert.deepEqual([sent, texts(w, id)], [['go'], BOTH]);
});

for (const how of ['is there a moment later', 'cannot be read']) test(`a goal ends while the person opens another chat, which ${how}: the words behind the goal are sent when its own chat is shown, what this page had parked itself is not`, async t => {
  const on = [], before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); }; let other, free; const x = await goalEnds(t, async p => { const a = await p.open(); await a.bootstrap(); other = a.newSession().id; await a.sendMessage('older'); a.newSession(); await a.sendMessage('newer'); await a.flushSessions(); const files = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => { if (url.endsWith('/' + other) && (init.method ?? 'GET') === 'GET') { await new Promise(r => { free = r; }); if (how.startsWith('cannot')) throw new TypeError('fetch failed'); } return files(url, init); }; });
  const { w, id, sent } = x; assert.ok(w.chat(other).summary); w.parkMessage(id, 'mine', x.requestId); w.selectSession(other); assert.equal(w.getState().openingChat, other); x.end([RELEASE]); await x.run; await w.flushSessions(); on.at(-1)(); await wait(50); assert.deepEqual([sent, texts(w, id)], [['go'], ['mine', ...BOTH]]);
  await until(() => { free?.(); return !w.getState().openingChat; }, 'opened, or not'); if (how.startsWith('is')) { await wait(50); assert.deepEqual([w.getState().activeSession, sent], [other, ['go']]); w.selectSession(id); }
  await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', ...BOTH], ['mine']]);
});

for (const front of [true, false]) test(`the window that asked shows another chat at the end of the goal, a second window shows this one: it sends the words, once, ${front ? 'at once' : 'when the person comes to it'}`, async t => {
  const on = [], { hasFocus } = document, before = globalThis.addEventListener; t.after(() => { document.hasFocus = hasFocus; globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); };
  const x = await goalEnds(t), { w, id, sent } = x, v = await x.open(); await w.flushSessions(); await v.bootstrap(); v.selectSession(id); await until(() => v.getState().activeSession === id, 'shown'); w.newSession(); document.hasFocus = () => front; x.end([RELEASE]); await x.run; await w.flushSessions();
  if (!front) { await until(() => texts(v, id).length === 2, 'the second window has them'); await wait(50); assert.deepEqual(sent, ['go'], 'two windows may show it, and the person is in none'); document.hasFocus = () => true; on.at(-1)(); }
  await until(() => sent.length === 3 && !v.liveChatIds().length, 'both, not only ' + sent); await v.flushSessions(); await wait(50); assert.deepEqual([sent, texts(v, id), texts(w, id), v.getState().sessionSave, w.getState().sessionSave], [['go', ...BOTH], [], [], null, null]);
});

test('a second window looks on while the next goal works: when the person comes to it the words behind the first one wait, and it sends them at the end', async t => {
  const on = [], { hasFocus } = document, before = globalThis.addEventListener; t.after(() => { document.hasFocus = hasFocus; globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); };
  const x = await goalEnds(t), { w, id, sent } = x, v = await x.open(); await w.flushSessions(); await v.bootstrap(); v.selectSession(id); await until(() => v.getState().activeSession === id, 'shown'); w.newSession(); document.hasFocus = () => false; x.end([RELEASE]); await x.run; await w.flushSessions(); await until(() => texts(v, id).length === 2, 'the second window has them');
  x.hold = true; x.next = w.sendMessage('goal 2', { target: id }); await until(() => x.frees.length, 'goal 2 works'); x.turns = [{ chatId: id, requestId: w.chat(id).messages.at(-1).requestId, attached: true }]; await w.flushSessions(); await until(() => v.liveChatIds().includes(id), 'it looks on'); document.hasFocus = () => true; on.at(-1)(); await wait(50); assert.deepEqual([sent, texts(v, id)], [['go', 'goal 2'], BOTH]);
  x.hold = false; x.turns = []; x.frees[0](); await x.next; await until(() => sent.length === 4 && !v.liveChatIds().length, 'both, not only ' + sent); await v.flushSessions(); await wait(50); assert.deepEqual([sent, texts(v, id), texts(w, id), v.getState().sessionSave, w.getState().sessionSave], [['go', 'goal 2', ...BOTH], [], [], null, null]);
});

for (const how of ['takes over', 'cannot take over']) test(`the chat is opened in the moment in which the next goal begins in the host, and the page ${how} its reply: the words go out behind it`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x, takes = how === 'takes over'; w.newSession(); x.end([RELEASE]); await x.run; await w.flushSessions(); await wait(20); x.hold = true; x.turns = [{ chatId: id, ...(takes && { requestId: 'r2', wake: true }) }]; x.asked = 0; w.selectSession(id);
  if (takes) await until(() => x.frees.length, 'the page follows goal 2'); await wait(100); assert.deepEqual([sent, texts(w, id), w.said()], [['go'], BOTH, []]); assert.ok(x.asked < 5, 'it does not ask again and again: ' + x.asked);
  x.hold = false; x.turns = []; if (takes) x.frees[0](); else { w.newSession(); w.selectSession(id); } await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', ...BOTH], []]);
});

test('held words and new ones behind the same goal: when it ends the new ones are sent, the held ones keep their one row', async t => {
  const x = await goalEnds(t), { w, id, sent } = x, old = { id: 'q0', text: 'old', deliverAt: 'end', held: true }, neu = { id: 'q1', text: 'new', deliverAt: 'end' }, screen = mount(w.ChatScreen); t.after(() => screen.close());
  const rows = () => ['queued', 'parked__item'].map(name => screen.find('div').filter(n => n.props.className === name).length); x.queue = [old, neu]; for (const [m, queue] of [[old, [old]], [neu, x.queue]]) x.say({ type: 'queued-message', state: 'queued', message: m, queue });
  await until(() => rows()[0] === 2, 'two rows of the host'); assert.deepEqual(rows(), [2, 0]); x.queue = [old]; x.end([{ type: 'queued-release', messages: [neu], queue: [old] }]); await x.run; await until(() => sent.length === 2 && !w.liveChatIds().length, 'the new words');
  assert.deepEqual([sent, w.queueOf(id).map(m => [m.text, m.held]), rows()], [['go', 'new'], [['old', true]], [1, 0]], 'no "Restore draft" for words that the host still has');
});

test('a goal that is not reached stands on the board and in the number of the sidebar at once, and is gone at once when it is removed', async t => {
  const on = {}, before = [globalThis.addEventListener, globalThis.dispatchEvent]; t.after(() => { [globalThis.addEventListener, globalThis.dispatchEvent] = before; }); globalThis.addEventListener = (n, f) => { on[n] = f; }; let words = 0; globalThis.dispatchEvent = e => { if (e.type === 'strata:goals') words++; void on[e.type]?.(e); return true; };
  const x = await goalEnds(t), { w, id } = x; let seen; const probe = mount(() => { const { board } = w.useBoard(); seen = [w.useBoardNeed(), board.columns.attention.map(c => c.reason.kind), board.columns.done.map(c => c.chip.text)]; return null; }), look = () => { probe.settle(); return seen; }; t.after(() => probe.close());
  const tell = async (goal, goals) => { x.goals = goals; x.host.event({ event: 'goal', data: { chatId: id, goal } }); await wait(100); }, goal = (word, phase) => ({ id: 'r.1.1', objective: 'x', phase, word, can: {}, round: 0, maxRounds: 40 }); await tell(goal('works', 'active'), []); assert.equal(words, 1); await tell({ ...goal('works', 'active'), round: 1 }, []); assert.equal(words, 1, 'a further step is no new word: the board is not asked'); w.newSession(); x.end([]); await x.run; await w.flushSessions();
  assert.deepEqual(look(), [0, [], ['Finished']]); await tell(goal('not reached', 'blocked'), [{ chatId: id, at: Date.now(), said: [] }]); assert.deepEqual(look(), [1, ['goal-missed'], []]); await tell(null, []); assert.deepEqual(look()[1], []); assert.equal(look()[0], 0);
});

test('a chat is named after the words of the person, not after the text of a file; its export keeps the letters of the name', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(), file = 'File: Zahlen März.csv\nAlpha,Beta\n1,2\n\n';
  await w.sendMessage(file + 'Zähle die Zeilen', { attachments: [{ id: 'f1', name: 'Zahlen März.csv', size: 1, kind: 'text' }], promptOffset: file.length });
  assert.equal(w.chat(id).title, 'Zähle die Zeilen');
  const { createElement } = document, names = []; t.after(() => { document.createElement = createElement; });
  document.createElement = tag => Object.assign(createElement(tag), { click() { names.push(this.download); } });
  for (const title of ['家計簿を作る', 'Übersicht für Bücher', 'a/b: "c"?', '???']) { w.renameSession(id, title); w.exportConversation(); }
  assert.deepEqual(names, ['家計簿を作る.md', 'Übersicht-für-Bücher.md', 'a-b-c.md', 'chat.md']);
});

test('in German: the age of a chat in the list and in the search, and the steps of an answer right after a change of the language', async t => {
  location.hash = ''; const on = {}, before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (name, f) => { on[name] = f; };
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); for (const n of [1, 2, 3]) frame({ type: 'agent-tool', tool: { id: 'c' + n, name: 'write', args: {}, state: 'done', verb: 'Wrote a file', target: n + '.txt' } }); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('go');
  const screen = mount(w.ChatScreen), nav = mount(w.Sidebar, { containerRef: {} }); t.after(() => { screen.close(); nav.close(); });
  const step = () => screen.find('StageChecklist')[0].props.summary.items[0].title; assert.equal(step(), 'Wrote a file · 1.txt');
  w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words'); assert.notEqual(w.tr('Wrote a file'), 'Wrote a file');
  assert.equal(step(), w.tr('Wrote a file') + ' · 1.txt');
  on['strata:chat-history']({ detail: { query: '', filter: 'All', workspace: '' } }); w.renameSession(id, 'Plan');
  assert.deepEqual(nav.find('span').filter(n => n.props.className === 'navsession__time').map(n => say(n.props.children)), ['jetzt']);
  assert.match(nav.find('span').filter(n => n.props.className === 'history-location').map(n => say(n.props.children)).join(), /gerade eben$/);
});

test('a chat that another window moved to Trash says so and offers to restore it', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const a = await open(); await a.bootstrap(); const { id } = a.newSession(); await a.sendMessage('go'); await a.flushSessions();
  const b = await open(); await b.bootstrap(); assert.equal(await b.changeTrash(id), true); await a.applyChatChange(id, null, false); assert.ok(a.chat(id).trashedAt);
  location.hash = '#/chat/' + id; const screen = mount(a.ChatScreen); t.after(() => { screen.close(); location.hash = ''; });
  const page = screen.find('section').find(n => n.props.className === 'chat-unavailable'); assert.match(say(page.props.children), /Trash/); assert.doesNotMatch(say(page.props.children), /out of date|Retry/);
  screen.find('Btn').find(n => n.props.children === 'Restore').props.onClick(); await until(() => !a.chat(id).trashedAt, 'the chat is back');
  assert.equal(screen.find('Composer').length, 1);
});

for (const whileBusy of ['wait', 'interject']) test(`"/goal pause" and the like go to the running goal at once (${whileBusy}); without a goal the choice counts`, async t => {
  location.hash = ''; let goal = true, finish, ApiError; const sent = [], host = { get: path => path === '/api/model-providers' ? { catalog: [], connections: [{ id: 'c1', name: 'S', baseUrl: 'http://127.0.0.1:9', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } : null,
    post: async (path, body) => { if (!/chat\/(queue|steer)/.test(path)) return {}; sent.push(`${path.split('/').at(-1)} ${body.message}`); if (!goal) throw new ApiError('Nothing runs.', 409);
      return body.message === '/goal' ? { queue: [], command: 'status', text: 'Working on the goal "x".', said: [{ text: 'Working on the goal "x".', key: 'Working on the goal "{0}".', values: ['x'] }] } : { command: 'pause' }; },
    stream: async (_, body, frame, E) => { ApiError = E; frame(start); frame({ type: 'delta', text: 'one' }); await new Promise(r => { finish = r; }); frame(done); } };
  const w = await (await profile(t, host)).open(); await w.refreshModelProviders(); const { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); w.setWhileBusy(whileBusy); w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words');
  const run = w.sendMessage('/goal x'); await until(() => w.rows(id).at(-1) === 'one', 'it runs'); w.addQuote(id, 'one', w.chat(id).messages.at(-1).id, 'assistant'); assert.equal(w.getState().quotes[id].length, 1, 'words are chosen, they do not go in front of a command');
  const screen = mount(w.ChatScreen); t.after(() => screen.close()); await until(() => screen.find('Composer')[0], 'the box: ' + problems.join(' | '));
  const { composerRef, onSubmit } = screen.find('Composer')[0].props, box = composerRef.current;
  const type = async text => { box.setDraft(text); onSubmit(text, box); for (let i = 0; i < 40 && box.getDraft(); i++) await wait(10); return box.getDraft(); };
  for (const text of ['/goal pause', '/goal stop', '/goal clear', '/goal complete', '/goal']) assert.equal(await type(text), '', text);
  assert.deepEqual(sent, ['/goal pause', '/goal stop', '/goal clear', '/goal complete', '/goal'].map(x => 'queue ' + x));
  const said = w.tr('Working on the goal "{0}".', ['x']); assert.notEqual(said, 'Working on the goal "x".'); assert.ok(w.chat(id).messages.some(m => m.content.includes(said)), 'the state is said in the chat, in the language of the page');
  assert.equal(w.chat(id).waitingInputs?.length ?? 0, 0, 'a command that was carried out does not wait');
  await w.addDraftFiles(id, [new File(['1. Adam'], 'names.txt', { type: 'text/plain' }), new File(['%PDF'], 'plan.pdf', { type: 'application/pdf' })], { ok: false }); assert.equal(w.draftFiles(id).files.length, 2);
  sent.length = 0; box.setDraft('/goal pause'); screen.find('textarea').find(n => n.props['aria-label'] === w.tr('Message Strata')).props.onKeyDown({ key: 'Enter', metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, timeStamp: 1e6, nativeEvent: {}, preventDefault() {}, stopPropagation() {} });
  for (let i = 0; i < 40 && box.getDraft(); i++) await wait(10);
  assert.deepEqual([sent, box.getDraft(), w.draftFiles(id).files.map(f => f.name)], [['queue /goal pause'], '', ['names.txt', 'plan.pdf']], 'files in the box and the answer to "/goal" do not hold the command; the files stay there for the next message');
  goal = false; assert.equal(await type('/goal pause'), whileBusy === 'wait' ? '/goal pause' : ''); assert.equal(w.getState().parked[id]?.length ?? 0, whileBusy === 'wait' ? 0 : 1);
  sent.length = 0; await type('/goal pause the old server first'); assert.deepEqual(sent, whileBusy === 'wait' ? [] : ['steer /goal pause the old server first'], 'other words are a message');
  w.getState().parked[id]?.splice(0); finish(); await run;
});
