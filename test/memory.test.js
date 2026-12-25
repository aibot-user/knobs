import test from 'node:test';
import assert from 'node:assert/strict';
import lab, { BM25, IDS, accuracy, judge, makeWorld, retrieve, runPolicy } from '../src/labs/memory.js';

const base = { distractors: 0.5, updates: 0.75, window: 80, k: 4, recency: 0.1, loss: 0.05 };
/** Averages over the same 8 worlds the page uses. */
function average(over) {
  const out = {};
  for (const id of IDS) { let a = 0, stale = 0; for (let i = 0; i < 8; i++) { const c = { ...base, ...over, seed: 100 + i }, rows = runPolicy(id, makeWorld(c), c); a += accuracy(rows) / 8; stale += rows.filter((x) => x.outcome === 'stale').length / rows.length / 8; } out[id] = { a, stale }; }
  return out;
}
test('BM25 matches a hand calculation', () => {
  const ix = new BM25(); ix.add({ id: 0, text: 'red cat' }); ix.add({ id: 1, text: 'blue dog' });
  const s = ix.scores('cat'); // idf = ln(1 + 1.5/1.5), tf part = 2.2/2.2
  assert.ok(Math.abs(s[0] - Math.log(2)) < 1e-9); assert.equal(s[1], 0);
});
test('recency weight 1 returns the newest messages', () => {
  const ix = new BM25(); for (let i = 0; i < 9; i++) ix.add({ id: i, text: `item ${i}` });
  assert.deepEqual(retrieve(ix, 'item 0', 3, 1).map((x) => x.m.id), [8, 7, 6]);
  assert.equal(retrieve(ix, 'item 0', 1, 0)[0].m.id, 0);
});
test('truth is always the latest value told', () => {
  const seen = new Map(); for (const { messages, q } of makeWorld({ seed: 3, updates: 0.8 })) { messages.forEach((m) => m.key && seen.set(m.key, m.value)); assert.equal(q.truth, seen.get(q.key)); }
});
test('judge separates right, stale and missing', () => {
  const it = (id, value) => ({ m: { id, key: 'a', value } }), q = { key: 'a', truth: 'new' };
  assert.equal(judge([it(1, 'old'), it(2, 'new')], q), 'present'); assert.equal(judge([it(1, 'old')], q), 'stale'); assert.equal(judge([], q), 'missing');
});
test('no policy exceeds its window', () => {
  for (const window of [20, 80, 300]) for (const id of IDS) { const c = { ...base, seed: 2, window, k: 20 }; for (const r of runPolicy(id, makeWorld(c), c)) assert.ok(r.items.reduce((n, x) => n + x.n, 0) <= window, id); }
});
test('without updates nothing is ever stale', () => { for (const v of Object.values(average({ updates: 0 }))) assert.equal(v.stale, 0); });
test('experiments are achievable', () => {
  assert.ok(average({ recency: 0 }).retrieval.stale > 0.5);
  assert.ok(average({ window: 100 }).notes.a >= 0.85);
  const b = average({ distractors: 0.5, updates: 0.2, window: 60 }); assert.ok(b.retrieval.a >= b.notes.a + 0.1);
  assert.ok(Object.values(average({ window: 20, k: 1, recency: 0 })).every((x) => x.a < 0.5));
  assert.equal(lab.experiments.length, 4);
});
