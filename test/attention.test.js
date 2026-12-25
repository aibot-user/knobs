import test from 'node:test';
import assert from 'node:assert/strict';
import { Recall, WORDS, attend, handSet } from '../src/labs/attention.js';

const top = (r) => r.indexOf(Math.max(...r)), h = handSet(), it7 = WORDS.indexOf('it');
test('matches a hand-worked example', () => {
  const o = attend([[1, 0, 0, 0]], [[2, 0, 0, 0], [0, 0, 0, 0]], [[1], [0]]);
  assert.equal(o.scores[0][0], 2); assert.equal(o.scaled[0][0], 1);
  assert.ok(Math.abs(o.weights[0][0] - Math.E / (Math.E + 1)) < 1e-9); assert.ok(Math.abs(o.output[0][0] - o.weights[0][0]) < 1e-9);
});
test('rows add up to one, and the causal mask hides later words', () => {
  const o = attend(h.Q.noun, h.K, h.V, { causal: true });
  o.weights.forEach((r, i) => { assert.ok(Math.abs(r.reduce((a, b) => a + b) - 1) < 1e-9); r.forEach((x, j) => j > i && assert.equal(x, 0)); });
});
test('head 1 resolves "it" to "cat"; head 2 links the cat to the chase', () => {
  assert.equal(WORDS[top(attend(h.Q.noun, h.K, h.V).weights[it7])], 'cat');
  assert.equal(WORDS[top(attend(h.Q.action, h.K, h.V).weights[1])], 'chased');
});
test('experiments by hand are achievable', () => {
  const e = handSet(); e.Q.noun[it7][0] = 3; e.Q.noun[it7][1] = -3; const w = attend(e.Q.noun, e.K, e.V).weights[it7]; assert.equal(WORDS[top(w)], 'mouse'); assert.ok(w[4] > 0.5, `mouse ${w[4]}`);
  assert.ok(Math.max(...attend(h.Q.noun, h.K, h.V, { temperature: 0.2 }).weights[it7]) > 0.95);
});
const train = (o, steps) => { const m = new Recall({ lr: 0.002, ...o }); let a = 0; for (let i = 0; i < steps; i++) a += 0.05 * (m.step().accuracy - a); return [m, a]; };
test('the trained layer learns, and its match picture becomes a diagonal', () => {
  const [m, a] = train({}, 500); assert.ok(a > 0.95, `accuracy ${a}`);
  const s = m.match(0); for (let r = 0; r < 8; r++) assert.equal(top(s.slice(r * 8, r * 8 + 8)), r);
});
test('key size 3 is enough', () => assert.ok(train({ dk: 3 }, 1200)[1] > 0.95));
test('key size 1 is not', () => { for (const seed of [1, 2]) { const a = train({ dk: 1, seed }, 700)[1]; assert.ok(a < 0.5, `accuracy ${a}`); } });
for (const heads of [2, 4]) test(`${heads} heads learn`, () => assert.ok(train({ heads }, 500)[1] > 0.95));
