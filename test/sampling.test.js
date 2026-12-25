import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../src/core/engine.js';
import { NGram, TEXT, draw, entropy, repeats, shape, words } from '../src/labs/sampling.js';

const L = [0.5, 0.3, 0.15, 0.05].map(Math.log), near = (a, b) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9, `${a} vs ${b}`));
test('no filters leaves the distribution alone', () => near(shape(L).q, [0.5, 0.3, 0.15, 0.05]));
test('temperature raises odds to 1/T', () => { const { q } = shape(L, { temperature: 0.5 }); assert.ok(Math.abs(q[0] / q[1] - (5 / 3) ** 2) < 1e-9); });
test('temperature 0 is greedy', () => near(shape(L, { temperature: 0 }).q, [1, 0, 0, 0]));
test('top-k', () => near(shape(L, { topK: 2 }).q, [0.625, 0.375, 0, 0]));
test('top-p keeps the smallest set reaching p', () => { assert.deepEqual(shape(L, { topP: 0.8 }).cut, [null, null, 'top-p', 'top-p']); assert.deepEqual(shape(L, { topP: 0.81 }).cut, [null, null, null, 'top-p']); assert.equal(shape(L, { topP: 0.01 }).q[0], 1); });
test('min-p is relative to the favourite', () => assert.deepEqual(shape(L, { minP: 0.2 }).cut, [null, null, null, 'min-p']));
test('filters apply in order, each on what is left', () => assert.deepEqual(shape(L, { topK: 3, topP: 0.8, minP: 0.7 }).cut, [null, 'min-p', 'top-p', 'top-k']));
test('entropy of a fair choice of 8 is 3 bits', () => assert.equal(entropy(new Array(8).fill(1 / 8)), 3));
test('1,000 draws match within 3 points nearly always', () => {
  const r = rng(1), { q } = shape(L); let ok = 0;
  for (let t = 0; t < 50; t++) { const h = [0, 0, 0, 0]; for (let i = 0; i < 1000; i++) h[draw(q, r)]++; if (h.every((c, i) => Math.abs(c / 1000 - q[i]) < 0.03)) ok++; }
  assert.ok(ok >= 35, `${ok} of 50`);
});
const lm = new NGram(TEXT), ctx = (s) => words(s).map((w) => lm.id.get(w));
test('the n-gram model gives proper probabilities and learned the text', () => {
  for (const s of ['', 'the', 'under the', 'smiles hills']) { const p = lm.probs(ctx(s)); assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-9 && p.every((v) => v > 0)); }
  const p = lm.probs(ctx('the old')); assert.equal(lm.vocab[p.indexOf(Math.max(...p))], 'man');
});
test('experiments are achievable', () => {
  let out = ctx('In the'); for (let i = 0; i < 88; i++) out.push(draw(shape(lm.logits(out), { temperature: 0 }).q, rng(1)));
  assert.ok(repeats(out) && !repeats(out.slice(0, 12)), 'greedy loops');
  const kept = lm.ids.map((_, i) => shape(lm.logits(lm.ids.slice(0, i)), { topP: 0.7 }).cut.filter((c) => !c).length); assert.ok(kept.includes(1) && kept.some((k) => k >= 6), `${Math.min(...kept)}..${Math.max(...kept)}`);
  assert.ok(2 ** entropy(shape(lm.logits(ctx('In the')), { temperature: 3 }).q) > 30);
  if (process.env.SHOW) console.log(lm.ids.length, 'words', lm.vocab.length, 'vocab;', out.map((i) => lm.vocab[i]).join(' '));
});
