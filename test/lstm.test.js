import test from 'node:test';
import assert from 'node:assert/strict';
import { Cell, handCell, makeBatch, trainStep } from '../src/labs/lstm.js';
import { Optimizer, noGrad, rng, tensor } from '../src/core/engine.js';

/** Smoothed accuracy after training on the same data the lab uses. */
function train(kind, gap, steps, bias = 4, hidden = 12, seed = 2) {
  const cell = new Cell(kind, hidden, seed, bias), opt = new Optimizer(cell.params, { lr: 0.01, clip: 1 }), r = rng(seed * 9); let a = 0.25;
  for (let i = 0; i < steps; i++) a = 0.95 * a + 0.05 * trainStep(cell, opt, makeBatch(gap, 16, r)).acc;
  return a;
}
for (const k of ['rnn', 'gru', 'lstm']) test(`${k} masters a gap of 3`, () => { const a = train(k, 3, 300); assert.ok(a >= 0.95, `accuracy ${a}`); });
for (const k of ['gru', 'lstm']) test(`${k} masters the default gap of 30 from the lab's first seed`, () => { const a = train(k, 30, 160); assert.ok(a >= 0.95, `accuracy ${a}`); });
test('the RNN is still stuck there', () => { const a = train('rnn', 30, 160); assert.ok(a < 0.6, `accuracy ${a}`); });
test('keep gates that start closed stop the LSTM learning', () => { const a = train('lstm', 10, 320, -4); assert.ok(a < 0.45, `accuracy ${a}`); });
test('a hand-set cell can hold its memory, and leaks when the forget gate is low', () => {
  const held = handCell({ forget: 1, first: 1, later: 0, output: 1 }).at(-1); assert.equal(held.c, 1); assert.ok(held.h >= 0.7);
  assert.ok(Math.abs(handCell({ forget: 0.7, first: 1, later: 0, output: 1 }).at(-1).c) < 1e-4);
});
test('LSTM matches its equations on one unit', () => {
  const m = new Cell('lstm', 1, 1); m.x.w.data.fill(0); m.h.w.data.fill(0); m.x.b.data.set([2, 1, -1, 0.5]); const tr = [], x = tensor(new Float32Array(8), [1, 8]);
  noGrad(() => m.f([x, x], tr)); const s = (v) => 1 / (1 + Math.exp(-v)), c1 = s(1) * Math.tanh(0.5), c2 = s(2) * c1 + c1;
  assert.ok(Math.abs(tr[1].state[0] - c2) < 1e-6);
});
