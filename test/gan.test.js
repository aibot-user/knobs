import test from 'node:test';
import assert from 'node:assert/strict';
import { GAN, coverage, realBatch, PATTERNS } from '../src/labs/gan.js';
import { noGrad, rng } from '../src/core/engine.js';

const look = (m) => coverage(noGrad(() => m.g.f(m.z(240))).data, m.kind);
function play(m, rounds, d = 1, g = 1, lr = 0.003) { m.gOpt.lr = m.dOpt.lr = lr; for (let i = 0; i < rounds; i++) { for (let k = 0; k < d; k++) m.stepD(); for (let k = 0; k < g; k++) m.stepG(); } return look(m); }

test('coverage counts real data as complete and a single clump as collapse', () => {
  for (const k in PATTERNS) { const c = coverage(realBatch(k, 400, rng(1)).data, k); assert.equal(c.covered, c.total); assert.ok(c.quality > 0.98); }
  assert.equal(coverage(new Float32Array(200).map((_, i) => PATTERNS.ring[0][i % 2]), 'ring').covered, 1);
});
test('the default game reaches all 8 clumps, 70% on target', () => {
  const m = new GAN({ lr: 0.003 }); m.blur = 0.05; let ok = false;
  for (let i = 0; i < 12 && !ok; i++) { const c = play(m, 150); ok = c.covered === 8 && c.quality >= 0.7; }
  assert.ok(ok);
});
test('overtraining the generator collapses it, and balance rescues it', () => {
  const m = new GAN({ lr: 0.003, seed: 1 }); m.blur = 0.05; let low = 9, best = 0;
  for (let i = 0; i < 4; i++) low = Math.min(low, play(m, 100, 1, 15).covered); assert.ok(low <= 4, `lowest ${low}`);
  for (let i = 0; i < 25 && best < 8; i++) best = Math.max(best, play(m, 200).covered); assert.equal(best, 8);
});
test('the grid can be covered', () => {
  const m = new GAN({ kind: 'grid', lr: 0.003, seed: 1 }); let best = 0;
  for (let i = 0; i < 20 && best < 9; i++) best = Math.max(best, play(m, 150).covered); assert.equal(best, 9);
});
