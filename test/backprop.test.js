import test from 'node:test';
import assert from 'node:assert/strict';
import { gradientSizes, ledger, lossAt, run } from '../src/labs/backprop.js';

const start = { x: 1.5, w: 0.8, b: -0.3, y: -0.5 }, near = (a, b, t = 1e-3) => assert.ok(Math.abs(a - b) < t, `${a} vs ${b}`);
test('gradients match the formula and a tiny nudge', () => {
  const { v, g } = run(start); near(g.w, 2 * (v.a - start.y) * (1 - v.a ** 2) * start.x); near(v.L, lossAt(start));
  for (const k of 'xwby') { const e = 1e-4; near(g[k], (lossAt({ ...start, [k]: start[k] + e }) - lossAt({ ...start, [k]: start[k] - e })) / (2 * e)); }
});
test('the ledger covers five steps each way', () => assert.equal(ledger(run(start)).length, 10));
test('zero and stuck experiments are achievable', () => {
  const o = { ...start, w: 0, b: Math.round(Math.atanh(-0.5) * 100) / 100 }; assert.ok(run(o).v.L < 1e-3);
  const { v, g } = run({ x: 1.5, w: 3, b: 1, y: -0.5 }); assert.ok(v.L > 1 && Math.abs(g.w) < 0.01);
});
test('a large nudge can fool the slope', () => { const s = { x: 3, w: 0, b: -0.4, y: -0.5 }, d = -2; assert.ok(run(s).g.w * d < -0.01); assert.ok(lossAt({ ...s, w: d }) - lossAt(s) > 0.01); });
test('sigmoid stacks vanish, big linear stacks explode', () => { assert.ok(gradientSizes(30, 'sigmoid', 1)[0] < 1e-6); assert.ok(gradientSizes(30, 'none', 2)[0] > 1e3); });
test('a 40-layer stack can stay healthy', () => { const ok = [['tanh', 1, true], ['tanh', 1.2, false], ['none', 1, false], ['relu', 1.4, false], ['tanh', 0.2, true], ['sigmoid', 0.2, true]].filter(([a, s, k]) => { const q = gradientSizes(40, a, s, k)[0]; return q >= 0.1 && q <= 10; }); assert.ok(ok.length >= 2, JSON.stringify(ok)); });
