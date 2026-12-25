import test from 'node:test';
import assert from 'node:assert/strict';
import { START, Search, innerRun, mutate } from '../src/labs/rsi.js';
import { rng } from '../src/core/engine.js';

const finish = (it) => { for (;;) { const x = it.next(); if (x.done) return x.value; } };
const cache = {};
function run(cfg, seed, gens = 12) {
  const key = JSON.stringify([cfg, seed, gens]); if (cache[key]) return cache[key];
  const s = new Search({ children: 4, adapt: true, recheck: false, ...cfg }, seed); while (s.history.length <= gens) s.step(); return (cache[key] = s);
}
const avg = (runs, f) => runs.reduce((a, s) => a + f(s.history.at(-1)), 0) / runs.length;
const noisy = { tasks: 1, points: 10 }, careful = { tasks: 8, points: 200 };

test('a good recipe beats the starting recipe on real training runs', () => {
  const score = (g) => { let s = 0; for (let t = 0; t < 12; t++) s += finish(innerRun(g, t, t, 200)); return s / 12; };
  assert.ok(score({ lr: 0.05, opt: 'adam', width: 16, act: 'tanh' }) > score(START) + 0.25);
});
test('mutation respects bounds, and sigma stays fixed when asked', () => {
  const r = rng(1); let g = START; for (let i = 0; i < 500; i++) { g = mutate(g, r); assert.ok(g.lr >= 1e-4 && g.lr <= 3 && g.width >= 2 && g.width <= 24 && g.sigma >= 0.05 && g.sigma <= 2.5); }
  assert.equal(mutate(START, r, false).sigma, START.sigma);
});
test('both searches get the same number of training runs', () => { const s = run({ tasks: 2, points: 20 }, 1, 3); assert.equal(s.history.at(-1).runs, 2 * (1 + 3 * 4)); });
test('a noisy benchmark inflates claims far more than a careful one', () => {
  const gap = (h) => h.claim - h.held, a = avg([1, 2, 3, 4].map((s) => run(noisy, s)), gap), b = avg([1].map((s) => run(careful, s)), gap);
  assert.ok(a > 0.2 && a > b + 0.15, `noisy ${a}, careful ${b}`);
});
test('re-testing the champion shrinks the inflation', () => {
  const gap = (h) => h.claim - h.held, seeds = [1, 2, 3, 4];
  assert.ok(avg(seeds.map((s) => run({ ...noisy, recheck: true }, s)), gap) < avg(seeds.map((s) => run(noisy, s)), gap) - 0.05);
});
test('experiments are achievable', () => {
  assert.ok([1, 2, 3, 4].some((s) => run(noisy, s).history.some((h) => h.claim - h.held >= 0.3)), 'goodhart');
  assert.ok([1].some((s) => run(careful, s).history.some((h) => h.held - run(careful, s).history[0].held >= 0.3)), 'gain');
  assert.ok([1].some((s) => run(careful, s).history.some((h) => h.gen >= 10 && h.held >= 0.8 && Math.abs(h.claim - h.held) <= 0.05)), 'honest');
  assert.ok([1, 2, 3, 4].some((s) => { const h = run(noisy, s).history; return h.some((_, i) => i >= 8 && h.slice(i - 7, i + 1).every((x) => !x.kept)); }), 'plateau');
});
