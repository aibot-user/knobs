import test from 'node:test';
import assert from 'node:assert/strict';
import { Curve, sample, trainStep } from '../src/labs/overfit.js';
import { Optimizer } from '../src/core/engine.js';

/** The lab's own setup. */
function run({ n = 20, width = 40, decay = 0, drop = 0, steps = 500, noise = 0.25, seed = 3, data = 4 } = {}) {
  const a = sample(n, noise, data), b = sample(60, noise, data + 1000), net = new Curve(width, seed); net.p = drop;
  const opt = new Optimizer(net.params, { lr: 0.003, decay }); let best = Infinity, last, tame = 0, longest = 0;
  for (let i = 0; i < steps; i++) { last = trainStep(net, opt, a, b); best = Math.min(best, last.held); tame = last.held < best * 1.3 ? tame + 1 : 0; longest = Math.max(longest, tame); }
  const r = { ...last, ratio: last.held / best, longest }; if (process.env.SHOW) console.log(JSON.stringify({ n, width, decay, drop, seed, ...r })); return r;
}
const plain = run();
test('the default overfits: training loss vanishes, held-out loss climbs', () => { assert.ok(plain.train < 0.005); assert.ok(plain.ratio > 1.5); });
test('overfitting is not one lucky seed', () => { const m = [2, 3].map((d) => run({ data: 4 + d, seed: 3 + d }).ratio); assert.ok(m.every((v) => v > 1.25), `ratios ${m}`); });
test('weight decay tames it', () => { const r = run({ decay: 2, steps: 900 }); assert.ok(r.longest > 750 && r.held < plain.held); });
test('dropout helps', () => assert.ok(run({ drop: 0.5 }).held < plain.held));
test('more data closes the gap', () => { const r = run({ n: 100, steps: 300 }); assert.ok(r.train > 0.02 && r.held < plain.held); });
test('one neuron with heavy decay underfits', () => assert.ok(run({ width: 1, decay: 4, steps: 520 }).train > 0.15));
test('60 points can still be overfitted to twice the best loss', () => { const r = run({ n: 60, steps: 1500 }); assert.ok(r.ratio > 2); });
