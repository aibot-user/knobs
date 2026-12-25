import test from 'node:test';
import assert from 'node:assert/strict';
import { CLASSES, Diffusion, SCHEDULES, SHAPES, cloud, denoise, gap, sample } from '../src/labs/diffusion.js';
import { rng } from '../src/core/engine.js';

test('schedules rise from clean to noise', () => {
  for (const [name, f] of Object.entries(SCHEDULES)) for (let i = 1; i <= 50; i++) assert.ok(f(i / 50) >= f((i - 1) / 50) && f(0) < 0.05 && f(1) > 1.5, name);
});
test('shapes stay within the clamp', () => {
  const r = rng(2); for (const f of Object.values(SHAPES)) for (let i = 0; i < 500; i++) assert.ok(f(r).every((v) => Math.abs(v) <= 2));
});
test('with a perfect noise estimate both samplers return the original picture', () => {
  const x0 = cloud('heart', 50); // an oracle that knows the picture: noise = (x − cos θ · x0) / sin θ
  const oracle = { noise: (x, a) => x.map((v, i) => (v - Math.cos(a) * x0[i]) / Math.sin(a)) };
  for (const random of [false, true]) {
    const r = rng(1); let x = Float32Array.from({ length: 100 }, () => r.normal());
    for (let k = 20; k > 0; k--) x = denoise(oracle, x, SCHEDULES.cosine(k / 20), SCHEDULES.cosine((k - 1) / 20), { random, r }).x;
    assert.ok(x.every((v, i) => Math.abs(v - x0[i]) < 0.05));
  }
});
test('it learns every shape, and labels, steps and guidance matter', { timeout: 60000 }, () => {
  const m = new Diffusion({ seed: 1 }); for (let i = 0; i < 1100; i++) m.step();
  const ref = CLASSES.map((c) => cloud(c, 300)), miss = (o) => CLASSES.map((_, k) => gap(sample(m, { cls: k, n: 200, ...o }), ref[k]));
  const avg = (v) => v.reduce((a, b) => a + b) / v.length, good = miss({}), heart = CLASSES.indexOf('heart');
  assert.ok(good.every((v) => v < 0.15), `miss ${good}`); assert.ok(good[heart] <= 0.1, `heart ${good[heart]}`);
  assert.ok(avg(miss({ steps: 8 })) <= 0.15); assert.ok(avg(miss({ random: true })) < 0.15);
  assert.ok(avg(miss({ guide: 0 })) > avg(good) * 1.4, 'without the label shapes mix'); assert.ok(avg(miss({ steps: 1 })) > 0.4, 'one step fails');
});
