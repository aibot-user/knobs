import test from 'node:test';
import assert from 'node:assert/strict';
import { Autoencoder, N, addNoise, spread } from '../src/labs/autoencoder.js';
import { Optimizer, noGrad, rng, tensor } from '../src/core/engine.js';
import { digitBatch } from '../src/core/glyphs.js';

const D = N * N, only = [0, 1, 4, 7], data = digitBatch(1200, rng(21), N, { wild: .6, only }), held = digitBatch(200, rng(22), N, { wild: .6, only });
function train({ k = 2, tidy = 0, noise = 0, steps = 600 }) {
  const net = new Autoencoder(k, 1), o = new Optimizer(net.params, { lr: .003 }), r = rng(3); let avg = 1;
  for (let s = 0; s < steps; s++) {
    const x = new Float32Array(32 * D); for (let i = 0; i < 32; i++) { const j = r.int(1200); x.set(data.x.subarray(j * D, (j + 1) * D), i * D); }
    const l = net.loss(tensor(addNoise(x, noise, r), [32, D]), x, tidy); l.loss.backward(); o.step(); avg = avg * .95 + l.error * .05;
  }
  const z = noGrad(() => net.encode(tensor(held.x, [200, D]))).data;
  let same = 0; // does the nearest neighbour on the map show the same digit?
  for (let i = 0; i < 200; i++) { let b = -1, bd = 1e9; for (let j = 0; j < 200; j++) if (j !== i) { let d = 0; for (let q = 0; q < k; q++) d += (z[i * k + q] - z[j * k + q]) ** 2; if (d < bd) { bd = d; b = j; } } same += held.y[b] === held.y[i]; }
  return { avg, spread: spread(z, k), same: same / 200 };
}
const show = (o) => JSON.stringify(o);
test('two numbers are enough to group digits without labels', (t) => { const o = train({}); t.diagnostic(show(o)); assert.ok(o.same > .75 && o.avg < .3, show(o)); });
test('a wider bottleneck rebuilds better', (t) => { const o = train({ k: 16, steps: 1100 }); t.diagnostic(show(o)); assert.ok(o.avg < .15, show(o)); });
test('it can clean up noise', (t) => { const o = train({ k: 16, noise: .4, steps: 1100 }); t.diagnostic(show(o)); assert.ok(o.avg < .18, show(o)); });
test('tidiness 1 keeps groups, too much collapses the map', (t) => { const a = train({ tidy: 1 }), b = train({ tidy: 40, steps: 300 }); t.diagnostic(show([a, b])); assert.ok(a.same > .7, show(a)); assert.ok(a.spread > .5 && a.spread < 1.5, show(a)); assert.ok(b.spread < .1, show(b)); });
