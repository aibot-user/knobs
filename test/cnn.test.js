import test from 'node:test';
import assert from 'node:assert/strict';
import { CNN, N, best, occlusion, prepare } from '../src/labs/cnn.js';
import { Optimizer, crossEntropy, rng } from '../src/core/engine.js';
import { digitBatch, digitStrokes, fitStrokes } from '../src/core/glyphs.js';

const held = digitBatch(200, rng(12345), N);
const accuracy = (net) => { const p = net.probs(held.x, 200); return held.y.filter((y, i) => best(p, i) === y).length / 200; };
function train(filters, steps, lr = .003) {
  const net = new CNN(filters, 1), o = new Optimizer(net.params, { lr }), r = rng(77);
  for (let i = 0; i < steps; i++) { const b = digitBatch(16, r, N); crossEntropy(net.f(b.x, 16), b.y).backward(); o.step(); }
  return net;
}
const net = train(4, 350);
test('starts at chance and learns to read held-out digits', () => { assert.ok(accuracy(new CNN(4, 1)) < .3); const a = accuracy(net); assert.ok(a >= .93, `accuracy ${a}`); });
test('size and place of a drawing do not matter', () => {
  const r = rng(5); let ok = 0;
  for (let i = 0; i < 100; i++) { const d = i % 10, s = fitStrokes(digitStrokes(d, r, .7), .3, .2, -.15); ok += best(net.probs(prepare(s))) === d; }
  assert.ok(ok >= 93, `${ok} of 100`);
});
test('reads hand-placed strokes that the generator did not make', () => {
  const line = (...p) => p.map(([x, y]) => [x / 100, y / 100]);
  const mine = { 1: [line([50, 15], [49, 50], [51, 85])], 7: [line([25, 20], [50, 19], [76, 21], [60, 50], [44, 86])], 4: [line([35, 15], [30, 40], [27, 55], [50, 56], [76, 54])].concat([line([62, 32], [61, 60], [60, 88])]),
    0: [line([52, 14], [36, 20], [28, 40], [27, 62], [38, 82], [54, 86], [68, 74], [73, 50], [70, 28], [60, 16], [50, 14])], 3: [line([30, 22], [48, 13], [66, 22], [64, 38], [46, 47], [66, 54], [72, 70], [58, 86], [36, 84], [26, 74])] };
  for (const [d, s] of Object.entries(mine)) assert.equal(best(net.probs(prepare(s))), +d, `drew a ${d}`);
});
test('occlusion points at the ink that matters', () => {
  const x = held.x.slice(0, N * N), p = net.probs(x), c = best(p), m = occlusion(net, x, c, p[c]);
  assert.equal(m.length, N * N); assert.ok(Math.max(...m) > 0); assert.ok(m.every((v) => v >= -1 && v <= 1));
});
test('one filter is enough for the experiment', () => { const a = accuracy(train(1, 600, .006)); assert.ok(a >= .85, `accuracy ${a}`); });
test('a huge learning rate breaks it', () => assert.ok(accuracy(train(4, 150, 1)) < .25));
