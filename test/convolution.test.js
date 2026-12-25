import test from 'node:test';
import assert from 'node:assert/strict';
import { PRESETS, convolve, outSize, parseKernel, picture, pool2 } from '../src/labs/convolution.js';
import { conv2d, maxPool, tensor } from '../src/core/engine.js';

const img = picture('digit'), T = (d, n) => tensor(d, [1, 1, n, n]);
const near = (a, b) => { assert.equal(a.length, b.length); a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-4)); };
for (const [name, k] of Object.entries(PRESETS)) for (const pad of [0, 1, 2]) test(`${name}, padding ${pad} agrees with the engine`, () => near(convolve(img, 20, k, 1, pad).data, conv2d(T(img, 20), T(k, 3), pad).data));
test('stride picks every s-th position', () => {
  const a = convolve(img, 20, PRESETS.Emboss, 1, 1), b = convolve(img, 20, PRESETS.Emboss, 3, 1);
  for (let r = 0; r < b.n; r++) for (let c = 0; c < b.n; c++) assert.equal(b.data[r * b.n + c], a.data[r * 3 * a.n + c * 3]);
});
test('pooling agrees with the engine', () => near(pool2(img, 20).data, maxPool(T(img, 20)).data));
test('size formula and the size experiments', () => { assert.equal(outSize(20, 3, 1, 1), 20); assert.equal(outSize(20, 3, 4, 0), 5); assert.equal(outSize(7, 3, 2, 0), 3); });
test('a negative kernel with ReLU gives nothing', () => assert.ok(convolve(img, 20, Array(9).fill(-1)).data.every((v) => Math.max(0, v) === 0)));
test('kernel text is checked', () => { assert.equal(parseKernel('1 2 3'), null); assert.equal(parseKernel('a b c d e f g h i'), null); assert.deepEqual(parseKernel('1,0 −1 0 0 0 0 0 .5'), [1, 0, -1, 0, 0, 0, 0, 0, .5]); });
