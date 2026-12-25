import test from 'node:test';
import assert from 'node:assert/strict';
import { Neuron, makePoints } from '../src/labs/neuron.js';

const fit = (kind, act, n = 1200, lr = 0.5) => { const p = makePoints(kind), u = new Neuron(-0.5, 0.8, 0.1); for (let i = 0; i < n; i++) u.train(p, act, lr); return u.accuracy(p, act); };
for (const kind of ['sides', 'and', 'or']) test(`sigmoid learns ${kind}`, () => assert.equal(fit(kind, 'sigmoid'), 1));
test('tanh learns two sides', () => assert.equal(fit('sides', 'tanh', 800, 0.1), 1));
test('relu learns two sides from a live start', () => { const p = makePoints('sides'), u = new Neuron(1, -0.5, 0.5); for (let i = 0; i < 800; i++) u.train(p, 'relu', 0.2); assert.equal(u.accuracy(p, 'relu'), 1); });
test('the step has no gradient, so nothing moves', () => { const p = makePoints('sides'), u = new Neuron(1, 2, 0.5); for (let i = 0; i < 60; i++) u.train(p, 'step', 5); assert.deepEqual([...u.w.data, ...u.b.data], [1, 2, 0.5]); });
test('no line gets more than three of the four XOR corners', () => {
  const p = makePoints('xor'); let best = 0;
  for (let a = 0; a < 360; a += 3) for (let b = -1.5; b <= 1.5; b += 0.05) best = Math.max(best, new Neuron(Math.cos(a / 57.3), Math.sin(a / 57.3), b).accuracy(p, 'sigmoid'));
  assert.equal(best, 0.75); assert.ok(fit('xor', 'sigmoid', 300) <= 0.76);
});
test('slider settings exist that are all right, and all wrong', () => {
  const p = makePoints('sides'); assert.equal(new Neuron(4, -3, 0).accuracy(p, 'sigmoid'), 1); assert.equal(new Neuron(-4, 3, 0).accuracy(p, 'sigmoid'), 0);
});
