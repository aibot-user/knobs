import test from 'node:test';
import assert from 'node:assert/strict';
import { CharRNN, TEXTS, encode, gradientReach, sample, windowLoss } from '../src/labs/rnn.js';
import { Optimizer, rng } from '../src/core/engine.js';

/** Train the way the lab does; returns the smoothed loss. */
function train(text, { hidden = 32, length = 20, lr = 0.001, clip = 1, steps }) {
  const data = encode(text), net = new CharRNN(data.vocab.length, hidden, 1), opt = new Optimizer(net.params, { lr, clip }), r = rng(51);
  let s = null;
  for (let i = 0; i < steps; i++) { const L = windowLoss(net, data.ids, length, 8, r), v = L.item(); L.backward(); opt.step(); s = s == null ? v : 0.95 * s + 0.05 * v; }
  return { s, net, data };
}
test('defaults learn the rhyme and write its words', () => {
  const { s, net, data } = train(TEXTS.rhyme, { steps: 700 });
  assert.ok(s < 0.5, `loss ${s}`);
  const words = new Set(TEXTS.rhyme.split(/[ .]+/)), wrote = sample(net, data, 200, 0.6, rng(3)).split(/[ .]+/).slice(1, -1);
  assert.ok(wrote.filter((w) => words.has(w)).length / wrote.length > 0.7, wrote.join(' '));
});
test('12 hidden units can reach 0.8', () => { const { s } = train(TEXTS.rhyme, { hidden: 12, lr: 0.02, steps: 1500 }); assert.ok(s < 0.8, `loss ${s}`); });
test('a long window makes the gradient vanish', () => {
  const data = encode(TEXTS.rhyme), n = gradientReach(new CharRNN(data.vocab.length, 32, 1), data.ids, 40);
  assert.equal(n.length, 40); assert.ok(n[0] / n[39] < 1e-3, `ratio ${n[0] / n[39]}`);
});
test('no clipping and a huge learning rate is worse than guessing', () => { const { s, data } = train(TEXTS.rhyme, { lr: 1, clip: 0, steps: 60 }); assert.ok(s > Math.log(data.vocab.length) * 1.1, `loss ${s}`); });
test('measuring the gradient leaves no gradient behind', () => {
  const data = encode(TEXTS.rhyme), net = new CharRNN(data.vocab.length, 8); gradientReach(net, data.ids, 5); assert.ok(net.params.every((p) => p.grad === null));
});
test('odd text is handled', () => { assert.equal(encode(''), null); assert.equal(encode('aaa'), null); assert.ok(encode('a😀').vocab.includes('😀')); });
