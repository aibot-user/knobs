import test from 'node:test';
import assert from 'node:assert/strict';
import * as E from '../src/core/engine.js';

const r = E.rng(7);
/** Compare autograd with central differences for every input value. */
function gradcheck(fn, inputs, tol = 2e-2) {
  const weights = E.randn([fn(...inputs).size], r); // random projection to a scalar
  const loss = () => E.sum(E.mul(E.reshape(fn(...inputs), [-1]), weights));
  inputs.forEach((t) => { t.grad = null; });
  loss().backward();
  const eps = 1e-2;
  for (const t of inputs) for (let i = 0; i < t.size; i++) {
    const v = t.data[i];
    t.data[i] = v + eps; const a = loss().item();
    t.data[i] = v - eps; const b = loss().item();
    t.data[i] = v;
    const num = (a - b) / (2 * eps), got = t.grad[i];
    assert.ok(Math.abs(num - got) <= tol * Math.max(1, Math.abs(num)), `value ${i}: autograd ${got}, numeric ${num}`);
  }
}
const R = (...s) => E.randn(s, r, 1, true);
/** Values spaced away from kinks and ties, for relu and maxPool. */
const spaced = (...s) => { const n = s.reduce((a, b) => a * b); return new E.Tensor(r.shuffle([...Array(n).keys()]).map((i) => (i - n / 2 + 0.5) * 0.2), s, true); };

const cases = {
  'add broadcast': [E.add, R(2, 3, 4), R(3, 1)], 'mul broadcast': [E.mul, R(3, 4), R(4)],
  relu: [E.relu, spaced(3, 4)], leakyRelu: [E.leakyRelu, spaced(3, 4)], tanh: [E.tanh, R(5)], sigmoid: [E.sigmoid, R(5)],
  gelu: [E.gelu, R(6)], exp: [E.exp, R(5)], square: [E.square, R(5)], mean: [E.mean, R(3, 4)],
  log: [E.log, new E.Tensor([0.5, 1, 2, 3], [4], true)],
  permute: [(a) => E.permute(a, [2, 0, 1]), R(2, 3, 4)], transpose: [E.transpose, R(2, 3, 4)],
  take: [(a) => E.take(a, [2, 0, 2]), R(3, 4)], sliceLast: [(a) => E.sliceLast(a, 1, 3), R(3, 4)],
  concatLast: [(a, b) => E.concatLast([a, b]), R(3, 2), R(3, 4)],
  'matmul shared': [E.matmul, R(2, 3, 4), R(4, 2)], 'matmul batched': [E.matmul, R(2, 3, 4), R(2, 4, 2)],
  softmax: [E.softmax, R(3, 4)], normLast: [E.normLast, R(3, 6)],
  crossEntropy: [(a) => E.crossEntropy(a, [1, -1, 3]), R(3, 4)], bceLogits: [(a) => E.bceLogits(a, [1, 0, 0.5]), R(3)],
  mse: [E.mse, R(3, 2), R(3, 2)], conv2d: [(x, k) => E.conv2d(x, k), R(2, 2, 5, 4), R(3, 2, 3, 3)],
  'conv2d padded': [(x, k) => E.conv2d(x, k, 1), R(1, 2, 4, 4), R(2, 2, 3, 3)], maxPool: [E.maxPool, spaced(1, 2, 4, 4)],
};
for (const [name, [fn, ...inputs]] of Object.entries(cases)) test(`gradient: ${name}`, () => gradcheck(fn, inputs));

test('a tensor used twice accumulates gradient', () => {
  const x = E.tensor([3], [1], true); E.sum(E.mul(x, x)).backward(); assert.equal(x.grad[0], 6);
});
test('conv2d matches a hand-computed example', () => {
  const o = E.conv2d(E.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 1, 3, 3]), E.tensor([1, 0, 0, -1], [1, 1, 2, 2]));
  assert.deepEqual([...o.data], [-4, -4, -4, -4]);
});
test('noGrad records nothing', () => assert.equal(E.noGrad(() => E.tanh(R(3))).requiresGrad, false));
for (const [kind, lr] of [['sgd', 0.5], ['momentum', 0.1], ['rmsprop', 0.01], ['adam', 0.02]]) test(`${kind} learns XOR`, () => {
  const g = E.rng(3), a = new E.Linear(2, 8, g), b = new E.Linear(8, 1, g), x = E.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]);
  const o = new E.Optimizer([...a.params, ...b.params], { kind, lr }); let l;
  for (let i = 0; i < 1500; i++) { l = E.bceLogits(b.f(E.tanh(a.f(x))), [0, 1, 1, 0]); l.backward(); o.step(); }
  assert.ok(l.item() < 0.1, `loss ${l.item()}`);
});
test('an op that passes no gradient back does not crash its parents', () => {
  const w = R(2, 2), stop = E.op(new Float32Array(2), [1, 2], [E.matmul(E.tensor([[1, 2]]), w)], () => {});
  E.sum(stop).backward(); assert.equal(w.grad, null);
});
