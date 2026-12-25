import test from 'node:test';
import assert from 'node:assert/strict';
import { MLP, makeData } from '../src/labs/network.js';
import { Optimizer, bceLogits, tensor } from '../src/core/engine.js';

/** Train the way the lab does; returns final accuracy. */
function train(kind, sizes, steps, lr = 0.03) {
  const d = makeData(kind, 200, 0.03), x = tensor(d.flatMap((p) => [p.x, p.y]), [d.length, 2]), y = d.map((p) => p.c);
  const net = new MLP(sizes, 'tanh', 2), opt = new Optimizer(net.params, { lr });
  for (let i = 0; i < steps; i++) { bceLogits(net.f(x), y).backward(); opt.step(); }
  const z = net.f(x).data; return y.reduce((n, c, i) => n + ((z[i] > 0) === !!c), 0) / y.length;
}
test('default setup solves the circle', () => assert.ok(train('circle', [2, 5, 5, 1], 800) >= 0.98));
test('one hidden layer is enough for the circle experiment', () => assert.ok(train('circle', [2, 5, 1], 1500) >= 0.98));
test('the spiral experiment is achievable', () => assert.ok(train('spiral', [2, 8, 8, 8, 1], 3000) >= 0.95));
test('the hero network solves its spiral', () => assert.ok(train('spiral', [2, 16, 16, 1], 1400, 0.015) >= 0.95));
