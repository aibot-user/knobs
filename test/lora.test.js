import test from 'node:test';
import assert from 'node:assert/strict';
import { AdaptNet, PRETRAIN, accuracy, count, inputs, makeTask, trainStep } from '../src/labs/lora.js';
import { Optimizer, matmul, noGrad } from '../src/core/engine.js';

const At = makeTask('wave', 500, 2), net = new AdaptNet();
const learn = (params, d, steps) => { const o = new Optimizer(params, { lr: 0.01 }), x = inputs(d), y = d.map((p) => p.c); for (let i = 0; i < steps; i++) trainStep(net, o, x, y); };
learn(net.prepare('full'), makeTask('wave', 240, 1), PRETRAIN);
const pre = net.save(), preA = accuracy(net, At), total = count(net.base);
function adapt(method, task, steps, rank = 2, alpha = 8) {
  net.load(pre); const ps = net.prepare(method, rank); net.scale = alpha / rank;
  learn(ps, makeTask(task, 240, 4), steps);
  return { n: count(ps), b: accuracy(net, makeTask(task, 500, 5)), a: accuracy(net, At) };
}
test('pretraining solves task A', () => assert.ok(preA >= 0.95, `${preA}`));
test('training everything learns B and forgets A', () => { const r = adapt('full', 'turn', 300); assert.ok(r.b >= 0.95 && r.a < 0.75, JSON.stringify(r)); });
test('LoRA starts as an exact copy of the pretrained model', () => { net.load(pre); net.prepare('lora', 4); assert.equal(accuracy(net, At), preA); });
test('LoRA at rank 1, with under 15% of the numbers passes 95%', () => { const r = adapt('lora', 'turn', 500, 1); assert.ok(r.n < total * 0.15 && r.b >= 0.95, JSON.stringify({ ...r, total })); });
test('unplugging the adapter restores task A bit for bit', () => {
  const r = adapt('lora', 'turn', 300); assert.ok(r.b >= 0.9, JSON.stringify(r));
  net.save().forEach((w, i) => assert.deepEqual(w, pre[i]));
  net.on = false; assert.equal(accuracy(net, At), preA);
});
test('the rank 1 update really has rank 1', () => {
  adapt('lora', 'turn', 50, 1); const { A, B } = net.lora[1], d = noGrad(() => matmul(A, B)).data;
  for (let i = 1; i < 24; i++) for (let j = 1; j < 24; j++) assert.ok(Math.abs(d[0] * d[i * 24 + j] - d[j] * d[i * 24]) < 1e-6);
});
test('the last layer alone is not enough for the ring after 600 steps', () => assert.ok(adapt('head', 'ring', 600).b < 0.92));
