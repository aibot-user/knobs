import test from 'node:test';
import assert from 'node:assert/strict';
import { HIDDEN, PRETRAIN, QNet, accuracy, inputs, modelBytes, quantize, spiral } from '../src/labs/quantize.js';
import { Optimizer, bceLogits } from '../src/core/engine.js';

test('levels, clipping and per-neuron steps match hand-worked values', () => {
  const w = Float32Array.from([1, 10, -0.4, 5]); // columns: [1, -0.4] and [10, 5]
  assert.deepEqual([...quantize(w, [2, 2], { bits: 2, perNeuron: false }).out].map((v) => v + 0), [0, 10, 0, 10]); // step 10; 0.5 rounds up
  assert.deepEqual([...quantize(w, [2, 2], { bits: 2, perNeuron: true }).out].map((v) => +v.toFixed(4) + 0), [1, 10, 0, 10]);
  assert.deepEqual([...quantize(w, [2, 2], { bits: 2, perNeuron: false, clip: 0.5 }).out].map((v) => v + 0), [0, 5, 0, 5]);
  assert.deepEqual([...quantize(w, [2, 2], { bits: 1, perNeuron: true }).out].map((v) => +v.toFixed(4)), [0.7, 7.5, -0.7, 7.5]);
});
test('rounding error never exceeds half a step', () => {
  const l = new QNet().layers[1].w;
  for (const bits of [8, 6, 4, 3, 2]) { const { out, steps } = quantize(l.data, l.shape, { bits }); out.forEach((v, i) => assert.ok(Math.abs(v - l.data[i]) <= steps[i % HIDDEN] / 2 + 1e-6)); assert.ok(new Set([...l.data.keys()].filter((i) => i % HIDDEN === 0).map((i) => out[i])).size <= 2 ** bits - 1); }
});
test('model size is parameters times bits', () => assert.equal(modelBytes(7e9, 4), 3.5e9));

const d = spiral(), x = inputs(d), y = d.map((p) => p.c), net = new QNet();
let opt = new Optimizer(net.params, { lr: 0.01 });
for (let i = 0; i < PRETRAIN; i++) { bceLogits(net.f(x), y).backward(); opt.step(); }
const pre = net.save(), at = (bits, perNeuron, clip = 1) => accuracy(net, x, d, { bits, perNeuron, clip });
test('pretraining solves the spiral', () => assert.ok(accuracy(net, x, d) >= 0.98));
test('experiments: small without loss, per-neuron wins, and it breaks', (t) => {
  const rows = [8, 6, 4, 3, 2, 1].map((b) => [b, at(b, false), at(b, true), net.bytes({ bits: b, perNeuron: true }) / net.bytes({ bits: 32 })]); t.diagnostic(JSON.stringify(rows)); t.diagnostic(`3 bits, shared step, clip 60%: ${at(3, false, 0.6)}`);
  assert.ok(rows.some((r) => r[2] === 1 && r[3] < 0.25), 'small');
  assert.ok(rows.some((r) => r[2] - r[1] >= 0.2), 'neuron');
  assert.ok(rows.some((r) => Math.min(r[1], r[2]) < 0.65), 'break');
});
for (const bits of [2, 1]) test(`fine-tuning through the rounding rescues ${bits} bits`, () => {
  net.load(pre); opt = new Optimizer(net.params, { lr: 0.003 }); const o = { bits, perNeuron: true, clip: 1 }, was = accuracy(net, x, d, o); let best = 0;
  for (let i = 0; i < 700 && best < 0.95; i++) { bceLogits(net.f(x, o), y).backward(); opt.step(); if (i % 20 === 0) best = Math.max(best, accuracy(net, x, d, o)); }
  net.load(pre); assert.ok(was < 0.9 && best >= 0.95, `${was} → ${best}`);
});
