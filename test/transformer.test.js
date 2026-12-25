import test from 'node:test';
import assert from 'node:assert/strict';
import { GPT } from '../src/core/gpt.js';
import { crossEntropy, noGrad, rng } from '../src/core/engine.js';
import { BOOK, batchFor, makeTask, newOptimizer, trainStep } from '../src/labs/transformer.js';

/** Train as the lab does; returns the average of the last 30 steps. */
function run(kind, steps, { off = {}, net, lr = 0.004, seed = 2, ...o } = {}) {
  const task = makeTask(kind), r = rng(seed);
  net ??= new GPT({ vocab: task.chars.length, seed, ...o }); Object.assign(net.off, off);
  const opt = newOptimizer(net, lr); let loss = 0, acc = 0; const t = performance.now();
  for (let i = 0; i < steps; i++) { const s = trainStep(net, opt, batchFor(task, r, net)); if (i >= steps - 30) { loss += s.loss / 30; acc += s.acc / 30; } }
  return { task, net, loss, acc, ms: (performance.now() - t) / steps };
}

test('gradients flow correctly through the whole model', () => {
  const net = new GPT({ vocab: 5, ctx: 4, dim: 8, heads: 2, layers: 2, seed: 3 }), ids = [0, 1, 2, 3, 4, 3, 2, 1], y = [1, 2, 3, 4, 3, 2, 1, 0];
  const loss = () => crossEntropy(net.f(ids, 2, 4), y); loss().backward();
  for (const p of net.params) {
    let i = 0; p.grad.forEach((g, k) => { if (Math.abs(g) > Math.abs(p.grad[i])) i = k; });
    const v = p.data[i], e = 2e-3; p.data[i] = v + e; const a = loss().item(); p.data[i] = v - e; const b = loss().item(); p.data[i] = v;
    assert.ok(Math.abs((a - b) / (2 * e) - p.grad[i]) < 1e-2, `${p.shape}: ${(a - b) / (2 * e)} vs ${p.grad[i]}`);
  }
});
test('no peeking: later characters never change earlier predictions', () => {
  const net = new GPT({ vocab: 5, ctx: 6, dim: 16, seed: 1 }), a = net.f([1, 2, 3, 4, 0, 1], 1, 6).data.slice(0, 15), b = net.f([1, 2, 3, 0, 3, 3], 1, 6).data.slice(0, 15);
  assert.deepEqual([...a], [...b]);
});
test('attention rows add up to 1', () => {
  const net = new GPT({ vocab: 5, ctx: 6, dim: 16, heads: 4 }); net.f([1, 2, 3, 4, 0, 1], 1, 6);
  const { data } = net.trace.blocks[1].att; for (let i = 0; i < data.length; i += 6) assert.ok(Math.abs(data.slice(i, i + 6).reduce((x, y) => x + y) - 1) < 1e-5);
});
test('every combination of switches still runs', () => {
  const keys = ['position', 'attention', 'mlp', 'residual', 'norm'], net = new GPT({ vocab: 5, ctx: 4, dim: 8, heads: 2 });
  for (let m = 0; m < 32; m++) { keys.forEach((k, i) => { net.off[k] = !!(m >> i & 1); }); assert.ok(noGrad(() => net.f([0, 1, 2, 3], 1, 4)).data.every(Number.isFinite)); }
});
test('the story: starts at random guessing, then uses context; attention is what makes the difference', (t) => {
  const first = run('story', 30).loss, { task, loss, ms } = run('story', 350), alone = run('story', 150, { off: { attention: true } });
  t.diagnostic(`${BOOK.length} characters, uniform ${task.uniform.toFixed(2)}, frequency ${task.frequency.toFixed(2)}, 350 steps ${loss.toFixed(2)}, no attention ${alone.loss.toFixed(2)}, ${ms.toFixed(1)} ms/step`);
  assert.ok(first > task.frequency - 0.5 && loss < 0.9 && alone.loss > loss + 0.6);
});
test('reversing is learned exactly, and collapses without positions', (t) => {
  const a = run('reverse', 350), b = run('reverse', 30, { net: a.net, off: { position: true } });
  t.diagnostic(`accuracy ${a.acc.toFixed(3)}, positions off ${b.acc.toFixed(3)}, ${a.ms.toFixed(1)} ms/step`);
  assert.ok(a.acc >= 0.98 && b.acc < 0.5);
});
test('sorting is learned', (t) => { const a = run('sort', 400); t.diagnostic(`accuracy ${a.acc.toFixed(3)}`); assert.ok(a.acc >= 0.9); });
