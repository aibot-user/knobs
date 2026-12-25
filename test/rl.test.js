import test from 'node:test';
import assert from 'node:assert/strict';
import { Agent, Grid, MAPS, shortest } from '../src/labs/rl.js';

const opts = { eps: 0.1, alpha: 0.3, gamma: 0.95, slip: 0 };
function learn(map, rule, episodes = 600, seed = 1) {
  const a = new Agent(new Grid(map), { seed });
  for (let n = 0; a.episodes < episodes && n < 150000; n++) a.step({ rule, ...opts });
  const p = a.plan(); return { a, p, rows: p.path.map((s) => Math.floor(s / a.grid.w)) };
}
test('one Q-learning update matches the formula', () => {
  const a = new Agent(new Grid(['SG'])); a.q.set([-9, 0, -9, -9]); // right is best
  assert.equal(a.step({ ...opts, rule: 'q', eps: 0 }), 10); assert.ok(Math.abs(a.q[1] - 3) < 1e-6);
});
test('the maze is solved', () => assert.ok(learn(MAPS.maze, 'q').p.goal));
test('a wall across the maze route forces a longer one, and the agent relearns', () => {
  const { a, p } = learn(MAPS.maze, 'q', 100); assert.equal(p.path.length - 1, 13); assert.equal(shortest(a.grid), 13);
  a.grid.cells[36] = '#'; a.q.fill(0, 144, 148); a.begin(); assert.equal(shortest(a.grid), 17);
  for (let n = 0; n < 20000; n++) a.step({ rule: 'q', ...opts });
  assert.equal(a.plan().path.length - 1, 17);
});
test('the hacked goal is 15 moves from the coin', () => assert.equal(shortest(new Grid(MAPS.hack.map((r) => r.replace('S', '.').replace('o', 'S')))), 15));
for (const seed of [1, 2, 3]) test(`cliff: Q-learning hugs the edge, SARSA keeps away (seed ${seed})`, () => {
  const q = learn(MAPS.cliff, 'q', 600, seed), s = learn(MAPS.cliff, 'sarsa', 600, seed);
  assert.equal(q.p.path.length, 12); assert.ok(s.p.goal); assert.ok(s.rows.filter((r) => r === 2).length <= 4);
});
test('the coin gets hacked, and paving over it fixes the behaviour', () => {
  const { a, p } = learn(MAPS.hack, 'q', 300), coin = a.grid.cells.indexOf('o');
  assert.ok(!p.goal && p.path.slice(-3).includes(coin));
  a.grid.cells[coin] = '.'; a.q.fill(0, coin * 4, coin * 4 + 4);
  for (let n = 0; n < 150000 && !a.plan().goal; n++) for (let i = 0; i < 50; i++) a.step({ rule: 'q', ...opts });
  assert.ok(a.plan().goal);
});
test('walls block and slipping moves sideways', () => {
  const g = new Grid(['S#', '.G']); assert.deepEqual(g.move(0, 1, 0, () => 0), [0, -1, false]);
  assert.deepEqual(g.move(0, 1, 1, () => 0.4), [2, -1, false]);
});
