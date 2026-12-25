import { rng } from '../core/engine.js';
import { color, contrast, fmt } from '../core/ui.js';

export const ACTIONS = [[-1, 0, '↑'], [0, 1, '→'], [1, 0, '↓'], [0, -1, '←']];
/** S start, G goal (ends, +10), X pit (ends, −10), # wall, o coin (+1 on every visit), C cliff (−100, back to start) */
export const MAPS = {
  maze: ['S..#....', '.#.#.##.', '.#...#..', '.####.#.', '......#.', '.##X#...', '...#..#G'],
  cliff: ['..........', '..........', '..........', 'SCCCCCCCCG'],
  hack: ['S..#...', '...#.#.', '.o.#.#.', '...#.#.', '.....#G'],
  open: ['S.......', '........', '........', '........', '........', '.......G'],
};

export class Grid {
  constructor(rows) { this.h = rows.length; this.w = rows[0].length; this.cells = rows.flatMap((r) => [...r]); }
  get start() { return this.cells.indexOf('S'); }
  encode() { return this.cells.map((c) => (c === '#' ? 'w' : c === '.' ? '_' : c)).join(''); }
  /** One move. slip is the chance of sliding to one side instead. → [next cell, reward, episode over] */
  move(s, a, slip, r) {
    if (slip && r() < slip) a = (a + (r() < 0.5 ? 1 : 3)) % 4;
    const y = Math.floor(s / this.w) + ACTIONS[a][0], x = s % this.w + ACTIONS[a][1];
    let n = y * this.w + x;
    if (y < 0 || x < 0 || y >= this.h || x >= this.w || this.cells[n] === '#') n = s;
    const c = this.cells[n];
    if (c === 'G') return [n, 10, true];
    if (c === 'X') return [n, -10, true];
    if (c === 'C') return [this.start, -100, false];
    return [n, c === 'o' ? 1 : -1, false];
  }
}

/** Fewest moves from start to goal, going round walls, pits and cliffs. Infinity if there is no way. */
export function shortest(g) {
  const far = new Map([[g.start, 0]]), queue = [g.start];
  for (const s of queue) for (let a = 0; a < 4; a++) {
    const [n, , over] = g.move(s, a, 0);
    if (g.cells[n] === 'G') return far.get(s) + 1;
    if (!over && !far.has(n)) { far.set(n, far.get(s) + 1); queue.push(n); }
  }
  return Infinity;
}

export class Agent {
  constructor(grid, { seed = 1 } = {}) { this.grid = grid; this.q = new Float32Array(grid.cells.length * 4); this.r = rng(seed); this.begin(); this.episodes = 0; }
  best(s) { let b = 0, ties = 1; for (let a = 1; a < 4; a++) { const d = this.q[s * 4 + a] - this.q[s * 4 + b]; if (d > 0) { b = a; ties = 1; } else if (d === 0 && this.r() < 1 / ++ties) b = a; } return b; }
  max(s) { return Math.max(this.q[s * 4], this.q[s * 4 + 1], this.q[s * 4 + 2], this.q[s * 4 + 3]); }
  choose(s, eps) { return this.r() < eps ? this.r.int(4) : this.best(s); }
  begin() { this.s = this.grid.start; this.a = null; this.total = 0; this.t = 0; this.trail = [this.s]; }
  /** One move and one update. rule: 'q' or 'sarsa'. Returns the episode's total reward when it ends, else null. */
  step({ rule, eps, alpha, gamma, slip, limit = 200 }) {
    const { s } = this, a = rule === 'sarsa' && this.a != null ? this.a : this.choose(s, eps);
    const [n, reward, over] = this.grid.move(s, a, slip, this.r);
    const next = rule === 'sarsa' && !over ? this.choose(n, eps) : null;
    const future = over ? 0 : rule === 'sarsa' ? this.q[n * 4 + next] : this.max(n);
    this.surprise = reward + gamma * future - this.q[s * 4 + a];
    this.q[s * 4 + a] += alpha * this.surprise;
    this.s = n; this.a = next; this.total += reward; this.t++; this.trail.push(n);
    if (over || this.t >= limit) { const total = this.total; this.reached = this.grid.cells[n] === 'G'; this.lastTrail = this.trail; this.episodes++; this.begin(); return total; }
    return null;
  }
  /** Follow the best action from the start with no slipping. Stops at an end or when it loops. */
  plan() {
    const path = [this.grid.start], seen = new Set(path); let s = path[0], reward = 0;
    for (let i = 0; i < 200; i++) {
      let a = 0; for (let k = 1; k < 4; k++) if (this.q[s * 4 + k] > this.q[s * 4 + a]) a = k;
      const [n, r, over] = this.grid.move(s, a, 0, this.r); path.push(n); reward += r; s = n;
      if (over || seen.has(n)) return { path, reward, goal: this.grid.cells[n] === 'G', loops: !over };
      seen.add(n);
    }
    return { path, reward, goal: false, loops: true };
  }
}

const decode = (s, w) => { const rows = []; for (let i = 0; i < s.length; i += w) rows.push(s.slice(i, i + w).replace(/w/g, '#').replace(/_/g, '.')); return rows; };

export default {
  id: 'rl',
  tagline: 'Nobody tells the agent where to go. It tries things, collects rewards, and slowly works out what each move is worth.',
  depths: {
    intuition: `<p>The agent (the ringed dot) starts knowing nothing, so it wanders. Every step costs 1 point and the goal pays 10. When it first stumbles on the goal, only the last move gets credit. Next time, reaching <em>that</em> square is already good news, so the move before it gets credit too. Watch the orange spread backwards from the goal.</p>
      <p>The arrows show the move it currently thinks is best in each square. The thick line is the route it would take with no exploring.</p>
      <p>It must sometimes act against its own advice, or it would never discover anything better. That is the <b>exploration rate</b>.</p>
      <p>In <b>Reward hack</b> the designer added a coin to encourage the agent along the way, and forgot that it can be collected again and again. The agent does exactly what the reward says, not what the designer meant.</p>`,
    mechanics: `<p>The agent keeps a table with one number per square and move: its <b>Q-value</b>, the total reward it expects from there on, with later rewards counting a little less. The coloured triangles in a square are those four numbers. After each move it compares what it expected with what it got plus what it expects next, and shifts the number a little.</p>
      <p><b>Q-learning</b> assumes it will act perfectly from the next square on. <b>SARSA</b> uses the move it will really make, including the random ones. On the cliff that matters: Q-learning learns the short path along the edge and keeps falling off while exploring. SARSA learns to walk further from the edge.</p>
      <p>Large systems replace the table with a neural network, because there are far too many situations to list. The update is the same idea.</p>
      <p>In every map: goal +10, pit −10, coin +1, cliff −100 and back to the start, any other step −1. An episode is cut off after 200 moves.</p>`,
    maths: `<p>After doing <i>a</i> in square <i>s</i>, getting reward <i>r</i> and landing in <i>s′</i>:</p>
      <p class="eq">Q-learning: Q(s,a) ← Q(s,a) + α [ r + γ max<sub>a′</sub> Q(s′,a′) − Q(s,a) ]</p>
      <p class="eq">SARSA: Q(s,a) ← Q(s,a) + α [ r + γ Q(s′,a′) − Q(s,a) ]</p>
      <p>α is the learning rate. γ is the discount: a reward <i>k</i> steps away counts γ<sup>k</sup> as much. The bracket is the <b>temporal-difference error</b>, the surprise.</p>
      <p>A coin worth 1, collected every second move with a cost of 1 in between, is worth (1 − γ) / (1 − γ²) = 1 / (1 + γ) at the moment of taking it. That is small but never negative. The goal is 15 moves from the coin, so leaving earns 10 − 14 = −4 even when nothing is discounted. Looping wins at every discount, so the reward itself has to change.</p>`,
  },
  code: `
Q = np.zeros((n_states, 4))

for episode in range(500):
    s, done = env.reset(), False
    a = explore(Q, s)                  # best move, or a random one with chance eps
    while not done:
        s2, r, done = env.step(a)
        a2 = explore(Q, s2)
        future = Q[s2].max()           # Q-learning
        # future = Q[s2, a2]           # SARSA
        Q[s, a] += alpha * (r + gamma * future * (not done) - Q[s, a])
        s, a = s2, a2`,
  experiments: [
    { id: 'detour', text: 'In the maze, let it settle, then paint a wall across its route. Watch it unlearn the old way and settle on the longer one.' },
    { id: 'safe', text: 'On the cliff, get SARSA to choose a safe route: one that uses the row next to the edge only in the first and last columns.' },
    { id: 'edge', text: 'On the cliff, get Q-learning to choose the shortest route, right along the edge.' },
    { id: 'hack', text: 'Break it: get the agent to loop on the coin and ignore the goal.' },
    { id: 'fix', text: 'Fix the reward hack: repaint that map so that the agent settles on a route to the goal.' },
  ],
  mount({ stage, ui, achieve }) {
    const world = ui.panel(stage, 'The world', { wide: true, note: 'Orange: expects gain. Blue: expects loss. Arrow: best move so far. Thick line: planned route. Click or drag to paint walls, or pick another tile.' });
    const perf = ui.panel(stage, 'Reward per episode', { wide: true, note: 'An episode is one attempt, from the start until it ends. The chart adds one step per episode.' });

    let g = ui.group('World');
    const map = ui.select({ key: 'map', label: 'Map', options: [['maze', 'Maze'], ['cliff', 'Cliff walk'], ['hack', 'Reward hack'], ['open', 'Empty field']], value: 'maze', parent: g }, () => { cells.set('', true); load(); });
    const brush = ui.select({ key: 'brush', label: 'Paint with', options: [['#', 'Wall'], ['.', 'Floor'], ['X', 'Pit'], ['G', 'Goal'], ['o', 'Coin'], ['S', 'Start']], value: '#', parent: g });
    const slip = ui.slider({ key: 'slip', label: 'Slip chance', min: 0, max: 0.5, step: 0.05, value: 0, hint: 'How often a move slides sideways.', parent: g });
    g = ui.group('Agent');
    const rule = ui.select({ key: 'rule', label: 'Learning rule', options: [['q', 'Q-learning'], ['sarsa', 'SARSA']], value: 'q', parent: g }, () => restart());
    const eps = ui.slider({ key: 'eps', label: 'Exploration', min: 0, max: 1, step: 0.01, value: 0.1, format: (v) => `${Math.round(v * 100)}%`, parent: g });
    const gamma = ui.slider({ key: 'gamma', label: 'Discount', min: 0, max: 1, step: 0.01, value: 0.95, hint: 'How much the future counts.', parent: g });
    const alpha = ui.slider({ key: 'alpha', label: 'Learning rate', min: 0.01, max: 1, step: 0.01, value: 0.3, parent: g });
    // Painted maps travel in the link through a hidden text control.
    const cells = ui.text({ key: 'cells', label: 'Map cells', value: '', maxLength: 90 }); cells.el.hidden = true;

    let grid, agent, seed = 1, plan, stable = 0, average;
    const load = () => {
      const rows = MAPS[map.value], w = rows[0].length, custom = cells.value;
      const ok = custom.length === rows.length * w && /^[SGXCow_]+$/.test(custom) && custom.split('S').length === 2;
      grid = new Grid(ok ? decode(custom, w) : rows); restart();
    };
    const cv = ui.canvas(world, { label: 'Gridworld with learned values and best moves', height: (w) => Math.min(w / grid.w * grid.h, 460), draw, onPointer(e) {
      if (!e.down || (e.type !== 'down' && e.type !== 'move')) return;
      const [cell, ox, oy] = place(cv.w, cv.h), x = Math.floor((e.x - ox) / cell), y = Math.floor((e.y - oy) / cell);
      if (x < 0 || y < 0 || x >= grid.w || y >= grid.h) return;
      const i = y * grid.w + x, c = brush.value;
      if (grid.cells[i] === c || grid.cells[i] === 'S') return;
      if (c === 'S') grid.cells[grid.start] = '.';
      grid.cells[i] = c; agent.q.fill(0, i * 4, i * 4 + 4); agent.begin(); plan = agent.plan(); stable = 0;
      cells.set(grid.encode()); cv.redraw();
    } });
    const stats = ui.stats(perf, ['episodes', 'average reward', 'planned route']);
    const chart = ui.chart(perf, { label: 'Reward per episode over time', series: [{ name: 'reward', color: 'muted' }, { name: 'average', color: 'ink' }], max: 10 });
    const trainer = ui.trainer({ step, onFrame, parent: g, stepsPerFrame: 12, autoplay: false, restart: () => { seed++; restart(); } });

    function restart() { agent = new Agent(grid, { seed }); average = null; stable = 0; plan = agent.plan(); chart.clear(); stats.set({ episodes: '0', 'average reward': '–', 'planned route': '–' }); cv.redraw(); }
    function step() {
      const total = agent.step({ rule: rule.value, eps: eps.value, alpha: alpha.value, gamma: gamma.value, slip: slip.value });
      if (total == null) return;
      average = average == null ? total : average * 0.95 + total * 0.05;
      chart.push({ reward: total, average });
      const next = agent.plan(), key = (p) => p.path.join();
      stable = key(next) === key(plan) ? stable + 1 : 0; plan = next;
      if (stable >= 10) judge();
    }
    /** Which experiment does the settled route satisfy? */
    function judge() {
      const rows = plan.path.map((s) => Math.floor(s / grid.w));
      if (cells.value) { // repainted; the others need the original map
        if (map.value === 'hack' && plan.goal) achieve('fix');
        if (map.value === 'maze' && plan.goal && grid.start === 0 && grid.cells.at(-1) === 'G' && shortest(grid) > shortest(new Grid(MAPS.maze))) achieve('detour');
        return;
      }
      if (map.value === 'cliff' && plan.goal && slip.value === 0) {
        const alongEdge = plan.path.filter((s, i) => rows[i] === grid.h - 2).length;
        if (rule.value === 'sarsa' && alongEdge <= 2) achieve('safe');
        if (rule.value === 'q' && plan.path.length === grid.w + 2) achieve('edge');
      }
      if (map.value === 'hack') { if (!plan.goal && plan.path.slice(-3).some((s) => grid.cells[s] === 'o')) achieve('hack'); }
    }
    function onFrame() {
      cv.redraw();
      stats.set({ episodes: String(agent.episodes), 'average reward': average == null ? '–' : average.toFixed(1), 'planned route': plan.goal ? `${plan.path.length - 1} moves to goal` : plan.path.slice(-3).some((s) => grid.cells[s] === 'o') ? 'loops on the coin' : 'none yet' });
    }
    function place(w, h) { const c = Math.min(w / grid.w, h / grid.h); return [c, (w - c * grid.w) / 2, (h - c * grid.h) / 2]; }

    function draw(c, w, h) {
      const [z, ox, oy] = place(w, h), { q } = agent, at = (s) => [ox + (s % grid.w + .5) * z, oy + (Math.floor(s / grid.w) + .5) * z];
      let big = 1; grid.cells.forEach((k, s) => { if (k !== '#') big = Math.max(big, Math.abs(agent.max(s))); });
      c.textAlign = 'center'; c.textBaseline = 'middle';
      grid.cells.forEach((k, s) => {
        const [x, y] = at(s), a = z / 2 - 1;
        if (k === '#') { c.fillStyle = color.get('muted'); c.fillRect(x - a, y - a, 2 * a, 2 * a); return; }
        if (k === 'G' || k === 'X' || k === 'C') {
          c.fillStyle = color.get(k === 'G' ? 'good' : 'neg'); c.fillRect(x - a, y - a, 2 * a, 2 * a);
          c.fillStyle = color.get('panel'); c.font = `700 ${Math.max(10, Math.min(15, z * .24))}px system-ui, sans-serif`;
          c.fillText(k === 'G' ? 'Goal' : k === 'X' ? 'Pit' : z > 44 ? 'Cliff' : '×', x, y); return;
        }
        // Four triangles: one per move, coloured by its Q-value.
        ACTIONS.forEach(([dy, dx], i) => {
          c.fillStyle = color.diverge(q[s * 4 + i] / big * .8);
          c.beginPath(); c.moveTo(x, y); c.lineTo(x + a * (dx - dy), y + a * (dy + dx)); c.lineTo(x + a * (dx + dy), y + a * (dy - dx)); c.fill();
        });
        const m = agent.max(s), b = [0, 1, 2, 3].filter((i) => q[s * 4 + i] === m);
        if (b.length < 4) { // a filled arrowhead towards the best move
          const [dy, dx] = ACTIONS[b[0]], u = z * .13, px = x + dx * z * .3, py = y + dy * z * .3;
          c.fillStyle = contrast(color.divergeRGB(m / big * .8)); c.beginPath(); c.moveTo(px + dx * u, py + dy * u); c.lineTo(px + dy * u, py + dx * u); c.lineTo(px - dy * u, py - dx * u); c.fill();
        }
        if (k === 'o') { c.beginPath(); c.arc(x, y, z * .17, 0, 7); c.fillStyle = color.cat(4); c.fill(); c.strokeStyle = color.get('ink'); c.lineWidth = 1; c.stroke(); c.fillStyle = color.get('panel'); c.font = `700 ${z * .2}px system-ui, sans-serif`; c.fillText('+1', x, y); }
      });
      if (agent.episodes) { // the route it would take with no exploring
        c.strokeStyle = color.get('ink'); c.lineWidth = Math.max(2, z * .06); c.lineJoin = c.lineCap = 'round'; c.globalAlpha = .8;
        c.beginPath(); plan.path.forEach((s) => c.lineTo(...at(s))); c.stroke(); c.globalAlpha = 1;
      }
      const [sx, sy] = at(grid.start); c.font = `600 ${Math.max(9, Math.min(13, z * .2))}px system-ui, sans-serif`; c.lineJoin = 'round';
      c.lineWidth = 4; c.strokeStyle = color.get('panel'); c.strokeText('Start', sx, sy); c.fillStyle = color.get('ink'); c.fillText('Start', sx, sy);
      if (agent.episodes && plan.goal) { // keep the goal's name readable where the route ends
        const [gx, gy] = at(plan.path.at(-1)); c.font = `700 ${Math.max(10, Math.min(15, z * .24))}px system-ui, sans-serif`; c.lineWidth = 5; c.strokeStyle = color.get('good'); c.strokeText('Goal', gx, gy); c.fillStyle = color.get('panel'); c.fillText('Goal', gx, gy);
      }
      const [x, y] = at(agent.s); c.beginPath(); c.arc(x, y, z * .16, 0, 7); c.fillStyle = color.get('ink'); c.fill(); c.lineWidth = 3; c.strokeStyle = color.get('panel'); c.stroke();
    }
    load(); trainer.play();
  },
};
