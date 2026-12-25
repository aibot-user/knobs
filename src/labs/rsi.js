import { Linear, Optimizer, bceLogits, noGrad, relu, rng, sigmoid, tanh, tensor } from '../core/engine.js';
import { color, el, fmt } from '../core/ui.js';

const ACT = { tanh, relu, sigmoid }, OPTS = ['sgd', 'momentum', 'rmsprop', 'adam'];
const TRAIN_STEPS = 40, TRAIN_POINTS = 48;

// ---------- tasks: small two-class problems, each with its own shape, size and angle ----------
export function makeTask(seed) {
  const r = rng(seed * 101 + 7), kind = r.int(3), a = r() * 6.283, f = 2 + r() * 2.5, cx = r() * 0.6 - 0.3, cy = r() * 0.6 - 0.3, C = Math.cos(a), S = Math.sin(a);
  return (x, y) => { const u = C * x + S * y, v = C * y - S * x; return +(kind === 0 ? v > 0.45 * Math.sin(f * u) : kind === 1 ? Math.hypot(x - cx, y - cy) < 0.62 : u * v > 0); };
}
function sample(task, n, r) { const xs = new Float32Array(n * 2), ys = []; for (let i = 0; i < n; i++) { xs[2 * i] = r() * 2 - 1; xs[2 * i + 1] = r() * 2 - 1; ys.push(task(xs[2 * i], xs[2 * i + 1])); } return [tensor(xs, [n, 2]), ys]; }

// ---------- inner loop: train one small network the way the genome says ----------
/** A generator, so the page can pause in the middle. Returns accuracy on `points` unseen points. */
export function* innerRun(g, taskSeed, runSeed, points) {
  const task = makeTask(taskSeed), r = rng(runSeed * 13 + 1), [x, y] = sample(task, TRAIN_POINTS, r), [X, Y] = sample(task, points, r);
  const w = Math.round(g.width), L = [new Linear(2, w, r), new Linear(w, w, r), new Linear(w, 1, r)], act = ACT[g.act];
  const f = (v) => L[2].f(act(L[1].f(act(L[0].f(v))))), opt = new Optimizer(L.flatMap((l) => l.params), { kind: g.opt, lr: g.lr });
  for (let i = 0; i < TRAIN_STEPS; i++) { bceLogits(f(x), y).backward(); opt.step(); if (i % 10 === 9) yield; }
  const z = noGrad(() => f(X)).data;
  return Y.reduce((n, c, i) => n + ((z[i] > 0) === !!c), 0) / points;
}
/** Mean accuracy over tasks; runSeed is a function so callers choose which randomness is shared. */
function* evaluate(g, tasks, points, runSeed) { let s = 0; for (const t of tasks) s += yield* innerRun(g, t, runSeed(t), points); return s / tasks.length; }

// ---------- outer loop: change how the learner learns ----------
export const START = { lr: 0.003, opt: 'sgd', width: 3, act: 'sigmoid', sigma: 0.6 };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
/** The mutation size is part of the genome and changes first, so the search also tunes how it searches. */
export function mutate(g, r, adapt = true) {
  const sigma = adapt ? clamp(g.sigma * Math.exp(0.35 * r.normal()), 0.05, 2.5) : g.sigma, flip = Math.min(0.5, 0.35 * sigma);
  return { sigma, lr: clamp(g.lr * Math.exp(1.2 * sigma * r.normal()), 1e-4, 3), width: clamp(g.width * Math.exp(0.7 * sigma * r.normal()), 2, 24), opt: r() < flip ? r.pick(OPTS) : g.opt, act: r() < flip ? r.pick(Object.keys(ACT)) : g.act };
}
const randomGenome = (r) => ({ lr: 1e-4 * 3e4 ** r(), width: 2 * 12 ** r(), opt: r.pick(OPTS), act: r.pick(Object.keys(ACT)), sigma: null });

const BENCH = 1000, HELD = Array.from({ length: 16 }, (_, i) => 5000 + i);

/**
 * Two searches with equal budgets. `self` mutates its current best; `random` draws fresh learners each time.
 * Selection sees only the benchmark. Held-out scores are measured for display and never fed back.
 * cfg: { tasks, points, children, adapt, recheck }.
 */
export class Search {
  constructor(cfg, seed = 1) { Object.assign(this, { cfg, seed, gen: 0, runs: 0, nodes: [], history: [], doing: 'measuring the starting learner', r: rng(seed * 997) }); this.it = this.loop(); }
  /** Advance by a few gradient steps. */
  step() { this.it.next(); }
  bench() { return Array.from({ length: this.cfg.tasks }, (_, i) => BENCH + this.seed * 50 + i); }
  /** Selection's view: few points, and a fresh random start every time, so luck is included. */
  * claim(g) { this.runs += this.cfg.tasks; return yield* evaluate(g, this.bench(), this.cfg.points, () => this.r.int(1e9)); }
  * audit(arm) { // same random numbers for everyone, many points
    arm.held = yield* evaluate(arm.g, HELD, 200, (t) => t);
    let s = 0; for (let k = 0; k < 3; k++) s += yield* evaluate(arm.g, this.bench(), 300, (t) => t * 7 + k); arm.retest = s / 3;
  }
  * loop() {
    const claim = yield* this.claim(START), root = { id: 0, gen: 0, parent: null, g: START, claim, kept: true };
    this.nodes.push(root); this.self = { g: START, claim, node: root }; this.random = { g: START, claim };
    yield* this.audit(this.self); this.random.held = this.self.held; this.random.retest = this.self.retest; this.record(true);
    for (;;) {
      this.gen++; const kids = [], n = this.cfg.children; let kept = false;
      for (let i = 0; i < n; i++) {
        this.doing = `testing child ${i + 1} of ${n}`;
        const g = mutate(this.self.g, this.r, this.cfg.adapt), node = { id: this.nodes.length, gen: this.gen, parent: this.self.node, g, claim: yield* this.claim(g), kept: false };
        this.nodes.push(node); kids.push(node);
      }
      // Judging the champion again with fresh luck removes the advantage of one lucky score.
      if (this.cfg.recheck) { this.doing = 're-testing both champions'; this.self.claim = yield* this.claim(this.self.g); this.random.claim = yield* this.claim(this.random.g); }
      this.doing = 'giving random search the same budget'; let changed = false;
      for (let i = 0; i < n; i++) { const g = randomGenome(this.r), c = yield* this.claim(g); if (c > this.random.claim) { Object.assign(this.random, { g, claim: c }); changed = true; } }
      const best = kids.reduce((a, b) => (b.claim > a.claim ? b : a));
      this.doing = 'measuring on held-out tasks';
      if (best.claim > this.self.claim) { best.kept = kept = true; this.self = { ...this.self, g: best.g, claim: best.claim, node: best }; yield* this.audit(this.self); }
      if (changed) yield* this.audit(this.random);
      this.record(kept);
    }
  }
  record(kept) { this.history.push({ gen: this.gen, claim: this.self.claim, retest: this.self.retest, held: this.self.held, random: this.random.held, kept, runs: (this.runs + this.cfg.tasks) / 2 }); }
}

const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`);
const LIMIT = 60;

export default {
  id: 'rsi',
  tagline: 'A learner that rewrites its own learning recipe, tests the change and keeps what works. The hard part is the test.',
  depths: {
    intuition: `<p>There are two loops. The <b>inner loop</b> trains a small network on a small task. The <b>outer loop</b> changes the recipe the inner loop follows: learning rate, optimiser, width and activation. It also changes the size of its own changes, so it is tuning how it searches. That last part is what makes it self-referential.</p>
      <p>It starts with a terrible recipe and improves. But compare two lines. The <b>claimed</b> score is what the search sees when it picks a winner. The <b>held-out</b> score is the same learner on ${HELD.length} tasks it was never selected on. When tests are few and noisy, the search keeps whoever got <i>lucky</i>, and the claim runs away from the truth. When a measure becomes a target, it stops being a good measure. That is Goodhart’s law.</p>
      <p>Also watch the random baseline, which learns nothing from its past. Here it is often as good or better, because the recipe has only four parts and good recipes are common. A clever loop has to earn its place against a simple one.</p>`,
    mechanics: `<p>Each generation:</p><ol><li>The current learner makes several mutated children.</li><li>Every child trains fresh networks for ${TRAIN_STEPS} steps on each benchmark task, and is scored on a few unseen points.</li><li>The best child replaces the parent if its score is higher.</li><li>Random search draws the same number of brand-new recipes and gets the same number of training runs.</li></ol>
      <p>For display only, each champion is also measured again on the benchmark tasks with fresh luck and many points (<b>retested</b>), and on the <b>held-out</b> tasks. The search never sees these. The drop from claimed to retested is luck. The drop from retested to held-out is a matter of which tasks were picked. With few points per task, most of the gap is luck. With many points but few tasks, what remains is mostly the choice of tasks.</p>
      <p><b>Diminishing returns.</b> Early changes fix large mistakes. Later ones hunt for a point or two, which is smaller than the noise in the test, so progress slows and then stops. Accuracy also has a ceiling, and the loop can only rearrange parts we gave it. It cannot invent a new optimiser.</p>
      <p><b>What this does not show.</b> This is real nested optimisation, but it is a toy. It is not evidence for or against runaway improvement in large AI systems. What does carry over is the discipline: hold tasks out, retest winners, and compare with a dumb baseline on equal compute.</p>`,
    maths: `<p>A recipe θ has mutation size σ. The mutation size changes first, then sets how far everything else moves:</p><p class="eq">σ′ = σ · exp(0.35 z₀)</p><p class="eq">lr′ = lr · exp(1.2 σ′ z₁), &nbsp; width′ = width · exp(0.7 σ′ z₂)</p><p>with each z drawn from a standard normal. The optimiser and activation are redrawn with probability min(½, 0.35 σ′).</p>
      <p>Why claims inflate: a measured score is true skill plus noise, s = μ + ε. Pick the best of <i>k</i> equally skilled children and the winner’s expected noise is not zero. For normal noise it is roughly</p><p class="eq">E[max ε] ≈ sd(ε) · √(2 ln k)</p>
      <p>a loose approximation for small k. The noise from scoring accuracy <i>p</i> on <i>m</i> tasks of <i>n</i> points is at least</p><p class="eq">√( p (1 − p) / (m n) )</p><p>One task with 10 points gives about 16 points of noise at p = 0.5. Eight tasks with 200 points give about 1. An old lucky score also stays in place for ever unless the champion is retested.</p>`,
  },
  code: `
import copy, torch

best, best_score = start, evaluate(start, benchmark)

for generation in range(60):
    children = [mutate(best) for _ in range(4)]      # sigma mutates first
    scores = [evaluate(c, benchmark) for c in children]
    best_score = evaluate(best, benchmark)           # re-test the champion
    i = max(range(4), key=scores.__getitem__)
    if scores[i] > best_score:
        best, best_score = children[i], scores[i]

def evaluate(recipe, tasks):                         # the inner loop
    accs = []
    for task in tasks:
        net = MLP(recipe.width, recipe.act)
        opt = recipe.optimizer(net.parameters(), lr=recipe.lr)
        for _ in range(40):
            loss = bce(net(task.x), task.y)
            opt.zero_grad(); loss.backward(); opt.step()
        accs.append(accuracy(net, task.x_test, task.y_test))
    return torch.tensor(accs).mean()

print(evaluate(best, held_out))                      # the only number to report`,
  experiments: [
    { id: 'gain', text: 'Improve held-out accuracy by 30 points with only one child per generation.' },
    { id: 'goodhart', text: 'Break it: make the claimed score at least 30 points higher than the held-out score.' },
    { id: 'honest', text: 'Make an honest claim: with champion re-testing on, reach 80% held-out and a claim within 5 points of it, after 10 generations or more.' },
    { id: 'plateau', text: 'Hit diminishing returns: with 8 children per generation, go 8 generations in a row with no child kept.' },
  ],
  mount({ stage, ui, achieve }) {
    const top = ui.panel(stage, 'Is it getting better, or just looking better?', { wide: true, note: 'The shaded gap is how much the claim overstates the truth.' });
    const tree = ui.panel(stage, 'Lineage', { wide: true, note: 'Each dot is a learner, placed by its claimed score. The heavy line is the line of descent. Point at a dot to read its recipe.' });
    const who = ui.panel(stage, 'The learning recipe');
    const truth = ui.panel(stage, 'Three scores for one learner', { note: 'Only the first is visible to the search.' });

    let g = ui.group('The test');
    const tasks = ui.slider({ key: 'tasks', label: 'Benchmark tasks', min: 1, max: 10, step: 1, value: 3, parent: g }, () => reset());
    const points = ui.slider({ key: 'points', label: 'Points scored per task', min: 10, max: 200, step: 10, value: 40, hint: 'Fewer points make a noisier score.', parent: g }, () => reset());
    const recheck = ui.toggle({ key: 'recheck', label: 'Re-test the champion every generation', value: false, parent: g }, () => reset());
    g = ui.group('The search');
    const kids = ui.slider({ key: 'children', label: 'Children per generation', min: 1, max: 8, step: 1, value: 4, parent: g }, () => reset());
    const adapt = ui.toggle({ key: 'adapt', label: 'Mutation size evolves too', value: true, parent: g }, () => reset());

    let S, seed = 1, seen = -1, pick = null, spots = [];
    const stats = ui.stats(top, ['generation', 'claimed', 'held-out', 'random held-out', 'runs each']);
    const doing = el('p', { class: 'note' });
    const chart = ui.canvas(top, { label: 'Claimed and held-out accuracy by generation, with random search for comparison', height: 230, draw(c, w, h) {
      const H = S.history, n = Math.max(10, H.length - 1), L = 40, R = w - 118, T = 8, B = h - 22, X = (i) => L + i / n * (R - L), Y = (v) => B - (v - 0.4) / 0.6 * (B - T);
      c.textBaseline = 'middle'; c.textAlign = 'right'; c.strokeStyle = color.get('line'); c.fillStyle = color.get('muted'); c.lineWidth = 1;
      for (const v of [.4, .6, .8, 1]) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.fillText(pct(v), L - 6, Y(v)); }
      c.fillText('generations', R, h - 6); if (!H.length) return;
      const path = (k) => H.forEach((p, i) => c.lineTo(X(i), Y(Math.max(.4, p[k]))));
      c.beginPath(); path('claim'); [...H].reverse().forEach((p, i) => c.lineTo(X(H.length - 1 - i), Y(Math.max(.4, p.held)))); c.globalAlpha = .16; c.fillStyle = color.get('pos'); c.fill(); c.globalAlpha = 1;
      const last = H.at(-1), ends = [['claim', 'claimed', color.get('pos'), [6, 4]], ['held', 'held-out', color.get('good'), []], ['random', 'random', color.cat(3), [2, 3]]].map(([k, t, col, dash]) => {
        c.beginPath(); path(k); c.strokeStyle = col; c.lineWidth = k === 'random' ? 1.8 : 2.6; c.lineJoin = 'round'; c.setLineDash(dash); c.stroke(); c.setLineDash([]);
        c.beginPath(); c.arc(X(H.length - 1), Y(Math.max(.4, last[k])), 3.5, 0, 7); c.fillStyle = col; c.fill(); return { t: `${t} ${pct(last[k])}`, col, y: Y(Math.max(.4, last[k])) };
      }).sort((a, b) => a.y - b.y);
      ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 15); }); const over = Math.max(0, ends[2].y - B); c.textAlign = 'left';
      for (const e of ends) { c.fillStyle = e.col; c.fillRect(R + 8, e.y - over - 4, 8, 8); c.fillStyle = color.get('ink'); c.fillText(e.t, R + 20, e.y - over); }
    } }); top.append(doing);
    const lineage = ui.canvas(tree, { label: 'Family tree of learners by generation and claimed score', height: 260, draw(c, w, h) {
      const n = Math.max(10, S.gen), L = 40, R = w - 12, T = 12, B = h - 14, X = (d) => L + d.gen / n * (R - L) + (d.kept ? 0 : ((d.id % 5) - 2) * 1.6), Y = (d) => B - (Math.max(.2, d.claim) - .2) / .8 * (B - T);
      c.textBaseline = 'middle'; c.textAlign = 'right'; c.strokeStyle = color.get('line'); c.fillStyle = color.get('muted'); c.lineWidth = 1;
      for (const v of [.2, .6, 1]) { const y = Y({ claim: v }); c.beginPath(); c.moveTo(L, y); c.lineTo(R, y); c.stroke(); c.fillText(pct(v), L - 6, y); }
      const line = new Set(); for (let d = S.self?.node; d; d = d.parent) line.add(d);
      for (const heavy of [false, true]) for (const d of S.nodes) if (d.parent && line.has(d) === heavy) { c.strokeStyle = color.get(heavy ? 'ink' : 'muted'); c.globalAlpha = heavy ? 1 : .35; c.lineWidth = heavy ? 3 : 1; c.beginPath(); c.moveTo(X(d.parent), Y(d.parent)); c.lineTo(X(d), Y(d)); c.stroke(); }
      c.globalAlpha = 1; spots = [];
      for (const d of S.nodes) { const on = line.has(d), x = X(d), y = Y(d); spots.push({ x, y, d }); c.beginPath(); c.arc(x, y, d === pick ? 7 : on ? 5 : 2.8, 0, 7); c.fillStyle = color.get(on ? 'ink' : 'panel'); c.fill(); c.strokeStyle = color.get(on ? 'ink' : 'muted'); c.lineWidth = 1.4; c.stroke(); }
    }, onPointer(e) { const near = e.type === 'leave' ? null : spots.reduce((a, s) => { const q = Math.hypot(s.x - e.x, s.y - e.y); return q < 18 && (!a || q < a.q) ? { q, d: s.d } : a; }, null); if ((near?.d ?? null) !== pick) { pick = near?.d ?? null; recipe(); lineage.redraw(); } } });
    const table = el('div'), bars = ui.canvas(truth, { label: 'Claimed, retested and held-out scores as bars', height: 150, draw(c, w, h) {
      const s = S.self ?? {}, rows = [['claimed', s.claim, 'pos'], ['retested', s.retest, 'ink'], ['held-out', s.held, 'good']]; c.textBaseline = 'middle';
      rows.forEach(([t, v, col], i) => { const y = 10 + i * h / 3; c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.fillText(t, 0, y + 14); c.fillStyle = color.get('line'); c.fillRect(74, y, w - 122, 28); c.fillStyle = color.get(col); c.fillRect(74, y, (w - 122) * (v ?? 0), 28); c.fillStyle = color.get('ink'); c.textAlign = 'right'; c.fillText(pct(v), w, y + 14); });
    } });
    const verdict = el('p', { class: 'note', style: 'margin-top:10px' }); truth.append(verdict); who.append(table);

    function recipe() {
      const cur = pick?.g ?? S.self?.g ?? START, name = pick ? `Generation ${pick.gen}${pick.kept ? '' : ', rejected'}` : 'Now', rnd = S.random?.g ?? START;
      const rows = [['Learning rate', (x) => fmt(x.lr, 2)], ['Optimiser', (x) => x.opt], ['Width', (x) => String(Math.round(x.width))], ['Activation', (x) => x.act], ['Mutation size', (x) => (x.sigma == null ? 'none' : fmt(x.sigma, 2))]];
      const td = 'padding:5px 12px 5px 0;border-top:1px solid var(--line);text-align:left';
      table.replaceChildren(el('table', { style: 'border-collapse:collapse;width:100%;font-size:14px;margin-top:8px' }, el('thead', {}, el('tr', {}, ['', 'Start', name, 'Random'].map((t) => el('th', { style: td.replace('border-top:1px solid var(--line);', '') }, t)))), el('tbody', {}, rows.map(([t, f]) => el('tr', {}, el('th', { scope: 'row', style: `${td};font-weight:400;color:var(--muted)` }, t), [START, cur, rnd].map((x) => el('td', { class: 'mono', style: td }, f(x))))))));
    }
    function reset() { S = new Search({ tasks: tasks.value, points: points.value, children: kids.value, adapt: adapt.value, recheck: recheck.value }, seed); seen = -1; pick = null; frame(); }
    function frame() {
      doing.textContent = `Now ${S.doing}.`; const H = S.history;
      if (S.nodes.length !== frame.nodes || S !== frame.S) { frame.nodes = S.nodes.length; frame.S = S; lineage.redraw(); }
      if (H.length === seen) return; seen = H.length; recipe(); chart.redraw(); bars.redraw(); lineage.redraw();
      if (!H.length) { stats.set({ generation: '0', claimed: '–', 'held-out': '–', 'random held-out': '–', 'runs each': '0' }); verdict.textContent = ''; return; }
      const a = H.at(-1), gap = a.claim - a.held, luck = Math.round((a.claim - a.retest) * 100), quiet = H.length > 8 && H.slice(-8).every((x) => !x.kept);
      stats.set({ generation: String(a.gen), claimed: pct(a.claim), 'held-out': pct(a.held), 'random held-out': pct(a.random), 'runs each': String(a.runs) });
      verdict.textContent = `${luck > 0 ? `${luck} points of the claim were luck.` : 'The claim holds up when retested.'}${quiet ? ' No child has been kept for 8 generations or more.' : ''}`;
      if (S.cfg.children === 1 && a.held - H[0].held >= 0.3) achieve('gain');
      if (gap >= 0.3) achieve('goodhart');
      if (S.cfg.recheck && a.gen >= 10 && a.held >= 0.8 && Math.abs(gap) <= 0.05) achieve('honest');
      if (quiet && S.cfg.children === 8) achieve('plateau');
    }
    reset();
    const t = ui.trainer({ step: () => { S.step(); }, stepsPerFrame: 4, parent: ui.group('Run'), restart: () => { seed++; reset(); }, onFrame() { frame(); if (S.history.length > LIMIT) t.pause(); } });
  },
};
