import { Embedding, Optimizer, bceLogits, matmul, reshape, rng } from '../core/engine.js';

// ---------- a small made-up world, so that we know what the right answers are ----------
export const GROUPS = {
  people: ['king', 'queen', 'prince', 'princess', 'man', 'woman', 'boy', 'girl'],
  animals: ['dog', 'cat', 'horse', 'cow', 'sheep', 'rabbit'],
  food: ['bread', 'cheese', 'apple', 'cake', 'soup', 'rice'],
  cities: ['paris', 'rome', 'tokyo', 'cairo'],
  countries: ['france', 'italy', 'japan', 'egypt'],
  actions: ['eats', 'cooks', 'bakes', 'chases', 'feeds', 'visits', 'rules'],
};
export const groupNames = Object.keys(GROUPS);
export const PLOTTED = groupNames.flatMap((g) => GROUPS[g]);
export const groupOf = (w) => groupNames.findIndex((g) => GROUPS[g].includes(w));
const STOP = new Set(['the', 'a', 'in', 'is', 'of', 'and', 'his', 'her']);

/** One sentence from the grammar, as a string. */
export function sentence(r) {
  const P = GROUPS.people, i = r.int(8), who = P[i], female = i % 2, royal = i < 4, young = i % 4 > 1;
  const c = r.int(4), animal = r.pick(GROUPS.animals), food = r.pick(GROUPS.food);
  return r.pick([
    () => `the ${who} wears a ${female ? 'dress' : 'beard'} and ${female ? 'she' : 'he'} smiles`,
    () => `${female ? 'she' : 'he'} is the ${who} ${female ? 'lady' : 'sir'}`,
    () => `the ${who} ${royal ? r.pick(['rules the palace', 'wears a crown', 'rules the throne']) : r.pick(['walks in the street', 'works in the village', 'walks in the village'])}`,
    () => `the ${young ? 'young' : 'old'} ${who} ${young ? 'plays in the school' : 'sits in the chair'}`,
    () => `the ${who} ${r.pick(['eats', 'cooks', 'bakes'])} the ${food}`,
    () => `the ${r.pick(['fresh', 'tasty', 'warm'])} ${food} is on the ${r.pick(['plate', 'table'])}`,
    () => `the ${animal} ${r.pick(['chases', 'feeds'])} the ${r.pick(GROUPS.animals)} in the ${r.pick(['field', 'farm'])}`,
    () => `the ${r.pick(['furry', 'hungry'])} ${animal} sleeps in the ${r.pick(['field', 'farm'])}`,
    () => `the ${who} visits ${GROUPS.cities[c]}`,
    () => `${GROUPS.cities[c]} is a ${r.pick(['busy', 'crowded'])} city of ${r.pick(ADJ[c])} ${r.pick(['museums', 'trains'])}`,
    () => `${GROUPS.countries[c]} is a ${r.pick(['large', 'proud'])} country of ${r.pick(ADJ[c])} ${r.pick(['mountains', 'rivers'])}`,
  ])();
}
const ADJ = [['french', 'parisian'], ['italian', 'roman'], ['japanese', 'eastern'], ['egyptian', 'desert']];

/** Returns { text, vocab, index, sents } where sents hold word ids with very common words removed. */
export function makeCorpus(n = 5000, seed = 3) {
  const r = rng(seed), text = Array.from({ length: n }, () => sentence(r)), vocab = [], index = new Map();
  const id = (w) => { if (!index.has(w)) { index.set(w, vocab.length); vocab.push(w); } return index.get(w); };
  PLOTTED.forEach(id);
  const sents = text.map((s) => s.split(' ').filter((w) => !STOP.has(w) && w !== 'on').map(id));
  return { text, vocab, index, sents };
}
/** Every (centre, context) pair at most `win` words apart, as flat ids. */
export function makePairs(sents, win) {
  const out = [];
  for (const s of sents) for (let i = 0; i < s.length; i++) for (let j = Math.max(0, i - win); j <= Math.min(s.length - 1, i + win); j++) if (i !== j) out.push(s[i], s[j]);
  return Int32Array.from(out);
}

export class SkipGram {
  constructor(corpus, { dim = 16, win = 3, neg = 5, lr = 0.02, seed = 1 } = {}) {
    Object.assign(this, { corpus, dim, neg, win }); this.r = rng(seed);
    const n = corpus.vocab.length;
    this.pairs = makePairs(corpus.sents, win);
    this.centre = new Embedding(n, dim, this.r, 0.5 / Math.sqrt(dim)); this.context = new Embedding(n, dim, this.r, 0.5 / Math.sqrt(dim));
    // Wrong words are drawn by frequency^0.75, as in word2vec.
    const f = new Float32Array(n); corpus.sents.forEach((s) => s.forEach((w) => f[w]++));
    this.noise = []; f.forEach((c, w) => { for (let k = 0; k < Math.ceil(c ** 0.75 / 4); k++) this.noise.push(w); });
    this.opt = new Optimizer([this.centre.w, this.context.w], { lr });
  }
  /** One step on `B` true pairs, each with `neg` random wrong partners. */
  step(B = 128) {
    const a = [], b = [], y = [];
    for (let i = 0; i < B; i++) {
      const p = this.r.int(this.pairs.length / 2) * 2, c = this.pairs[p];
      a.push(c); b.push(this.pairs[p + 1]); y.push(1);
      for (let k = 0; k < this.neg; k++) { a.push(c); b.push(this.r.pick(this.noise)); y.push(0); }
    }
    const u = reshape(this.centre.f(a), [a.length, 1, this.dim]), v = reshape(this.context.f(b), [a.length, this.dim, 1]);
    const loss = bceLogits(matmul(u, v), y); loss.backward(); this.opt.step();
    return loss.item();
  }
  vec(w) { const i = this.corpus.index.get(w) * this.dim; return this.centre.w.data.subarray(i, i + this.dim); }
}

export function cosine(a, b) { let s = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; x += a[i] ** 2; y += b[i] ** 2; } return s / (Math.sqrt(x * y) || 1); }
const unit = (v) => { const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1; return Array.from(v, (x) => x / n); };
/** Closest of the plotted words to vector v: [{ w, s }], best first. */
export const nearest = (m, v, skip = [], n = 5) => PLOTTED.filter((w) => !skip.includes(w)).map((w) => ({ w, s: cosine(v, m.vec(w)) })).sort((p, q) => q.s - p.s).slice(0, n);
/** a − b + c on unit-length vectors. The three input words cannot be answers (the usual convention). */
export function analogy(m, a, b, c, n = 5) { const [x, y, z] = [a, b, c].map((w) => unit(m.vec(w))), v = x.map((p, i) => p - y[i] + z[i]); return { v, top: nearest(m, v, [a, b, c], n) }; }
/** Share of each word's 3 nearest neighbours that belong to its own group. */
export function purity(m) { let s = 0; for (const w of PLOTTED) for (const q of nearest(m, m.vec(w), [w], 3)) s += groupOf(q.w) === groupOf(w); return s / PLOTTED.length / 3; }

/** Two main directions of the rows, by power iteration. Pass the last answer as `prev` to keep the map from flipping. */
export function pca(rows, prev, iters = 12) {
  const d = rows[0].length, mean = Array(d).fill(0); rows.forEach((v) => v.forEach((x, i) => { mean[i] += x / rows.length; }));
  const X = rows.map((v) => Array.from(v, (x, i) => x - mean[i])), dirs = [];
  let total = 0; X.forEach((v) => v.forEach((x) => { total += x * x; }));
  let kept = 0;
  for (let k = 0; k < Math.min(2, d); k++) {
    let u = prev?.[k]?.length === d ? prev[k] : unit(Array.from({ length: d }, (_, i) => Math.sin(i * 1.7 + k * 2 + 1)));
    for (let t = 0; t < iters; t++) {
      const nxt = Array(d).fill(0);
      for (const v of X) { let s = 0; for (let i = 0; i < d; i++) s += v[i] * u[i]; for (let i = 0; i < d; i++) nxt[i] += s * v[i]; }
      for (const q of dirs) { let s = 0; for (let i = 0; i < d; i++) s += nxt[i] * q[i]; for (let i = 0; i < d; i++) nxt[i] -= s * q[i]; }
      u = unit(nxt);
    }
    dirs.push(u);
  }
  const project = (v) => dirs.map((u) => u.reduce((s, x, i) => s + x * (v[i] - mean[i]), 0));
  const pts = rows.map(project); pts.forEach((p) => p.forEach((x) => { kept += x * x; }));
  return { pts, dirs, project, kept: total ? kept / total : 0 };
}

// Pairs with the same relationship, so we can say what an analogy should have answered.
const RELATIONS = [
  [['king', 'queen'], ['prince', 'princess'], ['man', 'woman'], ['boy', 'girl']],
  [['man', 'king'], ['woman', 'queen'], ['boy', 'prince'], ['girl', 'princess']],
  [['king', 'prince'], ['queen', 'princess'], ['man', 'boy'], ['woman', 'girl']],
  GROUPS.cities.map((c, i) => [c, GROUPS.countries[i]]),
];
/** The answer a person would give to a − b + c, or null if there is no agreed one. */
export function expected(a, b, c) {
  for (const rel of RELATIONS) for (const [from, to] of [[0, 1], [1, 0]]) {
    if (a !== b && a !== c && rel.some((p) => p[from] === b && p[to] === a)) { const hit = rel.find((p) => p[from] === c); if (hit) return hit[to]; }
  }
  return null;
}

export default {
  id: 'embeddings',
  tagline: 'Nobody tells the model what a word means. It only sees which words keep each other company.',
  depths: {
    intuition: `<p>Every word starts as a random list of numbers, so the map starts as a jumble. The model then reads sentences and plays one game: given a word, which words were near it, and which were picked at random?</p>
      <p>To win, it must give similar numbers to words that appear in similar places. <i>Bread</i> and <i>soup</i> are both cooked, eaten and put on tables, so they drift together. That is why clusters form without anyone naming the groups. The colours are ours; the model never sees them.</p>
      <p>Directions can carry meaning too. If going from <i>man</i> to <i>king</i> is roughly the same step as from <i>woman</i> to <i>queen</i>, you can do sums with words.</p>
      <p><b>Keep in mind:</b> the text here is generated from a small set of sentence patterns, which makes the structure unusually clean. Vectors trained on real text are messier, and analogies fail more often than famous examples suggest.</p>`,
    mechanics: `<p>This is <b>skip-gram with negative sampling</b>, the best-known form of word2vec.</p>
      <ol><li>Pick a word and a neighbour from within the window. Very common words such as “the” are removed first, so they do not count towards the distance.</li>
      <li>Pick a few random words as wrong answers, the <b>negatives</b>.</li>
      <li>Raise the match between the word and its real neighbour. Lower it for the negatives.</li></ol>
      <p>Each word has two vectors: one for when it is the centre word and one for when it is the neighbour. The map uses the centre vectors.</p>
      <p>The vectors have more than two dimensions, so the map is a shadow. Every vector is scaled to length 1, PCA finds the two directions in which the words differ most, and each axis is stretched to fill the panel. Two words can look close on the map yet be far apart in full. The neighbour list uses every dimension, so trust it over the map.</p>
      <p>In a language model the embedding table is the first layer, and it is trained along with everything else.</p>`,
    maths: `<p>For centre word <i>w</i>, true neighbour <i>c</i> and random words <i>n</i><sub>1…k</sub>, minimise</p>
      <p class="eq">L = −log σ(u<sub>w</sub> · v<sub>c</sub>) − Σ log σ(−u<sub>w</sub> · v<sub>n</sub>)</p>
      <p>Negatives are drawn in proportion to count<sup>0.75</sup>, which gives rarer words a slightly bigger share. The loss plotted here is the average over true and random pairs.</p>
      <p>Closeness is the cosine of the angle between two vectors, from −1 to 1:</p><p class="eq">cos(a, b) = a · b / (|a| |b|)</p>
      <p>An analogy scales the three vectors to length 1, computes</p><p class="eq">x = a − b + c</p><p>and ranks the words by cos(x, word). By convention the three input words are not allowed as answers. Without that rule the answer is often just one of the inputs.</p>`,
  },
  code: `
import torch, torch.nn as nn, torch.nn.functional as F

centre, context = nn.Embedding(V, 16), nn.Embedding(V, 16)
opt = torch.optim.Adam([*centre.parameters(), *context.parameters()], lr=0.01)

for word, neighbour in pairs:                      # batches of ids, shape [B]
    random = torch.multinomial(noise, len(word) * 5, True).view(-1, 5)
    others = torch.cat([neighbour[:, None], random], 1)       # [B, 6]
    score = (centre(word)[:, None] * context(others)).sum(-1)
    truth = torch.zeros_like(score); truth[:, 0] = 1
    loss = F.binary_cross_entropy_with_logits(score, truth)
    opt.zero_grad(); loss.backward(); opt.step()

E = F.normalize(centre.weight, dim=-1)
x = E[king] - E[man] + E[woman]
print((E @ x).topk(5))`,
  experiments: [
    { id: 'capital', text: 'Make a city and country analogy work, such as <i>paris</i> − <i>france</i> + <i>japan</i>.' },
    { id: 'squeeze', text: 'Use only 2 dimensions and still get 70% of neighbours in the right group.' },
    { id: 'wrong', text: 'Catch it out: after 500 steps, pick an analogy with a clear answer that the model gets wrong. Fewer dimensions help.' },
    { id: 'break', text: 'Break it: raise the learning rate until it keeps the neighbour score under 60% after 500 steps.' },
  ],
  mount({ stage, ui, achieve }) {
    const { color, el } = ui, corpus = makeCorpus();
    const map = ui.panel(stage, 'Map of words', { wide: true, note: 'Close together means used in similar sentences. Pick a word to inspect it.' });
    const near = ui.panel(stage, 'Nearest neighbours', { note: 'Cosine similarity, using every dimension.' });
    const sums = ui.panel(stage, 'Word arithmetic', { note: 'Computed from the vectors as they are now.' });
    const text = ui.panel(stage, 'What it reads', { note: `A few of ${corpus.text.length.toLocaleString('en')} sentences, generated from patterns for this lab.` });
    const perf = ui.panel(stage, 'Performance');

    let g = ui.group('Explore');
    const word = ui.select({ key: 'word', label: 'Inspect word', options: PLOTTED, value: 'king', parent: g }, () => { showText(); redraw(); });
    g = ui.group('Word arithmetic');
    const A = ui.select({ key: 'a', label: 'Start with', options: PLOTTED, value: 'king', parent: g }, () => redraw());
    const B = ui.select({ key: 'b', label: 'Take away', options: PLOTTED, value: 'man', parent: g }, () => redraw());
    const C = ui.select({ key: 'c', label: 'Add', options: PLOTTED, value: 'woman', parent: g }, () => redraw());
    g = ui.group('Training');
    const dim = ui.slider({ key: 'dim', label: 'Dimensions', min: 2, max: 32, step: 1, value: 16, parent: g }, () => reset());
    const win = ui.slider({ key: 'window', label: 'Window', min: 1, max: 5, step: 1, value: 3, hint: 'How many words away still counts as a neighbour.', parent: g }, () => reset());
    const neg = ui.slider({ key: 'neg', label: 'Random words per pair', min: 1, max: 10, step: 1, value: 5, parent: g }, (v) => { model.neg = v; });
    const lr = ui.slider({ key: 'lr', label: 'Learning rate', min: 0.001, max: 1, log: true, value: 0.01, parent: g }, (v) => { model.opt.lr = v; });

    let model, view, spots = [], seed = 1, result, score = 0, steps = 0;
    const hue = (w) => { const i = groupOf(w); return i < 6 ? color.cat(i) : color.get('muted'); };
    const key = el('div', { style: 'display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;margin-bottom:8px' });
    const dots = groupNames.map((n, i) => { const d = el('span', { style: 'display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px' }); key.append(el('span', {}, d, n)); return [d, GROUPS[n][0], i]; });
    map.append(key);
    const mapCv = ui.canvas(map, { label: 'Two-dimensional map of the word vectors', height: (w) => Math.max(330, Math.min(w * 0.62, 470)), draw: drawMap, onPointer(e) {
      if (e.type !== 'down') return;
      const s = spots.map((p) => [Math.hypot(p.x - e.x, p.y - e.y), p.w]).sort((a, b) => a[0] - b[0])[0]; if (s && s[0] < 40) word.set(s[1]);
    } });
    const nearCv = ui.canvas(near, { label: 'Bars showing the five words closest to the selected word', height: 160, draw: (c, w) => bars(c, w, nearest(model, model.vec(word.value), [word.value], 5)) });
    const equation = el('p', { class: 'mono', style: 'font-size:14px;margin-bottom:6px' }), verdict = el('p', { style: 'font-size:14.5px;margin-top:8px;min-height:3em', 'aria-live': 'off' });
    sums.append(equation);
    const sumCv = ui.canvas(sums, { label: 'Bars showing the best answers to the word sum', height: 160, draw: (c, w) => bars(c, w, result.top) });
    sums.append(verdict);
    const list = el('ul', { style: 'margin:0;padding-left:18px;font-size:14.5px' }); text.append(list);
    const stats = ui.stats(perf, ['loss', 'neighbours in same group']);
    const chart = ui.chart(perf, { label: 'Loss and share of neighbours in the same group', series: [{ name: 'loss', color: 'ink' }, { name: 'same group', color: 'good' }], min: 0, max: 1 });

    function bars(c, w, rows) {
      c.textBaseline = 'middle'; c.font = '13px ui-monospace, Menlo, Consolas, monospace';
      rows.forEach(({ w: name, s }, i) => {
        const y = i * 32 + 16, L = 82, R = w - 48;
        c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.fillText(name, 0, y);
        c.fillStyle = color.get('line'); c.fillRect(L, y - 7, R - L, 14); c.fillStyle = hue(name); c.fillRect(L, y - 7, Math.max(0, s) * (R - L), 14);
        c.fillStyle = color.get('ink'); c.textAlign = 'right'; c.fillText(s.toFixed(2).replace('-', '−'), w, y);
      });
    }
    function drawMap(c, w, h) {
      dots.forEach(([d, name]) => { d.style.background = hue(name); });
      const rows = PLOTTED.map((x) => unit(model.vec(x))); view = pca(rows, view?.dirs);
      const target = view.project(result.v), all = [...view.pts, target], px = w < 500 ? 34 : 50;
      const lim = [0, 1].map((k) => Math.max(1e-6, ...all.map((p) => Math.abs(p[k] ?? 0))));
      const at = (p) => ({ x: w / 2 + (p[0] / lim[0]) * (w / 2 - px), y: h / 2 - ((p[1] ?? 0) / lim[1]) * (h / 2 - 20) });
      spots = PLOTTED.map((name, i) => ({ w: name, ...at(view.pts[i]) }));
      const of = (n) => spots.find((s) => s.w === n), t = at(target);
      // The sum drawn as a step: b → a, then the same step from c.
      c.strokeStyle = color.get('ink'); c.lineWidth = 1.5;
      for (const [p, q] of [[of(B.value), of(A.value)], [of(C.value), t]]) arrow(c, p, q);
      c.beginPath(); c.moveTo(t.x, t.y - 7); c.lineTo(t.x + 7, t.y); c.lineTo(t.x, t.y + 7); c.lineTo(t.x - 7, t.y); c.closePath(); c.fillStyle = color.get('panel'); c.fill(); c.stroke();
      const used = [...spots, t].map((s) => ({ x: s.x - 5, y: s.y - 5, w: 7, h: 10 })), first = [word.value, A.value, B.value, C.value, result.top[0].w];
      for (const s of spots) { c.beginPath(); c.arc(s.x, s.y, s.w === word.value ? 7 : 4.5, 0, 7); c.fillStyle = hue(s.w); c.fill(); if (s.w === word.value) { c.strokeStyle = color.get('ink'); c.lineWidth = 2; c.stroke(); } }
      c.textBaseline = 'middle'; c.textAlign = 'left';
      // Label what fits, important words first; a crowded word can still be found by clicking its dot.
      for (const s of [...spots].sort((a, b) => first.includes(b.w) - first.includes(a.w))) {
        const big = first.includes(s.w); c.font = `${big ? 'bold ' : ''}13px ui-monospace, Menlo, Consolas, monospace`;
        const tw = c.measureText(s.w).width;
        for (const [dx, dy] of [[9, 0], [-9 - tw, 0], [-tw / 2, -14], [-tw / 2, 14], [9, 12], [9, -12]]) {
          const b = { x: s.x + dx, y: s.y + dy - 7, w: tw, h: 14 };
          if (b.x < 0 || b.x + tw > w || b.y < 0 || b.y + 14 > h || used.some((u) => b.x < u.x + u.w + 3 && u.x < b.x + b.w + 3 && b.y < u.y + u.h && u.y < b.y + b.h)) continue;
          used.push(b); c.lineWidth = 3; c.strokeStyle = color.get('panel'); c.strokeText(s.w, b.x, s.y + dy); c.fillStyle = color.get('ink'); c.fillText(s.w, b.x, s.y + dy); break;
        }
      }
    }
    function arrow(c, p, q) {
      const a = Math.atan2(q.y - p.y, q.x - p.x), d = Math.hypot(q.x - p.x, q.y - p.y); if (d < 16) return;
      const x = q.x - 9 * Math.cos(a), y = q.y - 9 * Math.sin(a);
      c.setLineDash([5, 4]); c.beginPath(); c.moveTo(p.x, p.y); c.lineTo(x, y); c.stroke(); c.setLineDash([]);
      c.beginPath(); for (const k of [-0.45, 0.45]) { c.moveTo(x, y); c.lineTo(x - 9 * Math.cos(a + k), y - 9 * Math.sin(a + k)); } c.stroke();
    }
    function showText() {
      const w = word.value, hits = corpus.text.filter((s) => s.split(' ').includes(w)).filter((s, i, all) => all.indexOf(s) === i).slice(0, 5);
      list.replaceChildren(...hits.map((s) => el('li', {}, s.split(' ').flatMap((x, i) => [i ? ' ' : '', x === w ? el('b', {}, x) : x]))));
    }
    function redraw() {
      const [a, b, c] = [A.value, B.value, C.value], want = expected(a, b, c); result = analogy(model, a, b, c);
      const got = result.top[0].w; equation.textContent = `${a} − ${b} + ${c} ≈ ${got}`;
      verdict.textContent = want ? (got === want ? `✓ Correct: “${want}” comes first.` : `✗ Wrong for now: we hoped for “${want}”, and it put “${got}” first.`) : 'There is no agreed right answer to this one. Is the result sensible?';
      if (steps && want === got && GROUPS.cities.concat(GROUPS.countries).includes(want)) achieve('capital');
      const untouched = a === 'king' && b === 'man' && c === 'woman' && dim.value === 16; // the opening sum can slip for a moment by itself
      if (steps >= 500 && want && want !== got && !untouched) achieve('wrong');
      mapCv.redraw(); nearCv.redraw(); sumCv.redraw();
    }
    function reset() {
      model = new SkipGram(corpus, { dim: dim.value, win: win.value, neg: neg.value, lr: lr.value, seed }); view = null; steps = 0; score = purity(model);
      stats.set({ loss: '–', 'neighbours in same group': `${Math.round(score * 100)}%` }); chart.clear(); redraw();
    }
    let loss = 0;
    reset(); showText();
    ui.trainer({ parent: g, stepsPerFrame: 1, restart() { seed++; reset(); }, step() {
      loss = model.step(64); steps++;
      if (steps % 10 === 0) score = purity(model);
      chart.push({ loss, 'same group': score }); return loss;
    }, onFrame() {
      stats.set({ loss, 'neighbours in same group': `${Math.round(score * 100)}%` }); redraw();
      if (dim.value === 2 && score >= 0.7) achieve('squeeze');
      if (steps >= 500 && score < 0.6 && lr.value > 0.1) achieve('break');
    } });
  },
};
