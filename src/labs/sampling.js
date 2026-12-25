import { rng } from '../core/engine.js';
import { color } from '../core/ui.js';

// ---------- the filters: temperature, then top-k, then top-p, then min-p ----------
/**
 * scores: logits. Returns per token: { p: after temperature, q: final probability, cut: null|'top-k'|'top-p'|'min-p' }.
 * Temperature 0 means greedy: all probability on the top token.
 */
export function shape(scores, { temperature = 1, topK = 0, topP = 1, minP = 0 } = {}) {
  const n = scores.length, order = [...scores.keys()].sort((a, b) => scores[b] - scores[a] || a - b), mx = scores[order[0]];
  const p = new Array(n).fill(0);
  if (temperature <= 0) p[order[0]] = 1;
  else { let s = 0; for (let i = 0; i < n; i++) s += p[i] = Math.exp((scores[i] - mx) / temperature); for (let i = 0; i < n; i++) p[i] /= s; }
  const cut = new Array(n).fill(null);
  if (topK > 0) order.slice(topK).forEach((i) => { cut[i] = 'top-k'; });
  const renorm = () => { const s = p.reduce((a, v, i) => a + (cut[i] ? 0 : v), 0); return p.map((v, i) => (cut[i] ? 0 : v / s)); };
  let q = renorm();
  if (topP < 1) { let c = 0; for (const i of order) { if (cut[i]) continue; if (c >= topP - 1e-9 && c > 0) cut[i] = 'top-p'; else c += q[i]; } q = renorm(); }
  if (minP > 0) { const top = q[order[0]]; for (const i of order) if (!cut[i] && q[i] < minP * top) cut[i] = 'min-p'; q = renorm(); }
  return { p, q, cut, order };
}
export const entropy = (q) => q.reduce((h, v) => (v > 0 ? h - v * Math.log2(v) : h), 0);
export function draw(q, r) { let u = r(); for (let i = 0; i < q.length; i++) if ((u -= q[i]) < 0) return i; return q.reduce((b, v, i) => (v > q[b] ? i : b), 0); }

// ---------- a real word-level n-gram model, trained here ----------
export const TEXT = `The river runs past the old mill and under the stone bridge. In the spring the river is high and the water is brown. In the summer the river is low and the water is clear, and the children swim under the bridge.
The old man sits by the river in the morning. He watches the water and he watches the birds. The birds sit on the bridge and the birds sit on the old mill. In the evening the old man walks home past the mill and over the bridge.
The girl asks the old man about the river. Where does the water go? The water goes to the sea, he says. Where does the water come from? The water comes from the hills, he says. The girl looks at the water and she looks at the hills. Then the river is a road, she says. The old man smiles. The river is a road, he says, and the water is always walking home.
In the winter the river is slow and the hills are white. The girl walks over the bridge in the morning. The birds are quiet and the old mill is cold. The old man is not by the river. The girl sits by the water and she watches the hills. In the spring the birds come home, she says. In the spring the old man comes home.
In the spring the river is high and the water is brown. The old man walks past the mill in the morning. He sits by the girl and he watches the water. The road is long, he says. The girl smiles. The road is long, she says, and the river is always walking home.`;
export const words = (t) => t.match(/[\p{L}’']+|[.,?!]/gu) ?? [];

export class NGram {
  /** Counts what follows every context of 0, 1 and 2 words. */
  constructor(text) {
    const ws = words(text); this.vocab = [...new Set(ws)]; this.id = new Map(this.vocab.map((w, i) => [w, i]));
    this.counts = new Map(); this.ids = ws.map((w) => this.id.get(w));
    this.ids.forEach((w, i) => { for (let k = 0; k <= 2 && k <= i; k++) { const key = this.ids.slice(i - k, i).join(' '); let c = this.counts.get(key); if (!c) this.counts.set(key, c = new Map()); c.set(w, (c.get(w) ?? 0) + 1); } });
  }
  /** Interpolated probabilities: trust the longest context most, and always leave a little for every word. */
  probs(context) {
    const n = this.vocab.length; let p = new Array(n).fill(1 / n);
    for (let k = 0; k <= 2 && k <= context.length; k++) {
      const c = this.counts.get(context.slice(context.length - k).join(' ')); if (!c) break;
      let total = 0; for (const v of c.values()) total += v;
      const own = total / (total + (k ? 1.5 : 20)); // more evidence, more trust
      p = p.map((v, i) => (1 - own) * v + own * (c.get(i) ?? 0) / total);
    }
    return p;
  }
  logits(context) { return this.probs(context).map(Math.log); }
}
export const join = (ws) => ws.reduce((s, w) => (/^[.,?!]$/.test(w) ? s + w : s ? `${s} ${w}` : w), '');

/** Has the last run of n words been written before? */
export function repeats(ids, n = 8) { for (let i = 0; i + n < ids.length; i++) { let k = 0; while (k < n && ids[i + k] === ids[ids.length - n + k]) k++; if (k === n) return true; } return false; }

const SHOWN = 16;
export default {
  id: 'sampling',
  tagline: 'A language model never picks a word. It gives odds, and you choose how to roll the dice.',
  depths: {
    intuition: `<p>The bars are a real model’s odds for the next word. It learned them by counting, in a 300-word story, which words follow which. The model stays fixed in this lab. All you change is how one word is chosen from its odds.</p>
      <p><b>Temperature</b> reshapes the odds. Low makes the favourite win almost always, so the text is safe and repetitive. High flattens them, so long shots come up and the text falls apart.</p>
      <p><b>Top-k</b>, <b>top-p</b> and <b>min-p</b> remove long shots altogether, so you can be adventurous among sensible words without ever picking a silly one.</p>`,
    mechanics: `<p>The filters run in this order, and each works on what the one before it left:</p>
      <ol><li><b>Temperature</b> divides the scores by T, then softmax turns them into probabilities.</li><li><b>Top-k</b> keeps the k likeliest words.</li><li><b>Top-p</b> (nucleus) keeps the smallest set of likeliest words whose probabilities reach p. The set grows when the model is unsure and shrinks when it is confident.</li><li><b>Min-p</b> keeps words at least that fraction as likely as the favourite.</li><li>What is left is rescaled to add up to 1, and one word is drawn.</li></ol>
      <p>Libraries differ in the order they apply these, so the same settings can behave differently elsewhere. Temperature 0 is treated as “always take the favourite” (greedy), because dividing by zero is undefined.</p>
      <p>The model mixes counts for the last two words, the last word and no context. A large language model produces its odds very differently, but sampling from them is the same.</p>`,
    maths: `<p>With scores z and temperature T:</p><p class="eq">p<sub>i</sub> = e<sup>z<sub>i</sub>/T</sup> / Σ<sub>j</sub> e<sup>z<sub>j</sub>/T</sup></p>
      <p>so the odds between two words are raised to the power 1/T: p<sub>i</sub>/p<sub>j</sub> = (e<sup>z<sub>i</sub>−z<sub>j</sub></sup>)<sup>1/T</sup>. As T → 0 the top word takes everything. As T → ∞ all words become equal.</p>
      <p>Entropy measures how open the choice is, in bits:</p><p class="eq">H = −Σ q<sub>i</sub> log₂ q<sub>i</sub></p><p>and 2<sup>H</sup> is the effective number of choices: the size of a fair die that would be equally unpredictable.</p>
      <p>After N draws, the observed share of a word is typically off by √(q(1 − q)/N), so four times the samples halves the error.</p>`,
  },
  code: `
import torch

def next_token(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    if temperature == 0:
        return logits.argmax()
    probs = (logits / temperature).softmax(-1)
    probs, ids = probs.sort(descending=True)

    if top_k:
        probs[top_k:] = 0
        probs /= probs.sum()
    if top_p < 1:
        before = probs.cumsum(-1) - probs      # total ahead of each token
        probs[before >= top_p] = 0
        probs /= probs.sum()
    if min_p:
        probs[probs < min_p * probs[0]] = 0
        probs /= probs.sum()

    return ids[torch.multinomial(probs, 1)]`,
  experiments: [
    { id: 'loop', text: 'Get stuck: at temperature 0, generate until the same eight words come round again.' },
    { id: 'match', text: 'Draw at least 1,000 samples and get every bar within 3 points of its probability.' },
    { id: 'adapt', text: 'With top-p at 0.8 or less and top-k off, find one place in the text that keeps 1 word and another that keeps 6 or more.' },
    { id: 'break', text: 'Break it: with no filters on, raise the temperature until there are more than 30 effective choices.' },
  ],
  mount({ stage, ui, achieve }) {
    const el = ui.el, lm = new NGram(TEXT), r = rng(11);
    const bars = ui.panel(stage, 'Odds for the next word', { wide: true });
    const where = el('p', { class: 'note' }); bars.append(where);
    const stats = ui.stats(bars, ['still in play', 'entropy', 'effective choices', 'samples']);
    const story = ui.panel(stage, 'Generated text', { wide: true, note: 'Select any word to see the odds at that point.' });

    let g = ui.group('Step 1: reshape');
    const T = ui.slider({ key: 't', label: 'Temperature', min: 0, max: 3, step: 0.05, value: 1, format: (v) => (v ? v.toFixed(2) : '0 (greedy)'), parent: g }, changed);
    g = ui.group('Steps 2 to 4: cut');
    const K = ui.slider({ key: 'k', label: 'Top-k', min: 0, max: 40, step: 1, value: 0, format: (v) => (v ? String(v) : 'off'), parent: g }, changed);
    const P = ui.slider({ key: 'p', label: 'Top-p', min: 0.05, max: 1, step: 0.05, value: 0.85, format: (v) => (v < 1 ? v.toFixed(2) : 'off'), parent: g }, changed);
    const M = ui.slider({ key: 'm', label: 'Min-p', min: 0, max: 0.5, step: 0.01, value: 0, format: (v) => (v ? v.toFixed(2) : 'off'), parent: g }, changed);
    g = ui.group('Roll the dice');
    ui.buttons([{ label: 'Draw 1', onClick: () => { hold(); rolling = 0; roll(1); } }, { label: 'Draw 1,000', onClick: () => { hold(); rolling = 1000; } }, { label: 'Clear', onClick: () => { rolling = 0; clear(); refresh(); } }], g);
    g = ui.group('Write');
    const [write] = ui.buttons([{ label: 'Pause writing', primary: true, onClick: () => { writing = !writing; if (writing) { at = null; if (out.length >= MAX) out = [...PROMPT]; } paintButton(); refresh(); } },
      { label: 'Next word', onClick: () => { writing = false; at = null; paintButton(); add(); refresh(); } }, { label: 'Start over', onClick: () => { out = [...PROMPT]; at = null; refresh(); } }], g);
    const paintButton = () => { write.textContent = writing ? 'Pause writing' : 'Write'; };

    const MAX = 90, PROMPT = words('In the').map((w) => lm.id.get(w));
    let out = [...PROMPT], at = null, writing = !ui.reducedMotion(), rolling = 0, since = 0, hits, total, cur, seenOne = '', seenMany = '';
    const hold = () => { writing = false; paintButton(); refresh(); }; // draws only add up while the odds stand still
    const opts = () => ({ temperature: T.value, topK: K.value, topP: P.value, minP: M.value });
    const clear = () => { hits = new Array(lm.vocab.length).fill(0); total = 0; };
    const pos = () => at ?? out.length;
    if (!writing) for (let i = 0; i < 40; i++) add();
    paintButton();

    function add() { if (out.length >= MAX) return; const s = shape(lm.logits(out), opts()); out.push(draw(s.q, r));
      if (T.value === 0 && repeats(out)) achieve('loop'); }
    function roll(n) { for (let i = 0; i < n; i++) hits[draw(cur.q, r)]++; total += n; paint(); if (total >= 1000 && hits.every((h, i) => Math.abs(h / total - cur.q[i]) < 0.03)) achieve('match'); }
    function changed() { rolling = 0; since = -1500; refresh(); } // stop writing for a moment, so the bars show what the control did
    function flat() { if (T.value > 1 && !K.value && P.value >= 1 && !M.value && 2 ** entropy(cur.q) > 30) achieve('break'); }

    const cv = ui.canvas(bars, { label: 'Probability of each candidate next word, showing which were cut', height: SHOWN * 25 + 26, draw(c, w) {
      const narrow = w < 430, L = narrow ? 62 : 78, R = w - (narrow ? 62 : 128), rows = cur.order.slice(0, SHOWN), mx = Math.max(...rows.map((i) => Math.max(cur.p[i], cur.q[i], total ? hits[i] / total : 0)), 0.01);
      const bw = (v) => v / mx * (R - L); c.textBaseline = 'middle';
      rows.forEach((i, k) => {
        const y = k * 25 + 2, cut = cur.cut[i];
        c.fillStyle = color.get(cut ? 'muted' : 'ink'); c.textAlign = 'right'; c.fillText(lm.vocab[i], L - 8, y + 10);
        if (cut) { // hatched outline: removed
          const b = Math.max(3, bw(cur.p[i])); c.save(); c.beginPath(); c.rect(L, y, b, 20); c.clip(); c.strokeStyle = color.get('muted'); c.lineWidth = 1; c.beginPath(); for (let x = -20; x < b; x += 6) { c.moveTo(L + x, y + 20); c.lineTo(L + x + 20, y); } c.stroke(); c.restore();
          c.strokeStyle = color.get('muted'); c.strokeRect(L + .5, y + .5, b, 19); c.textAlign = 'left'; c.fillText(narrow ? cut : `cut by ${cut}`, L + b + 7, y + 10);
        } else {
          const b = Math.max(1.5, bw(cur.q[i])); c.fillStyle = color.cat(0); c.fillRect(L, y, b, 20);
          c.strokeStyle = color.get('ink'); c.lineWidth = 1.5; c.setLineDash([3, 2]); c.beginPath(); c.moveTo(L + bw(cur.p[i]), y - 1); c.lineTo(L + bw(cur.p[i]), y + 21); c.stroke(); c.setLineDash([]);
          let end = Math.max(b, bw(cur.p[i]));
          if (total) { const x = L + bw(hits[i] / total); c.fillStyle = color.cat(1); c.fillRect(L, y + 13, x - L, 7); end = Math.max(end, x - L); }
          c.fillStyle = color.get('ink'); c.textAlign = 'left'; const pc = (v) => `${(v * 100).toFixed(v < 0.0995 ? 1 : 0)}%`;
          c.fillText(pc(cur.q[i]) + (total && !narrow ? `, drew ${pc(hits[i] / total)}` : ''), L + end + 7, y + 10);
        }
      });
      const rest = cur.order.slice(SHOWN), alive = rest.filter((i) => !cur.cut[i]);
      c.fillStyle = color.get('muted'); c.textAlign = 'left';
      c.fillText(narrow ? `+${rest.length} words: ${(alive.reduce((s, i) => s + cur.q[i], 0) * 100).toFixed(0)}% together` : `and ${rest.length} more words: ${alive.length} in play, sharing ${(alive.reduce((s, i) => s + cur.q[i], 0) * 100).toFixed(1)}%`, L, SHOWN * 25 + 14);
    } });
    bars.append(el('p', { class: 'note', style: 'margin:8px 0 0' }, 'Blue bar: final chance. Dashed mark: chance after temperature, before cutting. Orange strip: share of your draws. Hatched: removed.'));
    const page = el('p', { style: 'font-size:17px;line-height:1.75;min-height:8.5em' }); story.append(page);

    function paint() {
      const n = cur.cut.filter((x) => !x).length, inPlay = T.value === 0 ? 1 : n, H = entropy(cur.q);
      stats.set({ 'still in play': `${inPlay} of ${lm.vocab.length}`, entropy: `${H.toFixed(2)} bits`, 'effective choices': (2 ** H).toFixed(1), samples: String(total) }); cv.redraw();
    }
    let lastKey = '';
    function refresh() {
      const i = pos(), ctx = out.slice(0, i), key = JSON.stringify([ctx.slice(-2), opts()]);
      if (key !== lastKey) { clear(); lastKey = key; }
      cur = shape(lm.logits(ctx), opts());
      where.textContent = `After “${ctx.length > 6 ? '… ' : ''}${join(ctx.slice(-6).map((w) => lm.vocab[w]))}”`;
      page.replaceChildren(...out.flatMap((w, k) => {
        const word = lm.vocab[w], b = el('button', { type: 'button', 'aria-pressed': k === at ? 'true' : 'false', 'aria-label': `Show odds for word ${k + 1}, ${word}`, style: `all:unset;cursor:pointer;border-radius:3px;${k < PROMPT.length ? 'font-weight:700;' : ''}${k === at ? 'background:var(--ink);color:var(--paper);' : ''}`, onclick: () => { writing = false; at = k === at ? null : k; paintButton(); refresh(); page.children[k]?.focus(); } }, word);
        b.addEventListener('focus', () => { if (b.matches(':focus-visible')) b.style.outline = '3px solid var(--neg)'; }); b.addEventListener('blur', () => { b.style.outline = ''; });
        return [/^[.,?!]$/.test(word) || !k ? '' : ' ', b];
      }));
      paint(); flat();
      if (P.value <= 0.8 && !K.value && T.value > 0) { const n = cur.cut.filter((x) => !x).length, s = P.value + '/' + T.value + '/' + M.value; if (at != null || !writing) { if (n === 1) seenOne = s; if (n >= 6) seenMany = s; if (seenOne && seenOne === seenMany) achieve('adapt'); } }
    }
    refresh();
    ui.frames((dt) => {
      if (document.hidden) return;
      if (rolling > 0) { const n = Math.min(25, rolling); rolling -= n; roll(n); }
      if (!writing) return;
      since += dt; if (since < 260) return; since = 0;
      if (out.length >= MAX) { writing = false; paintButton(); } else add();
      refresh();
    });
  },
};
