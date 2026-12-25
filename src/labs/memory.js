import { rng } from '../core/engine.js';
import { color, el } from '../core/ui.js';

// ---------- the world: dated messages about 40 topics, one question per session ----------
const SERVICES = ['billing', 'search', 'login', 'email', 'orders', 'maps', 'video', 'reports'];
const ATTRS = {
  region: ['Oregon', 'Dublin', 'Tokyo', 'Mumbai', 'Sydney', 'Ohio'], owner: ['Ana', 'Ben', 'Chidi', 'Dara', 'Eun', 'Femi'],
  database: ['Postgres', 'Redis', 'MySQL', 'SQLite', 'Cassandra', 'DuckDB'], timeout: ['5s', '10s', '20s', '30s', '60s', '90s'],
  language: ['Rust', 'Go', 'Python', 'Java', 'Kotlin', 'Swift'],
};
const CHATTER = [
  (s, a) => `someone asked about the ${s} ${a} again today`, (s, a) => `long thread on whether the ${s} ${a} matters`,
  (s) => `the ${s} team moved standup to nine`, (s) => `nice demo from ${s} yesterday`, () => 'lunch is late and the coffee machine is broken',
  (s, a) => `remind me to document the ${s} ${a} someday`,
];
export const words = (t) => t.toLowerCase().match(/[a-z0-9]+/g) ?? [];
const cost = (t) => words(t).length; // one word = one token, to keep the arithmetic visible
export const SESSIONS = 120, PER_SESSION = 6;

/** Sessions of { messages, q }. Facts carry { key, value }; `truth` is the right answer when the question is asked. */
export function makeWorld({ seed = 1, distractors = 0.5, updates = 0.5, sessions = SESSIONS } = {}) {
  const r = rng(seed * 7919), topics = r.shuffle(SERVICES.flatMap((s) => Object.keys(ATTRS).map((a) => `${s} ${a}`))), known = new Map();
  let id = 0;
  return Array.from({ length: sessions }, (_, day) => {
    const messages = [];
    for (let i = 0; i < PER_SESSION; i++) {
      const old = known.size > 0 && r() < updates;
      // When every topic is known there are no new facts left, so those messages turn into chatter.
      if (known.size && (r() < distractors || (!old && known.size === topics.length))) { const [s, a] = r.pick(topics).split(' '); messages.push({ id: id++, day, text: r.pick(CHATTER)(s, a) }); continue; }
      const key = old ? r.pick([...known.keys()]) : topics[known.size], [s, a] = key.split(' ');
      const value = r.pick(ATTRS[a].filter((v) => v !== known.get(key))); known.set(key, value);
      messages.push({ id: id++, day, key, value, text: old ? `${s} ${a} changed to ${value}` : `the ${s} ${a} is ${value}` });
    }
    const key = r.pick([...known.keys()]);
    return { day, messages, q: { key, text: `What is the ${key} now?`, truth: known.get(key) } };
  });
}

// ---------- BM25, the classic keyword ranking formula ----------
export class BM25 {
  constructor() { this.docs = []; this.df = new Map(); this.total = 0; }
  add(m) { const ws = words(m.text), tf = new Map(); ws.forEach((w) => tf.set(w, (tf.get(w) ?? 0) + 1)); tf.forEach((_, w) => this.df.set(w, (this.df.get(w) ?? 0) + 1)); this.docs.push({ m, tf, n: ws.length }); this.total += ws.length; }
  scores(query, k1 = 1.2, b = 0.75) {
    const N = this.docs.length, avg = this.total / N, terms = [...new Set(words(query))].map((w) => { const d = this.df.get(w) ?? 0; return [w, Math.log(1 + (N - d + 0.5) / (d + 0.5))]; });
    return this.docs.map(({ tf, n }) => terms.reduce((s, [w, idf]) => { const f = tf.get(w); return f ? s + idf * f * (k1 + 1) / (f + k1 * (1 - b + b * n / avg)) : s; }, 0));
  }
}
const HALF_LIFE = 60; // messages
/** Blend relevance with freshness, both scaled to 0..1, and return the best k. */
export function retrieve(index, query, k, recency) {
  const s = index.scores(query), mx = Math.max(...s, 1e-9), last = s.length - 1;
  return s.map((v, i) => ({ m: index.docs[i].m, score: (1 - recency) * v / mx + recency * 0.5 ** ((last - i) / HALF_LIFE) }))
    .sort((a, b) => b.score - a.score || b.m.id - a.m.id).slice(0, k);
}

// ---------- policies: see(messages) after each session, context(question) → items [{ m, text, n }] ----------
const NOTE_MISS = 0.05;
const item = (m, text = m.text) => ({ m, text, n: cost(text) });
/** Take items in priority order while they fit. */
const fit = (items, room) => { const out = []; let used = 0; for (const it of items) if (used + it.n <= room) { out.push(it); used += it.n; } return out; };
export const POLICIES = {
  recent: { name: 'Last N tokens', make: ({ window }) => {
    const all = [];
    return { see: (ms) => { all.push(...ms); return 0; }, context: () => { const out = []; let used = 0; for (let i = all.length - 1; i >= 0; i--) { const it = item(all[i]); if (used + it.n > window) break; used += it.n; out.unshift(it); } return out; } };
  } },
  summary: { name: 'Rolling summary', make: ({ window, loss, r }) => {
    let tail = [], sum = new Map(); const half = window / 2, size = () => tail.reduce((n, it) => n + it.n, 0), sumSize = () => [...sum.values()].reduce((n, it) => n + it.n, 0);
    return { see(ms) {
      tail.push(...ms.map((m) => item(m))); if (size() <= half) return 0;
      let spent = sumSize(); // the summariser rereads its old summary…
      for (const k of [...sum.keys()]) if (r() < loss) sum.delete(k); // …and each old fact may fall out of the rewrite
      while (size() > half) { const it = tail.shift(); spent += it.n; if (it.m.key && r() >= loss) { sum.delete(it.m.key); sum.set(it.m.key, item(it.m, `${it.m.key} ${it.m.value}`)); } }
      while (sumSize() > half) sum.delete(sum.keys().next().value);
      return spent + sumSize();
    }, context: () => [...sum.values(), ...tail] };
  } },
  retrieval: { name: 'Retrieval', make: ({ window, k, recency }) => {
    const ix = new BM25();
    return { see: (ms) => { ms.forEach((m) => ix.add(m)); return 0; }, context: (q) => fit(retrieve(ix, q.text, k, recency).map((x) => ({ ...item(x.m), score: x.score })), window) };
  } },
  notes: { name: 'Notes, overwritten', make: ({ window, r }) => {
    const notes = new Map();
    return { see(ms) { let spent = 0; for (const m of ms) { spent += cost(m.text); if (m.key && r() >= NOTE_MISS) { const it = item(m, `${m.key} ${m.value}`); notes.delete(m.key); notes.set(m.key, it); spent += it.n; } } return spent; },
      context: () => fit([...notes.values()].reverse(), window) };
  } },
};
export const IDS = Object.keys(POLICIES);

/** The reader is assumed perfect: it believes the newest matching message it can see. */
export function judge(items, q) {
  const seen = items.filter((it) => it.m.key === q.key).sort((a, b) => b.m.id - a.m.id)[0];
  return !seen ? 'missing' : seen.m.value === q.truth ? 'present' : 'stale';
}
/** Run one policy over a world. Returns one row per session. */
export function runPolicy(id, world, cfg) {
  const p = POLICIES[id].make({ ...cfg, r: rng(cfg.seed * 31 + 5) });
  return world.map(({ messages, q }) => { const write = p.see(messages), items = p.context(q); return { items, outcome: judge(items, q), read: items.reduce((n, it) => n + it.n, cost(q.text)), write }; });
}
export const accuracy = (rows) => rows.filter((x) => x.outcome === 'present').length / rows.length;

const MARK = { present: '✓ right', stale: '✗ stale', missing: '✗ missing' };

export default {
  id: 'memory',
  tagline: 'An agent’s context window is small and its history is long. The policy that picks what goes in decides what it can answer.',
  depths: {
    intuition: `<p>An agent helps a team for ${SESSIONS} days. Each day brings ${PER_SESSION} messages: new facts, changes to old facts, and chatter. Then someone asks a question. The model can only use what is inside its context window at that moment.</p>
      <p><b>This is a simulation of memory, not of a language model.</b> It assumes a perfect reader, so every wrong answer you see is the memory’s fault. A fact can fail in two ways. If it is <b>missing</b>, a good agent can say “I don’t know”. If it is <b>stale</b>, the agent holds an old version and answers wrongly with full confidence.</p>
      <p>Watch retrieval at the default settings. It often finds the original fact and misses the change, because “the billing region <i>is</i> Oregon” shares more words with the question than “billing region <i>changed to</i> Dublin”. Load more messages or raise the recency weight and it recovers.</p>
      <p>No policy wins everywhere. Notes are strong while they fit in the window. Retrieval keeps everything, but must find the right message among lookalikes. Move the knobs and watch the ranking change.</p>`,
    mechanics: `<ul><li><b>Last N tokens</b> keeps the newest messages and drops the rest. It costs nothing to maintain.</li>
      <li><b>Rolling summary</b> keeps half the window verbatim. When that half overflows, the older messages are folded into a summary in the other half. At every rewrite, each fact is lost with the probability you set.</li>
      <li><b>Retrieval</b> stores every message, ranks them all against the question with BM25 plus a recency bonus, and loads the top k.</li>
      <li><b>Notes</b> keep one line per topic and overwrite it on change. The newest notes are loaded until the window is full.</li></ul>
      <p><b>What we assume</b></p><ul><li>One word is one token. Real tokenisers split differently.</li><li>The reader is perfect and trusts the newest matching message it sees. Real models also get distracted by long contexts.</li>
      <li>The note-taker recognises facts and topics, but misses ${NOTE_MISS * 100}% of them. The summariser merges updates correctly unless it loses them.</li><li>There are 40 topics. Once all are known, messages that would have been new facts become chatter.</li><li>Every known topic is equally likely to be asked about, and questions use the same words as the facts. Paraphrased questions would hurt keyword search; embeddings exist to help with that.</li></ul>`,
    maths: `<p>For a question <i>q</i> and message <i>d</i>, BM25 adds up, over the shared words <i>w</i>,</p>
      <p class="eq">idf(w) · f (k₁ + 1) / ( f + k₁ (1 − b + b |d| / avg) )</p><p class="eq">idf(w) = ln( 1 + (N − n<sub>w</sub> + ½) / (n<sub>w</sub> + ½) )</p>
      <p>where <i>f</i> counts <i>w</i> in <i>d</i>, n<sub>w</sub> is how many of the N messages contain it, k₁ = 1.2 and b = 0.75. Rare words count for more. The final rank mixes in freshness with recency weight ρ:</p>
      <p class="eq">score = (1 − ρ) · BM25 / max BM25 + ρ · ½<sup>age / ${HALF_LIFE}</sup></p>
      <p>with age in messages. For the summary, a fact that has been through <i>m</i> rewrites with loss λ survives with probability</p><p class="eq">(1 − λ)<sup>m</sup></p><p>so even a small loss compounds: at λ = 5%, about half the facts are gone after 14 rewrites.</p>`,
  },
  code: `
import math, torch

# Rank every stored message against the question, then keep the best k.
def retrieve(question, messages, k=4, rho=0.2, half_life=60):
    relevance = torch.tensor([bm25(question, m.text) for m in messages])
    relevance = relevance / relevance.max().clamp(min=1e-9)
    age = torch.arange(len(messages) - 1, -1, -1)
    score = (1 - rho) * relevance + rho * 0.5 ** (age / half_life)
    return [messages[i] for i in score.topk(min(k, len(messages))).indices]

# Notes: one line per topic, so an update replaces the old value.
notes = {}
for m in session:
    if (fact := extract_fact(m)):      # an LLM call in a real agent
        notes[fact.topic] = fact.value

context = system_prompt + render(notes) + question`,
  experiments: [
    { id: 'stale', text: 'Make retrieval answer with stale facts more than half the time, across 8 worlds.' },
    { id: 'small', text: 'Get notes to 85% across 8 worlds with a window of 100 tokens or fewer.' },
    { id: 'beat', text: 'Find a setup where retrieval beats notes by 10 points across 8 worlds.' },
    { id: 'break', text: 'Break it: get every policy below 50% across 8 worlds.' },
  ],
  mount({ stage, ui, achieve }) {
    const now = ui.panel(stage, 'In the window right now', { wide: true, note: 'Orange: current facts. Blue outline: outdated facts. Grey: chatter. A dot marks what the question needs.' });
    const line = el('p', { class: 'mono' }); now.append(line);
    const hist = ui.panel(stage, 'Everything the agent has been told', { note: 'One tick per message, oldest first. Tall ticks are in the window; short ones are not.' });
    const inside = ui.panel(stage, 'What the model reads');
    const perf = ui.panel(stage, 'Accuracy so far', { wide: true });
    const table = ui.panel(stage, 'Averages over 8 different worlds', { wide: true, note: `${SESSIONS} questions in each. Tokens are per question: read by the model (the window plus the question), and spent maintaining memory.` });

    let g = ui.group('Playback');
    let day = 40, playing = !ui.reducedMotion(), clock = 0, seed = 1;
    const [play] = ui.buttons([{ label: 'Pause', primary: true, onClick: () => { if (!playing && day >= SESSIONS - 1) seek(0); playing = !playing; label(); } }, { label: 'Next day', onClick: () => { playing = false; label(); seek(Math.min(SESSIONS - 1, day + 1)); } }, { label: 'New world', onClick: () => { seed++; rebuild(); } }], g);
    const label = () => { play.textContent = playing ? 'Pause' : 'Play'; };
    const pol = ui.select({ key: 'policy', label: 'Look inside', options: IDS.map((i) => [i, POLICIES[i].name]), value: 'retrieval', parent: g }, () => paint());
    g = ui.group('World');
    const later = () => { stale = true; };
    const dis = ui.slider({ key: 'chatter', label: 'Chatter', min: 0, max: 0.9, step: 0.05, value: 0.5, format: (v) => `${Math.round(v * 100)}%`, parent: g }, later);
    const upd = ui.slider({ key: 'updates', label: 'Facts that change old ones', min: 0, max: 0.95, step: 0.05, value: 0.75, format: (v) => `${Math.round(v * 100)}%`, parent: g }, later);
    g = ui.group('Memory');
    const win = ui.slider({ key: 'window', label: 'Window, in tokens', min: 20, max: 300, step: 10, value: 80, parent: g }, later);
    const k = ui.slider({ key: 'k', label: 'Retrieval: top k', min: 1, max: 20, step: 1, value: 4, parent: g }, later);
    const rec = ui.slider({ key: 'recency', label: 'Retrieval: recency weight', min: 0, max: 1, step: 0.05, value: 0.1, parent: g }, later);
    const loss = ui.slider({ key: 'loss', label: 'Summary: loss per rewrite', min: 0, max: 0.3, step: 0.01, value: 0.05, format: (v) => `${Math.round(v * 100)}%`, parent: g }, later);

    let world, runs, latest, stale = false, tally, nextWorld;
    const cfg = (s) => ({ seed: s, distractors: dis.value, updates: upd.value, window: win.value, k: k.value, recency: rec.value, loss: loss.value });
    const kind = (m) => (!m.key ? 'chat' : latest.get(m.key) === m.value ? 'fresh' : 'old');
    const block = (c, m, x, y, w, h) => {
      const t = kind(m); c.fillStyle = t === 'fresh' ? color.get('pos') : t === 'old' ? color.get('panel') : color.get('line'); c.fillRect(x, y, w, h);
      if (t === 'old' && w > 2) { c.strokeStyle = color.get('neg'); c.lineWidth = 1.5; c.strokeRect(x + 1, y + 1, Math.max(0.5, w - 2), h - 2); } else if (t === 'old') { c.fillStyle = color.get('neg'); c.fillRect(x, y, w, h); }
    };
    const strips = ui.canvas(now, { label: 'The context window of each policy as a strip of messages', height: (w) => (w < 520 ? 216 : 168), draw(c, w, h) {
      const narrow = w < 520, L = narrow ? 0 : 150, R = narrow ? w : w - 92, rh = h / 4;
      IDS.forEach((id, i) => {
        const row = runs[id][day], y = i * rh + (narrow ? 20 : 6), bh = rh - (narrow ? 28 : 14), px = (R - L) / win.value; let x = L;
        c.textBaseline = 'middle'; c.textAlign = 'left'; c.fillStyle = color.get('ink'); c.fillText(POLICIES[id].name, 0, narrow ? y - 9 : y + bh / 2);
        c.fillStyle = color.get(row.outcome === 'present' ? 'good' : 'ink'); c.textAlign = 'right'; c.fillText(MARK[row.outcome], w, narrow ? y - 9 : y + bh / 2);
        for (const it of row.items) { const bw = it.n * px; block(c, it.m, x, y, Math.max(1, bw - 1.5), bh); if (it.m.key === world[day].q.key) { c.beginPath(); c.arc(x + bw / 2, y + bh / 2, 4, 0, 7); c.fillStyle = color.get('ink'); c.fill(); c.strokeStyle = color.get('panel'); c.lineWidth = 1.5; c.stroke(); } x += bw; }
        c.strokeStyle = color.get('muted'); c.lineWidth = 1; c.strokeRect(L + .5, y - 1.5, R - L - 1, bh + 3);
      });
    } });
    const timeline = ui.canvas(hist, { label: 'History of messages, with those in the window drawn tall', height: 150, draw(c, w, h) {
      const n = (day + 1) * PER_SESSION, held = new Set(runs[pol.value][day].items.map((it) => it.m.id)), cols = Math.max(60, Math.ceil(n / 4)), rh = h / Math.ceil(n / cols), tw = w / cols;
      for (let i = 0; i < n; i++) { const m = world[Math.floor(i / PER_SESSION)].messages[i % PER_SESSION], on = held.has(m.id), H = Math.min(rh, 40) * (on ? .86 : .3), y = Math.floor(i / cols) * rh + rh / 2;
        c.globalAlpha = on ? 1 : .55; block(c, m, (i % cols) * tw, y - H / 2, Math.max(1, tw - 1), H); }
      c.globalAlpha = 1;
    } });
    const heldLine = el('p', { class: 'note' }); hist.append(heldLine);
    const list = el('ol', { class: 'mono', style: 'margin:8px 0 0;padding:0;list-style:none;font-size:13px;line-height:1.55;height:230px;overflow-y:auto', tabindex: 0, 'aria-label': 'Messages in the window' }); inside.append(list);
    const chart = ui.canvas(perf, { label: 'Running accuracy of each policy', height: 210, draw(c, w, h) {
      const L = 40, R = w - 142, T = 8, B = h - 22, X = (d) => L + d / (SESSIONS - 1) * (R - L), Y = (v) => B - v * (B - T);
      c.textBaseline = 'middle'; c.lineWidth = 1; c.strokeStyle = color.get('line'); c.fillStyle = color.get('muted'); c.textAlign = 'right';
      for (const v of [0, .5, 1]) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.fillText(`${v * 100}%`, L - 6, Y(v)); }
      c.fillText(`day ${day + 1} of ${SESSIONS}`, R, h - 6);
      const ends = IDS.map((id, i) => {
        let ok = 0; c.beginPath(); c.strokeStyle = color.cat(i + 2); c.lineWidth = id === pol.value ? 3.5 : 1.8; c.lineJoin = 'round';
        for (let d = 0; d <= day; d++) { ok += runs[id][d].outcome === 'present'; c.lineTo(X(d), Y(ok / (d + 1))); } c.stroke();
        return { t: `${id} ${Math.round(ok / (day + 1) * 100)}%`, i, y: Y(ok / (day + 1)) };
      }).sort((p, q) => p.y - q.y);
      ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1].y + 15); }); // keep labels apart
      const over = Math.max(0, ends[3].y - B); c.textAlign = 'left';
      for (const e of ends) { c.fillStyle = color.cat(e.i + 2); c.fillRect(R + 10, e.y - over - 4, 9, 9); c.fillStyle = color.get('ink'); c.fillText(e.t, R + 24, e.y - over); }
    } });
    const tb = el('div', { style: 'overflow-x:auto' }); table.append(tb);

    function seek(d) { day = d; paint(); }
    function rebuild() {
      const c = cfg(seed); world = makeWorld(c); runs = Object.fromEntries(IDS.map((id) => [id, runPolicy(id, world, c)]));
      tally = Object.fromEntries(IDS.map((id) => [id, { present: 0, stale: 0, missing: 0, read: 0, write: 0 }])); nextWorld = 0; seek(day);
    }
    function paint() {
      const { q } = world[day], row = runs[pol.value][day]; latest = new Map();
      for (let d = 0; d <= day; d++) for (const m of world[d].messages) if (m.key) latest.set(m.key, m.value);
      line.textContent = `Day ${day + 1}. ${q.text} (answer: ${q.truth})`;
      const total = (day + 1) * PER_SESSION; heldLine.textContent = `${POLICIES[pol.value].name} holds ${row.items.length} of ${total} messages, in ${row.items.reduce((n, it) => n + it.n, 0)} of ${win.value} tokens.`;
      list.replaceChildren(...row.items.map((it) => { const t = kind(it.m), hit = it.m.key === q.key; return el('li', { style: `padding:2px 0 2px 8px;border-left:4px solid var(--${t === 'fresh' ? 'pos' : t === 'old' ? 'neg' : 'line'});${hit ? 'font-weight:700' : ''}` }, `day ${it.m.day + 1}: ${it.text}${t === 'old' ? ' (outdated)' : ''}${it.score != null ? ` · ${it.score.toFixed(2)}` : ''}`); }));
      if (!row.items.length) list.append(el('li', {}, 'Nothing fits in this window.'));
      strips.redraw(); timeline.redraw(); chart.redraw();
    }
    function showTable() {
      const n = nextWorld * SESSIONS, pc = (v) => `${Math.round(v / n * 100)}%`, cell = (t) => el('td', { style: 'padding:5px 16px 5px 0;border-top:1px solid var(--line);white-space:nowrap' }, t);
      tb.replaceChildren(el('table', { style: 'border-collapse:collapse;font-size:14.5px;width:100%' }, el('thead', {}, el('tr', {}, ['Policy', 'Right', 'Stale', 'Missing', 'Read', 'Upkeep'].map((t) => el('th', { scope: 'col', style: 'text-align:left;padding:0 16px 5px 0' }, t)))),
        el('tbody', {}, IDS.map((id) => { const t = tally[id]; return el('tr', {}, [POLICIES[id].name, pc(t.present), pc(t.stale), pc(t.missing), String(Math.round(t.read / n)), String(Math.round(t.write / n))].map(cell)); }))));
    }
    rebuild(); label();
    ui.frames((dt) => {
      if (stale) { stale = false; rebuild(); }
      if (nextWorld < 8) {
        const c = cfg(100 + nextWorld++), w = makeWorld(c);
        for (const id of IDS) for (const x of runPolicy(id, w, c)) { tally[id][x.outcome]++; tally[id].read += x.read; tally[id].write += x.write; }
        showTable();
        if (nextWorld === 8) {
          const n = 8 * SESSIONS, a = (id) => tally[id].present / n;
          if (tally.retrieval.stale / n > 0.5) achieve('stale');
          if (win.value <= 100 && a('notes') >= 0.85) achieve('small');
          if (a('retrieval') >= a('notes') + 0.1) achieve('beat');
          if (IDS.every((id) => a(id) < 0.5)) achieve('break');
        }
      }
      if (!playing || document.hidden || (clock += dt) < 700) return;
      clock = 0; if (day < SESSIONS - 1) seek(day + 1); else { playing = false; label(); }
    });
  },
};
