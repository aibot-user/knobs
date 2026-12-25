import { color } from '../core/ui.js';

const enc = new TextEncoder(), dec = new TextDecoder('utf-8', { fatal: true });
/** Split so that merges never cross a word boundary; a leading space belongs to its word, as in GPT-2. */
export const pieces = (text) => text.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu) ?? [];

const KEY = 65536; // pairs are packed into one number: left * KEY + right
function mergeIn(ids, a, b, id) {
  const out = [];
  for (let i = 0; i < ids.length; i++) if (ids[i] === a && ids[i + 1] === b) { out.push(id); i++; } else out.push(ids[i]);
  return out;
}

/** Learn up to `max` merges. Returns [{ a, b, id, count, tokens }]; `tokens` is the corpus length after the merge. */
export function trainBPE(corpus, max) {
  const words = new Map();
  for (const p of pieces(corpus)) words.set(p, (words.get(p) ?? 0) + 1);
  const list = [...words].map(([w, n]) => ({ ids: [...enc.encode(w)], n })), merges = [];
  let total = list.reduce((s, w) => s + w.ids.length * w.n, 0);
  while (merges.length < max) {
    const counts = new Map();
    for (const { ids, n } of list) for (let i = 0; i + 1 < ids.length; i++) { const k = ids[i] * KEY + ids[i + 1]; counts.set(k, (counts.get(k) ?? 0) + n); }
    let best = -1, top = 1; // a pair must occur at least twice
    for (const [k, c] of counts) if (c > top || (c === top && best >= 0 && k < best)) { best = k; top = c; }
    if (best < 0) break;
    const a = Math.floor(best / KEY), b = best % KEY, id = 256 + merges.length;
    for (const w of list) if (w.ids.length > 1) { const before = w.ids.length; w.ids = mergeIn(w.ids, a, b, id); total -= (before - w.ids.length) * w.n; }
    merges.push({ a, b, id, count: top, tokens: total });
  }
  return merges;
}

/** Bytes of every token, given the merges in use. */
export function vocabulary(merges) {
  const v = Array.from({ length: 256 }, (_, i) => [i]);
  for (const m of merges) v.push([...v[m.a], ...v[m.b]]);
  return v;
}

/** Apply merges in the order they were learned. */
export function encode(text, merges) {
  const rank = new Map(merges.map((m) => [m.a * KEY + m.b, m])), cache = new Map(), out = [];
  for (const p of pieces(text)) {
    let ids = cache.get(p);
    if (!ids) {
      ids = [...enc.encode(p)];
      for (;;) {
        let m = null;
        for (let i = 0; i + 1 < ids.length; i++) { const c = rank.get(ids[i] * KEY + ids[i + 1]); if (c && (!m || c.id < m.id)) m = c; }
        if (!m) break;
        ids = mergeIn(ids, m.a, m.b, m.id);
      }
      cache.set(p, ids);
    }
    for (const i of ids) out.push(i);
  }
  return out;
}
export const decode = (ids, vocab) => new TextDecoder().decode(Uint8Array.from(ids.flatMap((i) => vocab[i])));

/** How to print a token: readable text, or hex if its bytes are only part of a character. */
export function show(bytes) {
  try { const s = dec.decode(Uint8Array.from(bytes)); if (!/[\p{Cc}\p{Cf}]/u.test(s.replace(/[\n\t]/g, ''))) return { text: s.replace(/ /g, '␣').replace(/\n/g, '⏎').replace(/\t/g, '⇥'), whole: true }; } catch { /* part of a character */ }
  return { text: bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' '), whole: false };
}
export const chars = (s) => [...new Intl.Segmenter('en', { granularity: 'grapheme' }).segment(s)].length;

export const CORPUS = `The baker wakes before the town. She lights the oven, weighs the flour and mixes the dough while the streets are still dark. By the time the first people walk past the window, the bread is cooling on the shelf and the whole street smells of it.
The people who come in the morning want the same things they wanted yesterday. The teacher wants two rolls. The driver wants the darkest loaf. The children want the one with the sugar on it, and they want it now.
In the afternoon the baker reads. She is learning how the oldest breads were made, and she is learning that nobody really knows. There were no recipes, only people who watched other people working. So she tries things. She tries longer waiting and shorter waiting, more water and less water, a hotter oven and a colder one. Most of the things she tries are worse. Some of them are better, and she writes those down.
Learning is like that, she tells the children when they ask. You make something, you look at it, you change one thing, and you make it again. The making is easy. The looking is the hard part. The changing of only one thing is the hardest part of all.
In the evening the town is quiet and the oven is cold. The baker sets the dough for the morning, turns off the lights and walks home through the dark, thinking about water and flour and time, and about the one thing she is going to change tomorrow.
In the winter the snow comes and the streets are white. The people walk slowly and they talk quietly, and the only warm window in the whole street is the window of the baker. The children stand in front of it on the way to school, and the baker opens the door and gives them the small loaves that nobody wanted. The teacher says that this is why they are always late. The baker says that bread is a kind of learning too.
One morning a stranger comes to the window and asks for the oldest bread in the town. The baker laughs. The oldest bread is hard and nobody wants it, she says. No, says the stranger, the oldest kind of bread. The baker looks at the stranger for a long time. Then she opens the book where she writes down the things that worked, and she reads it to the stranger from the first page to the last, while the oven is cooling and the snow is coming down in the street.`;

const COMPARE = [
  ['Common words', 'the people in the morning'], ['Rare words', 'zygomorphic quixotry vexes'], ['Digits', '3141592653589793 27182818'],
  ['Accents', 'déjà vu à la crème brûlée'], ['Hindi', 'नमस्ते दुनिया, आप कैसे हैं'], ['Chinese', '我们今天学习人工智能模型'], ['Emoji', '👩‍🚀🚀🌍🎉👍🏽🧠'],
];
const SAMPLE = 'The baker is thinking about learning 12345 things. नमस्ते 👩‍🚀';

export default {
  id: 'tokenizer',
  tagline: 'A model never sees letters. It sees a list of numbers, and this is how the list is made.',
  depths: {
    intuition: `<p>Computers store text as bytes, which are numbers from 0 to 255. We could feed those straight to a model, but then even “the” would take three steps to read.</p>
      <p>Byte-pair encoding finds a shortcut. It looks through the corpus for the two neighbours that appear together most often and glues them into one new token. Then it looks again. Press <b>Next merge</b> and watch letters become fragments, and fragments become whole words.</p>
      <p>Common text gets short codes, and unfamiliar text falls back to small pieces. That is why the same idea can cost several times more in a language the tokeniser rarely saw.</p>`,
    mechanics: `<ol><li>Split the corpus into words, numbers and punctuation, keeping one space in front attached. Merges never cross these splits.</li><li>Write each word as its UTF-8 bytes. These are tokens 0 to 255.</li><li>Count every neighbouring pair, join the most frequent one, and give it the next free id.</li><li>Repeat until the vocabulary is as big as you want.</li></ol>
      <p>To tokenise new text, start from its bytes and replay the merges in the order they were learned. Nothing is ever “unknown”: at worst a character stays as raw bytes. Chips with a dashed edge are bytes that make up only <em>part</em> of a character.</p>
      <p>An accented letter such as é usually takes 2 bytes. Most Chinese characters take 3, and so does each Hindi letter or vowel sign, so one visible Hindi character can take 6 or more. One emoji takes 4 or many more: 👩‍🚀 is a woman, an invisible joiner and a rocket, 11 bytes in all.</p>
      <p>Real tokenisers do the same with far more text and many thousands of merges, so your counts here will be higher than theirs. This is also part of why models find spelling and arithmetic awkward: they see chunks, not letters or digits.</p>`,
    maths: `<p>If the current corpus is a sequence t over vocabulary V, each round picks</p><p class="eq">(a, b)* = argmax<sub>(a,b)</sub> count(a, b)</p><p>and adds the token ab, so after m merges |V| = 256 + m. A merge with count c removes c tokens (slightly fewer when pairs overlap, as in “aaa”).</p>
      <p>Word frequency is roughly Zipfian, so early merges save a great deal and later ones little. That is the flattening curve in the chart.</p>
      <p>The trade-off: a sequence n tokens long costs attention O(n²) work, so fewer tokens help. But each extra vocabulary entry adds a row of d weights to the embedding table and to the output layer.</p>`,
  },
  code: `
from collections import Counter

def train(words, num_merges):            # words: {tuple_of_byte_ids: count}
    merges = {}
    for new_id in range(256, 256 + num_merges):
        pairs = Counter()
        for ids, n in words.items():
            for pair in zip(ids, ids[1:]):
                pairs[pair] += n
        if not pairs: break
        best = max(pairs, key=pairs.get)
        if pairs[best] < 2: break            # nothing repeats any more
        merges[best] = new_id
        words = {merge(ids, best, new_id): n for ids, n in words.items()}
    return merges

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i:i + 2]) == pair: out.append(new_id); i += 2
        else: out.append(ids[i]); i += 1
    return tuple(out)

# In practice: tokenizers.trainers.BpeTrainer, or tiktoken for GPT models`,
  experiments: [
    { id: 'word', text: 'Add merges until a whole word of seven or more letters is a single token.' },
    { id: 'ratio', text: 'Type 20 or more characters that reach 4 characters per token.' },
    { id: 'break', text: 'Break it: write one single visible character that costs 10 or more tokens.' },
    { id: 'teach', text: 'Edit the corpus so that it learns another script: get one non-Latin letter of 3 or more bytes, such as अ or 学, into a single token.' },
  ],
  mount({ stage, ui, achieve }) {
    const el = ui.el;
    const mine = ui.panel(stage, 'Your text, as the model gets it', { wide: true, note: 'Each chip is one token with its id. ␣ is a space. A dashed edge means the bytes are only part of a character.' });
    const stats = ui.stats(mine, ['tokens', 'characters', 'bytes', 'characters per token']);
    const chips = el('div', { style: 'display:flex;flex-wrap:wrap;gap:4px;max-height:260px;overflow-y:auto' }); mine.append(chips);
    const learn = ui.panel(stage, 'Learned merges', { note: 'Newest first. The count is how often the pair stood side by side.' });
    const list = el('ol', { style: 'list-style:none;margin:0;padding:0;height:250px;overflow-y:auto;font-size:13.5px', tabindex: '0', 'aria-label': 'Learned merges, newest first' }); learn.append(list);
    const size = ui.panel(stage, 'Corpus length', { note: 'Tokens needed for the whole corpus after each merge. Early merges save the most.' });
    const cost = ui.panel(stage, 'Who pays more?', { wide: true, note: 'Tokens per visible character with the merges you have now. Shorter is cheaper. The starting corpus is all English, so other scripts stay as raw bytes.' });

    let g = ui.group('Vocabulary');
    const LIMIT = 200;
    const merges = ui.slider({ key: 'merges', label: 'Merges', min: 0, max: LIMIT, step: 1, value: 60, hint: 'Vocabulary is 256 bytes plus the merges. Training stops early if no pair occurs twice.', parent: g }, () => update());
    const [next, , run] = ui.buttons([
      { label: 'Next merge', primary: true, onClick: () => { stop(); merges.set(Math.min(all.length, merges.value + 1)); } },
      { label: 'Undo', onClick: () => { stop(); merges.set(Math.max(0, Math.min(all.length, merges.value) - 1)); } },
      { label: 'Play', onClick: () => { if (playing) return stop(); if (merges.value >= all.length) merges.set(0); playing = true; run.textContent = 'Pause'; } }], g);
    g = ui.group('Text');
    const text = ui.text({ key: 'text', label: 'Your text', value: SAMPLE, rows: 3, maxLength: 400, parent: g }, () => update());
    const corpus = ui.text({ label: 'Training corpus', value: CORPUS, rows: 7, maxLength: 6000, hint: 'Edit it: the merges are relearned as you type.', parent: g }, () => { clearTimeout(timer); timer = setTimeout(relearn, 200); });
    ui.buttons([{ label: 'Restore corpus', onClick: () => corpus.set(CORPUS) }], g);

    let all = [], base = 0, playing = false, timer, since = 0;
    ui.onDispose(() => clearTimeout(timer));
    const stop = () => { playing = false; run.textContent = 'Play'; };
    ui.frames((dt) => { if (!playing || document.hidden) return; since += dt; if (since < 90) return; since = 0; if (merges.value >= all.length) stop(); else merges.set(merges.value + 1); });

    const sizeCv = ui.canvas(size, { label: 'Corpus length in tokens against number of merges', height: 250, draw(c, w, h) {
      const L = 48, R = w - 10, T = 12, B = h - 24, n = Math.max(1, all.length), y = (v) => B - v / Math.max(1, base) * (B - T), x = (i) => L + i / n * (R - L), k = Math.min(merges.value, all.length);
      c.lineWidth = 1; c.textBaseline = 'middle';
      for (const t of [0, .5, 1]) { c.strokeStyle = color.get('line'); c.beginPath(); c.moveTo(L, y(base * t)); c.lineTo(R, y(base * t)); c.stroke(); c.fillStyle = color.get('muted'); c.textAlign = 'right'; c.fillText(String(Math.round(base * t)), L - 6, y(base * t)); }
      const at = (i) => (i ? all[i - 1].tokens : base);
      const line = (to, col) => { c.beginPath(); for (let i = 0; i <= to; i++) c.lineTo(x(i), y(at(i))); c.strokeStyle = col; c.lineWidth = 2; c.stroke(); };
      line(all.length, color.get('line')); line(k, color.get('pos'));
      c.fillStyle = color.get('pos'); c.beginPath(); c.arc(x(k), y(at(k)), 5, 0, 7); c.fill();
      c.fillStyle = color.get('ink'); const right = x(k) > w * 0.6; c.textAlign = right ? 'right' : 'left'; c.fillText(`${at(k)} tokens (−${Math.round(100 - at(k) / Math.max(1, base) * 100)}%)`, x(k) + (right ? -4 : 8), y(at(k)) - 14);
      c.fillStyle = color.get('muted'); c.textAlign = 'right'; c.fillText(`${all.length} merges`, R, h - 8); c.textAlign = 'left'; c.fillText('0', L, h - 8);
    } });
    let rows = [];
    const costCv = ui.canvas(cost, { label: 'Tokens per character for different kinds of text', height: COMPARE.length * 30 + 4, draw(c, w) {
      const L = 104, R = w - 44, mx = Math.max(1, ...rows.map((r) => r.v)); c.textBaseline = 'middle';
      rows.forEach((r, i) => { const y = i * 30 + 4, bw = Math.max(2, r.v / mx * (R - L)); c.fillStyle = color.get('ink'); c.textAlign = 'right'; c.fillText(r.name, L - 8, y + 11); c.fillStyle = color.cat(0); c.fillRect(L, y, bw, 22); c.fillStyle = color.get('ink'); c.textAlign = 'left'; c.fillText(ui.fmt(r.v, 2), L + bw + 6, y + 11); });
    } });

    const chip = (bytes, id) => {
      const s = show(bytes), base6 = color.cat(id % 6);
      return el('span', { title: `Token ${id}: ${bytes.length} byte${bytes.length > 1 ? 's' : ''}`, style: `display:inline-grid;justify-items:center;padding:2px 6px;border-radius:4px;border:1.5px ${s.whole ? 'solid' : 'dashed'} ${base6};background:color-mix(in srgb, ${base6} ${s.whole ? 14 : 0}%, transparent);max-width:100%;overflow-wrap:anywhere` },
        el('span', { class: 'mono', style: 'font-size:15px;line-height:1.35' }, s.text), el('small', { class: 'mono', style: 'font-size:11px;color:var(--muted);line-height:1.2' }, String(id)));
    };

    function relearn() { all = trainBPE(corpus.value, LIMIT); base = pieces(corpus.value).reduce((n, p) => n + enc.encode(p).length, 0); update(); }
    function update() {
      const used = all.slice(0, merges.value), vocab = vocabulary(used), ids = encode(text.value, used), n = chars(text.value);
      next.disabled = merges.value >= all.length;
      stats.set({ tokens: String(ids.length), characters: String(n), bytes: String(enc.encode(text.value).length), 'characters per token': ids.length ? (n / ids.length).toFixed(2) : '–' });
      chips.replaceChildren(...ids.map((i) => chip(vocab[i], i)));
      list.replaceChildren(...used.slice(-80).reverse().map((m) => el('li', { style: 'display:flex;gap:6px;align-items:baseline;padding:3px 0;border-bottom:1px solid var(--line)' },
        el('span', { class: 'mono', style: 'color:var(--muted);width:32px' }, String(m.id)), el('span', { class: 'mono' }, `${show(vocab[m.a]).text} + ${show(vocab[m.b]).text} → `, el('b', {}, show(vocab[m.id]).text)), el('span', { style: 'margin-left:auto;color:var(--muted)' }, `${m.count}×`))));
      if (!used.length) list.append(el('li', { style: 'color:var(--muted)' }, all.length ? 'No merges yet: every byte is its own token. Press Next merge.' : 'No pair occurs twice in this corpus, so there is nothing to merge.'));
      rows = COMPARE.map(([name, s]) => ({ name, v: encode(s, used).length / chars(s) }));
      sizeCv.redraw(); costCv.redraw();
      if (touched) {
        const words = new Set(pieces(corpus.value).map((p) => p.trim()));
        if (used.some((m) => { const t = show(vocab[m.id]); return t.whole && /^␣?\p{L}{7,}$/u.test(t.text) && words.has(t.text.replace('␣', '')); })) achieve('word');
        if (n >= 20 && ids.length && n / ids.length >= 4) achieve('ratio');
        if (n === 1 && ids.length >= 10) achieve('break');
        if (used.some((m) => { const t = show(vocab[m.id]); return t.whole && vocab[m.id].length >= 3 && /^␣?(?!\p{Script=Latin})\p{L}$/u.test(t.text); })) achieve('teach');
      }
      touched = true;
    }
    let touched = false; // opening the lab should not tick anything off
    relearn();
  },
};
