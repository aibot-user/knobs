import { rng } from '../core/engine.js';
import { color, contrast, fmt } from '../core/ui.js';
import { digit, paintImage } from '../core/glyphs.js';

const N = 20;
export const PRESETS = {
  'Vertical edges': [-1, 0, 1, -2, 0, 2, -1, 0, 1], 'Horizontal edges': [-1, -2, -1, 0, 0, 0, 1, 2, 1], Outline: [-1, -1, -1, -1, 8, -1, -1, -1, -1],
  Blur: [.11, .11, .11, .11, .12, .11, .11, .11, .11], Sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0], Emboss: [-2, -1, 0, -1, 1, 1, 0, 1, 2], 'Do nothing': [0, 0, 0, 0, 1, 0, 0, 0, 0],
};
export const outSize = (n, k, stride, pad) => Math.floor((n + 2 * pad - k) / stride) + 1;
/** The input values under a 3×3 window whose top-left corner is at (r, c); outside the image is 0. */
export const patch = (img, n, r, c) => Array.from({ length: 9 }, (_, i) => { const y = r + Math.floor(i / 3), x = c + i % 3; return y >= 0 && x >= 0 && y < n && x < n ? img[y * n + x] : 0; });
export function convolve(img, n, k, stride = 1, pad = 0) {
  const m = outSize(n, 3, stride, pad), out = new Float32Array(m * m);
  for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) out[r * m + c] = patch(img, n, r * stride - pad, c * stride - pad).reduce((s, v, i) => s + v * k[i], 0);
  return { data: out, n: m };
}
export function pool2(a, n) {
  const m = Math.floor(n / 2), out = new Float32Array(m * m);
  for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) { const p = 2 * r * n + 2 * c; out[r * m + c] = Math.max(a[p], a[p + 1], a[p + n], a[p + n + 1]); }
  return { data: out, n: m };
}
export function picture(kind) {
  if (kind === 'digit') return digit(5, rng(4), N, .4);
  return Float32Array.from({ length: N * N }, (_, i) => {
    const y = Math.floor(i / N), x = i % N;
    if (kind === 'house') return y > 9 && y < 18 && x > 3 && x < 16 ? (x > 7 && x < 12 && y > 12 ? 0 : .55) : y > 2 && y <= 9 && Math.abs(x - 9.5) <= y - 2 ? 1 : 0;
    if (kind === 'shapes') return Math.hypot(x - 5.5, y - 6) < 4 ? 1 : x > 11 && x < 18 && y > 2 && y < 9 ? .5 : y > 12 && y < 18 && x > 1 && x < 18 ? (x - 1) / 17 : 0;
    return 0;
  });
}
export const parseKernel = (s) => { const k = s.replace(/−/g, '-').split(/[\s,]+/).filter(Boolean).map(Number); return k.length === 9 && k.every((v) => Number.isFinite(v) && Math.abs(v) <= 99) ? k : null; };

export default {
  id: 'convolution',
  tagline: 'Slide nine numbers over a picture. Which nine you choose decides what the picture turns into.',
  depths: {
    intuition: `<p>The picture is a grid of numbers: 0 is empty and 1 is full ink. The small outlined window looks at nine pixels at a time. It multiplies each pixel by the number in the same place in the <b>kernel</b>, adds the nine results, and writes one number to the output. Then it moves along and does it again.</p>
      <p>With negative numbers on the left and matching positive ones on the right, a flat area cancels to zero. Only a change from left to right leaves something behind, so the output lights up at vertical edges.</p>
      <p>The same nine numbers are used everywhere. A pattern learned in one corner is therefore recognised in every corner. Here you choose the numbers. In the next lab the network finds its own.</p>`,
    mechanics: `<ul><li><b>Stride</b> is how far the window jumps. Stride 2 roughly halves the output’s width and height.</li><li><b>Padding</b> adds a border of zeros, so that the window can be centred on edge pixels. Padding 1 with a 3×3 kernel keeps the size.</li><li><b>ReLU</b> replaces negative responses with 0. For an edge kernel, it keeps changes in one direction, such as empty to ink from left to right, and drops the opposite ones.</li><li><b>Max pooling</b> keeps the largest value in each 2×2 block. It shrinks the map and makes it care less about exact position.</li></ul>
      <p>A 3×3 kernel has 9 weights, or 10 with a bias. A fully connected layer from this 20×20 picture to an 18×18 output would need 129,600.</p>`,
    maths: `<p>For input X, kernel K, stride s and padding p (X is 0 outside the picture, and k = 3 is the kernel’s width):</p><p class="eq">Y[r, c] = Σ<sub>i=0..2</sub> Σ<sub>j=0..2</sub> K[i, j] · X[s·r + i − p, s·c + j − p]</p>
      <p>The output has this many rows and columns:</p><p class="eq">out = ⌊(n + 2p − k) / s⌋ + 1</p>
      <p>Strictly, this is <i>cross-correlation</i>. Textbook convolution flips the kernel first. Deep learning libraries skip the flip, because learned weights would simply come out flipped.</p>`,
  },
  code: `
import torch, torch.nn.functional as F

image  = torch.rand(1, 1, 20, 20)            # batch, channels, height, width
kernel = torch.tensor([[-1., 0., 1.],
                       [-2., 0., 2.],
                       [-1., 0., 1.]]).view(1, 1, 3, 3)

out = F.conv2d(image, kernel, stride=1, padding=0)   # 1, 1, 18, 18
out = F.relu(out)                                    # optional, as in the switches
out = F.max_pool2d(out, 2)                           # optional: 1, 1, 9, 9`,
  experiments: [
    { id: 'own', text: 'Type your own edge finder: a kernel that is not a preset, with weights that add up to 0.' },
    { id: 'same', text: 'Make the output exactly 20×20, the size of the input.' },
    { id: 'small', text: 'Shrink the output to 5×5 or smaller.' },
    { id: 'dead', text: 'Break it: with ReLU on, find a kernel that gives an all-zero output from a picture that is not blank.' },
  ],
  mount({ stage, ui, achieve }) {
    const pIn = ui.panel(stage, 'Input picture', { note: 'Press and drag to move the window, or switch Dragging to Draws and make your own picture.' });
    const pOut = ui.panel(stage, 'Output', { note: 'Orange is positive, blue is negative; the strongest value gets full colour. Point at a cell to see where it came from.' });
    const pSum = ui.panel(stage, 'This position', { wide: true });

    let img, kernel, at = { r: 7, c: 7 }, out, shown, g = ui.group('Picture');
    const pic = ui.select({ key: 'pic', label: 'Start from', options: [['digit', 'Digit'], ['house', 'House'], ['shapes', 'Shapes'], ['blank', 'Blank']], parent: g }, () => { img = picture(pic.value); if (pic.value === 'blank') tool.set('draw'); update(); });
    const tool = ui.select({ key: 'tool', label: 'Dragging', options: [['move', 'Moves'], ['draw', 'Draws'], ['erase', 'Erases']], parent: g });
    g = ui.group('Kernel');
    const preset = ui.select({ key: 'preset', label: 'Preset', options: [...Object.keys(PRESETS), 'My own'], parent: g }, (v) => { if (PRESETS[v]) { kernel = [...PRESETS[v]]; typed.set(kernel.join(' '), true); update(); } });
    const typed = ui.text({ key: 'k', label: 'Weights, row by row', value: PRESETS['Vertical edges'].join(' '), maxLength: 80, hint: 'Nine numbers. You can also edit the grid.', parent: g }, (v) => { const k = parseKernel(v); if (k) { kernel = k; own(); } });
    g = ui.group('Window');
    const stride = ui.slider({ key: 'stride', label: 'Stride', min: 1, max: 4, step: 1, value: 1, parent: g }, () => update());
    const pad = ui.slider({ key: 'pad', label: 'Padding', min: 0, max: 2, step: 1, value: 0, parent: g }, () => update());
    const slide = ui.toggle({ key: 'slide', label: 'Slide by itself', value: !ui.reducedMotion(), parent: g });
    const where = ui.slider({ label: 'Position', min: 0, max: 1, step: .002, value: .4, format: () => `${at.r + 1}, ${at.c + 1}`, parent: g }, (v) => { slide.set(false); at = cell(v * (out.n ** 2 - 1)); paint(); });
    g = ui.group('After the convolution');
    const relu = ui.toggle({ key: 'relu', label: 'ReLU: drop negatives', parent: g }, () => update());
    const pool = ui.toggle({ key: 'pool', label: 'Max pool 2×2', parent: g }, () => update());

    img = picture(pic.value); kernel = parseKernel(typed.value) ?? [...PRESETS['Vertical edges']];
    const cell = (i) => { i = Math.round(i); return { r: Math.floor(i / out.n), c: i % out.n }; };
    const own = () => { preset.set('My own', true); update(); };

    const inCv = ui.canvas(pIn, { label: 'Input picture with the current window outlined', height: (w) => Math.min(w, 380), draw(c, w, h) {
      const n = N + 2 * pad.value, s = Math.min(w, h) / n, o = pad.value * s;
      c.strokeStyle = color.get('line'); c.setLineDash([4, 4]); if (pad.value) c.strokeRect(.5, .5, n * s - 1, n * s - 1); c.setLineDash([]);
      paintImage(c, (i) => .04 + .96 * img[i], N, N, o, o, N * s, N * s);
      c.strokeStyle = color.get('pos'); c.lineWidth = 3; c.strokeRect(at.c * stride.value * s + 1.5, at.r * stride.value * s + 1.5, 3 * s - 3, 3 * s - 3);
    }, onPointer(e) {
      if (!e.down || e.type === 'leave') return;
      const n = N + 2 * pad.value, s = Math.min(inCv.w, inCv.h) / n, x = e.x / s, y = e.y / s;
      if (tool.value === 'move') { slide.set(false); const f = (v) => Math.max(0, Math.min(out.n - 1, Math.round((v - 1.5) / stride.value))); at = { r: f(y), c: f(x) }; paint(); return; }
      const px = x - pad.value, py = y - pad.value;
      for (let i = 0; i < N * N; i++) { const d = Math.hypot(i % N + .5 - px, Math.floor(i / N) + .5 - py); if (tool.value === 'draw') img[i] = Math.max(img[i], Math.min(1, 1.6 - d)); else if (d < 1.6) img[i] = 0; }
      update();
    } });
    const outCv = ui.canvas(pOut, { label: 'Output of the convolution', height: (w) => Math.min(w, 380), draw(c, w, h) {
      const s = Math.min(w, h) / shown.n, mx = shown.data.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6), k = pool.value ? 2 : 1;
      paintImage(c, (i) => shown.data[i] / mx, shown.n, shown.n, 0, 0, shown.n * s, shown.n * s, 'diverge');
      c.strokeStyle = color.get('line'); c.lineWidth = 1; c.strokeRect(.5, .5, shown.n * s - 1, shown.n * s - 1);
      const pr = Math.floor(at.r / k), pc = Math.floor(at.c / k); if (pr >= shown.n || pc >= shown.n) return; // pooling dropped this one
      c.strokeStyle = color.get('ink'); c.lineWidth = 2; c.strokeRect(pc * s + 1, pr * s + 1, s - 2, s - 2);
    }, onPointer(e) {
      if (e.type === 'leave') return;
      const s = Math.min(outCv.w, outCv.h) / shown.n, k = pool.value ? 2 : 1, f = (v) => Math.max(0, Math.min(out.n - 1, Math.floor(v / s) * k));
      slide.set(false); at = { r: f(e.y), c: f(e.x) }; paint();
    } });
    const size = ui.stats(pOut, ['size', 'smallest', 'largest']); size.el.style.marginTop = '12px';

    // The kernel is edited in place, between the pixels it multiplies and their products.
    const inputs = PRESETS.Blur.map((_, i) => ui.el('input', { type: 'number', step: 'any', 'aria-label': `Kernel row ${Math.floor(i / 3) + 1} column ${i % 3 + 1}`, style: 'width:100%;min-width:0;height:44px;text-align:center;border:0;font:600 14px ui-monospace,Menlo,monospace;border-radius:0;padding:0;appearance:textfield;-moz-appearance:textfield', oninput(e) { const v = e.target.valueAsNumber; if (Number.isFinite(v) && Math.abs(v) <= 99) { kernel[i] = v; typed.set(kernel.join(' '), true); own(); } } }));
    const grid = (cells, title, tail) => ui.el('div', { style: 'flex:1 1 130px;max-width:210px' }, ui.el('div', { style: 'font-size:13.5px;color:var(--muted);margin-bottom:4px' }, title), ui.el('div', { style: 'display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--line);border:1px solid var(--line)' }, cells), tail);
    const cells = () => Array.from({ length: 9 }, () => ui.el('div', { class: 'mono', style: 'height:44px;display:grid;place-items:center;font-size:14px' }));
    const seen = cells(), prod = cells(), total = ui.el('p', { class: 'mono', style: 'margin-top:12px;font-size:15px;overflow-wrap:anywhere' });
    pSum.append(ui.el('div', { style: 'display:flex;flex-wrap:wrap;gap:12px 26px;margin-top:8px' }, grid(seen, 'Pixels in the window'), grid(inputs, '× kernel (edit me)'), grid(prod, '= products')), total);
    const tint = (n, rgb, t) => { n.style.background = `rgb(${rgb})`; n.style.color = contrast(rgb); if (t != null) n.textContent = t; };

    function paint() {
      const p = patch(img, N, at.r * stride.value - pad.value, at.c * stride.value - pad.value), q = p.map((v, i) => v * kernel[i]), mk = Math.max(...kernel.map(Math.abs), 1e-6), s = q.reduce((a, b) => a + b, 0);
      p.forEach((v, i) => { tint(seen[i], color.seqRGB(v), fmt(v, 2)); tint(prod[i], color.divergeRGB(q[i] / mk * .8), fmt(q[i], 2)); tint(inputs[i], color.divergeRGB(kernel[i] / mk * .8)); if (document.activeElement !== inputs[i]) inputs[i].value = kernel[i]; });
      total.textContent = `sum = ${fmt(Math.abs(s) < 1e-6 ? 0 : s)}${relu.value ? `, after ReLU = ${fmt(Math.max(0, s))}` : ''}  →  output row ${at.r + 1}, column ${at.c + 1}${!pool.value ? '' : Math.max(at.r, at.c) >= 2 * shown.n ? ', dropped by pooling: no full 2×2 block here' : ', then the largest of its 2×2 block is kept'}`;
      where.set((at.r * out.n + at.c) / Math.max(1, out.n ** 2 - 1), true); inCv.redraw(); outCv.redraw();
    }
    let touched = false;
    function update() {
      out = convolve(img, N, kernel, stride.value, pad.value); if (relu.value) out.data = out.data.map((v) => Math.max(0, v));
      shown = pool.value ? pool2(out.data, out.n) : out;
      at = { r: Math.min(at.r, out.n - 1), c: Math.min(at.c, out.n - 1) };
      size.set({ size: `${shown.n}×${shown.n}`, smallest: Math.min(...shown.data), largest: Math.max(...shown.data) }); paint();
      if (touched) {
        const ink = img.some((v) => v > .1);
        if (preset.value === 'My own' && kernel.some((v) => v) && Math.abs(kernel.reduce((a, b) => a + b, 0)) < .001 && !Object.values(PRESETS).some((p) => p.every((v, i) => v === kernel[i]))) achieve('own');
        if (shown.n === N) achieve('same');
        if (shown.n <= 5) achieve('small');
        if (relu.value && ink && shown.data.every((v) => v === 0)) achieve('dead');
      }
      touched = true;
    }
    update();
    let wait = 0;
    ui.frames((dt) => { if (!slide.value || (wait += dt) < 110) return; wait = 0; at = cell((at.r * out.n + at.c + 1) % out.n ** 2); paint(); });
  },
};
