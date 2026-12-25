// Controls, canvases, charts and the training loop. One instance per mounted lab; dispose() cleans everything up.

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** el('div', { class: 'x', onclick }, child, 'text') */
export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (k === 'html') n.innerHTML = v;
    else n.setAttribute(k, v === true ? '' : v);
  }
  n.append(...kids.flat().filter((k) => k != null));
  return n;
}

// ---------- colour: orange is positive, blue is negative, everywhere ----------
const parse = (s) => s.trim().replace('#', '').match(/../g).map((h) => parseInt(h, 16));
let cache = null;
export const forgetColors = () => { cache = null; };
function palette() {
  if (cache) return cache;
  const s = getComputedStyle(document.documentElement), v = (n) => s.getPropertyValue(n).trim();
  return (cache = { ink: v('--ink'), paper: v('--paper'), panel: v('--panel'), line: v('--line'), muted: v('--muted'), pos: v('--pos'), neg: v('--neg'), good: v('--good'), cat: [0, 1, 2, 3, 4, 5].map((i) => v(`--c${i}`)) });
}
const mix = (a, b, t) => { const A = parse(a), B = parse(b); return A.map((x, i) => Math.round(x + (B[i] - x) * t)); };
export const color = {
  get: (name) => palette()[name] ?? (/^c[0-5]$/.test(name) ? palette().cat[name[1]] : undefined), // also 'c0'..'c5'
                       // 'ink' 'paper' 'panel' 'line' 'muted' 'pos' 'neg' 'good'
  cat: (i) => palette().cat[i % 6],                      // class colours; 0 is blue, 1 is orange
  /** v in -1..1 → [r,g,b]: blue ← panel → orange */
  divergeRGB: (v) => mix(palette().panel, v >= 0 ? palette().pos : palette().neg, Math.min(1, Math.abs(v) || 0)),
  diverge: (v) => `rgb(${color.divergeRGB(v)})`,
  /** v in 0..1 → panel → ink */
  seqRGB: (v) => mix(palette().panel, palette().ink, Math.max(0, Math.min(1, v || 0))),
  seq: (v) => `rgb(${color.seqRGB(v)})`,
};

export const fmt = (v, d = 3) => {
  if (v == null || Number.isNaN(v)) return '–';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  const a = Math.abs(v);
  const s = a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(1) : String(+v.toPrecision(d));
  return s.replace('-', '−');
};

let uid = 0;

/** state: { get(key), set(key, value) } backs shareable URLs. */
export function createUI({ controls, state, say = () => {} }) {
  const disposers = [], canvases = new Set();
  const onDispose = (fn) => disposers.push(fn);
  const saved = (key, fallback, ok = () => true) => { const v = key == null ? null : state.get(key); return v != null && ok(v) ? v : fallback; };

  /** Group following controls under a heading. Returns the group, usable as `parent`. */
  function group(title, parent = controls) {
    const g = el('div', { class: 'group', role: 'group', 'aria-label': title }, el('h3', {}, title));
    parent.append(g); return g;
  }

  /** opts: { key, label, min, max, step, value, log, format, hint, parent } → { value, set(v, silent), el } */
  function slider(o, onChange = () => {}) {
    const id = `c${uid++}`, log = o.log, step = o.step ?? (log ? null : (o.max - o.min) / 100);
    const toPos = (v) => (log ? Math.log(v / o.min) / Math.log(o.max / o.min) * 1000 : v);
    const fromPos = (p) => (log ? o.min * (o.max / o.min) ** (p / 1000) : +p);
    const show = o.format ?? ((v) => fmt(v));
    const api = { value: Math.max(o.min, Math.min(o.max, +saved(o.key, o.value, (v) => v !== '' && Number.isFinite(+v)))) }; // a link may hold a trained value beyond the slider's ends
    const input = el('input', { type: 'range', id, min: log ? 0 : o.min, max: log ? 1000 : o.max, step: log ? 1 : step });
    const out = el('output', { for: id });
    const paint = () => { input.value = toPos(api.value); out.textContent = show(api.value); input.setAttribute('aria-valuetext', show(api.value)); };
    input.addEventListener('input', () => {
      api.value = fromPos(input.value); out.textContent = show(api.value); input.setAttribute('aria-valuetext', show(api.value));
      if (o.key) state.set(o.key, +api.value.toPrecision(5)); onChange(api.value);
    });
    api.set = (v, silent) => { api.value = v; paint(); if (o.key) state.set(o.key, +v.toPrecision(5)); if (!silent) onChange(v); };
    api.el = el('div', { class: 'control' }, el('label', { for: id }, o.label), out, input, o.hint ? el('small', {}, o.hint) : null);
    paint(); (o.parent ?? controls).append(api.el);
    return api;
  }

  /** opts: { key, label, options: ['a'] or [['value','Label']], value, hint, parent }. Up to 4 short options show as buttons. */
  function select(o, onChange = () => {}) {
    const opts = o.options.map((x) => (Array.isArray(x) ? x.map(String) : [String(x), String(x)]));
    const api = { value: String(saved(o.key, o.value ?? opts[0][0], (v) => opts.some((p) => p[0] === String(v)))) };
    const id = `c${uid++}`, seg = opts.length <= 4 && opts.reduce((n, p) => n + p[1].length, 0) <= 30;
    const commit = (v) => { api.value = v; if (o.key) state.set(o.key, v); onChange(v); };
    let paint, body;
    if (seg) {
      const radios = opts.map(([v, t]) => { const r = el('input', { type: 'radio', name: id, value: v, onchange: () => commit(v) }); return { r, l: el('label', {}, r, el('span', {}, t)) }; });
      body = el('div', { class: 'seg', role: 'radiogroup', 'aria-label': o.label }, radios.map((x) => x.l));
      paint = () => radios.forEach(({ r }) => { r.checked = r.value === api.value; });
    } else {
      body = el('select', { id, onchange: () => commit(body.value) }, opts.map(([v, t]) => el('option', { value: v }, t)));
      paint = () => { body.value = api.value; };
    }
    api.set = (v, silent) => { api.value = String(v); paint(); if (o.key) state.set(o.key, api.value); if (!silent) onChange(api.value); };
    api.el = el('div', { class: 'control' }, seg ? el('span', { class: 'label' }, o.label) : el('label', { for: id }, o.label), body, o.hint ? el('small', {}, o.hint) : null);
    paint(); (o.parent ?? controls).append(api.el);
    return api;
  }

  /** opts: { key, label, value, hint, parent } → { value: boolean, set } */
  function toggle(o, onChange = () => {}) {
    const api = { value: String(saved(o.key, o.value ?? false)) === 'true' };
    const input = el('input', { type: 'checkbox', role: 'switch', onchange: () => { api.value = input.checked; if (o.key) state.set(o.key, api.value); onChange(api.value); } });
    input.checked = api.value;
    api.set = (v, silent) => { api.value = input.checked = v; if (o.key) state.set(o.key, v); if (!silent) onChange(v); };
    api.el = el('div', { class: 'control' }, el('label', { class: 'switch' }, input, el('span', {}, o.label)), o.hint ? el('small', {}, o.hint) : null);
    (o.parent ?? controls).append(api.el);
    return api;
  }

  /** opts: { key, label, value, rows, maxLength, hint, parent } → { value, set } */
  function text(o, onChange = () => {}) {
    const id = `c${uid++}`, api = { value: String(saved(o.key, o.value ?? '')).slice(0, o.maxLength ?? 400) };
    const input = el(o.rows > 1 ? 'textarea' : 'input', { id, rows: o.rows, maxlength: o.maxLength ?? 400, spellcheck: 'false', autocomplete: 'off', oninput: () => { api.value = input.value; if (o.key) state.set(o.key, api.value); onChange(api.value); } });
    input.value = api.value;
    api.set = (v, silent) => { api.value = input.value = v; if (o.key) state.set(o.key, v); if (!silent) onChange(v); };
    api.el = el('div', { class: 'control' }, el('label', { for: id }, o.label), input, o.hint ? el('small', {}, o.hint) : null);
    (o.parent ?? controls).append(api.el);
    return api;
  }

  /** items: [{ label, onClick, primary }] → array of button elements */
  function buttons(items, parent = controls) {
    const bs = items.map((b) => el('button', { type: 'button', class: b.primary ? 'primary' : null, onclick: b.onClick }, b.label));
    parent.append(el('div', { class: 'buttons' }, bs)); return bs;
  }

  /** A titled area of the stage. opts.wide spans the full width. Append content to the returned element. */
  function panel(parent, title, { note, wide } = {}) {
    const p = el('section', { class: wide ? 'panel wide' : 'panel' }, title ? el('h3', {}, title) : null, note ? el('p', { class: 'note' }, note) : null);
    parent.append(p); return p;
  }

  /**
   * A crisp canvas that fills its parent's width.
   * opts: { label (required, describes it to screen readers), height: px or (w)=>px, draw(g, w, h), onPointer({type:'down'|'move'|'up'|'leave', x, y, down}) }
   * → { el, redraw(), w, h }. redraw() is batched to the next frame.
   */
  function canvas(parent, { label, height = 280, draw, onPointer }) {
    const c = el('canvas', { role: 'img', 'aria-label': label }), g = c.getContext('2d');
    const api = { el: c, w: 0, h: 0 };
    let queued = false;
    const paint = () => { queued = false; if (!api.w) return; const d = devicePixelRatio || 1; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, api.w, api.h); g.save(); g.font = '12px ui-monospace, Menlo, Consolas, monospace'; try { draw(g, api.w, api.h); } finally { g.restore(); } };
    api.redraw = () => { if (!queued) { queued = true; requestAnimationFrame(paint); } };
    const fit = () => {
      const w = Math.floor(c.parentElement?.clientWidth ? c.getBoundingClientRect().width : 0); if (!w) return;
      const h = Math.round(typeof height === 'function' ? height(w) : height), d = devicePixelRatio || 1;
      if (w === api.w && h === api.h && c.width === Math.round(w * d)) return;
      api.w = w; api.h = h; c.width = Math.round(w * d); c.height = Math.round(h * d); c.style.height = `${h}px`; paint();
    };
    parent.append(c);
    const ro = new ResizeObserver(fit); ro.observe(c); onDispose(() => ro.disconnect());
    canvases.add(api);
    if (onPointer) {
      c.classList.add('interactive');
      let down = false;
      const send = (type) => (e) => {
        if (type === 'down') { down = true; c.setPointerCapture?.(e.pointerId); }
        if (type === 'up') down = false;
        const b = c.getBoundingClientRect(); onPointer({ type, x: e.clientX - b.left, y: e.clientY - b.top, down });
      };
      c.addEventListener('pointerdown', send('down')); c.addEventListener('pointermove', send('move'));
      c.addEventListener('pointerup', send('up')); c.addEventListener('pointercancel', send('up')); c.addEventListener('pointerleave', send('leave'));
    }
    return api;
  }

  /** Grid of numbers. opts: { label, rows, cols, mode:'diverge'|'seq', max, height, rowLabels, colLabels, values (print numbers), onHover(r,c) } → { set(data, rows, cols), redraw } */
  function heatmap(parent, o) {
    let data = [], rows = o.rows ?? 1, cols = o.cols ?? 1, labels = { r: o.rowLabels, c: o.colLabels };
    const left = () => (labels.r ? 12 + 7.3 * Math.max(1, ...labels.r.map((s) => String(s).length)) : 0), top = () => (labels.c ? 18 : 0);
    const cv = canvas(parent, {
      label: o.label, height: o.height ?? ((w) => Math.min(360, Math.max(rows * 8, (w - left()) / cols * rows)) + top()),
      draw(g, w, h) {
        const L = left(), T = top(), cw = (w - L) / cols, ch = (h - T) / rows;
        const mx = o.max ?? (data.length ? data.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9) : 1);
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
          const v = (data[r * cols + c] ?? 0) / mx, rgb = o.mode === 'seq' ? color.seqRGB(v) : color.divergeRGB(v);
          g.fillStyle = `rgb(${rgb})`; g.fillRect(L + c * cw, T + r * ch, Math.ceil(cw) - (cw > 8 ? 1 : 0), Math.ceil(ch) - (ch > 8 ? 1 : 0));
          const t = o.values && ch > 14 ? fmt(data[r * cols + c], 2) : '';
          if (t && g.measureText(t).width < cw - 4) { g.fillStyle = contrast(rgb); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(t, L + (c + .5) * cw, T + (r + .5) * ch); }
        }
        g.fillStyle = color.get('muted'); g.textBaseline = 'middle'; g.textAlign = 'right';
        labels.r?.forEach((s, r) => ch > 9 && g.fillText(s, L - 6, T + (r + .5) * ch));
        g.textAlign = 'center'; labels.c?.forEach((s, c) => cw > 7.3 * String(s).length && g.fillText(s, L + (c + .5) * cw, 8));
      },
      onPointer: o.onHover && ((e) => { const c = Math.floor((e.x - left()) / (cv.w - left()) * cols), r = Math.floor((e.y - top()) / (cv.h - top()) * rows); const ok = e.type !== 'leave' && r >= 0 && c >= 0 && r < rows && c < cols; o.onHover(ok ? r : -1, ok ? c : -1); }),
    });
    cv.set = (d, r = rows, c = cols, rl, cl) => { data = d; rows = r; cols = c; if (rl) labels.r = rl; if (cl) labels.c = cl; cv.redraw(); };
    return cv;
  }

  /** Live line chart. opts: { label, series: ['loss'] or [{name,color}], height, min, max, log, unit: 'steps' } → { push({loss: 1}), clear() } */
  function chart(parent, o) {
    const series = o.series.map((s, i) => ({ name: s.name ?? s, color: s.color, i, ys: [], xs: [] }));
    let n = 0, skip = 1;
    const col = (s) => (s.color ? color.get(s.color) ?? s.color : color.cat(s.i));
    /** Legend entries placed left to right, wrapping on narrow screens. */
    const legend = (w) => {
      let x = 44, rows = 1;
      const items = series.map((s) => { const t = `${s.name} ${fmt(s.ys.at(-1))}`, need = 30 + Math.max(t.length, s.name.length + 7) * 7.3; if (x > 44 && x + need > w) { x = 44; rows++; } const it = { s, t, x, y: 11 + (rows - 1) * 15 }; x += need; return it; });
      return { items, rows };
    };
    const cv = canvas(parent, { label: o.label, height: o.height ?? 170, draw(g, w, h) {
      const all = series.flatMap((s) => s.ys).filter(Number.isFinite), T = 8 + 15 * legend(w).rows, B = h - 18, L = 44, R = w - 8;
      let lo = o.min ?? (all.length ? Math.min(...all) : 0), hi = o.max ?? (all.length ? Math.max(...all) : 1);
      if (o.log) { lo = Math.max(lo, 1e-6); hi = Math.max(hi, lo * 1.01); } else if (o.min == null && lo > 0) lo = 0;
      if (hi - lo < 1e-9) hi = lo + 1;
      const Y = (v) => { const t = o.log ? Math.log(Math.max(v, 1e-6) / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo); return B - Math.max(0, Math.min(1, t)) * (B - T); };
      g.strokeStyle = color.get('line'); g.fillStyle = color.get('muted'); g.textBaseline = 'middle'; g.textAlign = 'right'; g.lineWidth = 1;
      for (const t of [0, .5, 1]) { const v = o.log ? lo * (hi / lo) ** t : lo + (hi - lo) * t, y = Y(v); g.beginPath(); g.moveTo(L, y); g.lineTo(R, y); g.stroke(); g.fillText(fmt(v, 2), L - 6, y); }
      g.fillText(`${n} ${o.unit ?? 'steps'}`, R, h - 6);
      g.textAlign = 'left'; g.lineWidth = 2; g.lineJoin = 'round';
      for (const { s, t, x, y } of legend(w).items) {
        g.fillStyle = col(s); g.fillRect(x, y - 5, 9, 9); g.fillStyle = color.get('ink'); g.fillText(t, x + 14, y);
        g.strokeStyle = col(s); g.beginPath(); s.ys.forEach((v, i) => g.lineTo(L + (n > 1 ? s.xs[i] / n : 0) * (R - L), Y(v))); g.stroke();
      }
    } });
    cv.push = (row) => {
      n++; if (n % skip) { cv.redraw(); return; }
      for (const s of series) if (row[s.name] != null) { s.ys.push(row[s.name]); s.xs.push(n); }
      if (series.some((s) => s.ys.length > 600)) { skip *= 2; for (const s of series) { s.ys = s.ys.filter((_, i) => i % 2); s.xs = s.xs.filter((_, i) => i % 2); } }
      cv.redraw();
    };
    cv.clear = () => { n = 0; skip = 1; series.forEach((s) => { s.ys = []; s.xs = []; }); cv.redraw(); };
    return cv;
  }

  /** Row of live figures. names → { set({ name: value }) } */
  function stats(parent, names) {
    const cells = {}; const row = el('dl', { class: 'stats' });
    for (const n of names) { cells[n] = el('dd', {}, '–'); row.append(el('div', {}, el('dt', {}, n), cells[n])); }
    parent.append(row);
    return { el: row, set(v) { for (const k in v) { const s = typeof v[k] === 'number' ? fmt(v[k]) : v[k]; if (cells[k].textContent !== s) cells[k].textContent = s; } } };
  }

  /** Call fn(dtMs) every frame until disposed. → { stop(), start() } */
  function frames(fn) {
    let id = 0, last = 0;
    const tick = (t) => { id = requestAnimationFrame(tick); fn(Math.min(100, t - last || 16)); last = t; };
    const api = { start() { if (!id) id = requestAnimationFrame(tick); }, stop() { cancelAnimationFrame(id); id = 0; } };
    api.start(); onDispose(api.stop); return api;
  }

  /**
   * Train / Pause / Step / Restart buttons around a time-sliced loop.
   * opts: { step() → loss (one training step), onFrame() (redraw after a slice), restart() (new weights), autoplay = true, maxSteps, parent, stepsPerFrame = 2 }
   * A Speed control is included: Slow is about 8 steps a second, Normal is stepsPerFrame each frame, Fast fills 12 ms a frame.
   * Choose stepsPerFrame so that at Normal the interesting part of learning takes 5 to 20 seconds
   * → { playing, steps, play(), pause(), restart() }. Stops with advice if the loss is not finite.
   */
  function trainer(o) {
    const api = { playing: false, steps: 0 };
    const one = () => {
      const loss = o.step(); api.steps++;
      if (loss != null && !Number.isFinite(loss)) { api.pause(); say('Training diverged: the loss is no longer a number. Lower the learning rate, then restart.'); return false; }
      if (o.maxSteps && api.steps >= o.maxSteps) { api.pause(); return false; }
      return true;
    };
    const [play, step] = buttons([
      { label: 'Train', primary: true, onClick: () => (api.playing ? api.pause() : api.play()) },
      { label: 'Step', onClick: () => { api.pause(); one(); o.onFrame?.(); } },
      { label: 'Restart', onClick: () => api.restart() }], o.parent);
    const speed = select({ key: 'speed', label: 'Speed', options: [['slow', 'Slow'], ['normal', 'Normal'], ['fast', 'Fast']], value: 'normal', parent: o.parent });
    let since = 0;
    const paint = () => { play.textContent = api.playing ? 'Pause' : 'Train'; play.setAttribute('aria-pressed', api.playing); };
    api.stepButton = step;
    api.play = () => { if (o.maxSteps && api.steps >= o.maxSteps) api.steps = 0; api.playing = true; paint(); };
    api.pause = () => { api.playing = false; paint(); };
    api.restart = () => { api.steps = 0; say(''); o.restart?.(); o.onFrame?.(); };
    frames((dt) => {
      if (!api.playing || document.hidden) return;
      if (speed.value === 'slow') { since += dt; if (since < 120) return; since = 0; }
      const most = { slow: 1, normal: o.stepsPerFrame ?? 2, fast: 1000 }[speed.value];
      const t = performance.now(); let n = 0;
      do { if (!one()) break; } while (++n < most && performance.now() - t < 12);
      o.onFrame?.();
    });
    if (o.autoplay ?? true) api.play();
    return api;
  }

  return {
    el, color, fmt, group, slider, select, toggle, text, buttons, panel, canvas, heatmap, chart, stats, frames, trainer, onDispose, reducedMotion,
    redrawAll: () => canvases.forEach((c) => c.redraw()),
    dispose() { disposers.splice(0).forEach((f) => f()); canvases.clear(); },
  };
}
export const contrast = ([r, g, b]) => (r * 0.299 + g * 0.587 + b * 0.114 > 140 ? '#10201c' : '#ffffff');
