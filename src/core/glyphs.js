// Synthetic handwriting: digits built from pen strokes, bent and slanted at random. No real people's writing is used.
import { color } from './ui.js';

const arc = (cx, cy, rx, ry, from, to, n = 14) => Array.from({ length: n + 1 }, (_, i) => { const a = (from + (to - from) * i / n) * Math.PI / 180; return [cx + rx * Math.cos(a), cy + ry * Math.sin(a)]; });
// Each digit has a few common ways of writing it. Points are [x, y] in a unit box, y downwards; angles are clockwise from the right.
const SHAPES = [
  [() => [arc(.5, .5, .36, .46, -90, 270, 22)]],
  [() => [[[.5, .05], [.5, .95]]], () => [[[.3, .27], [.52, .05], [.52, .95]]], () => [[[.3, .27], [.52, .05], [.52, .95]], [[.26, .95], [.78, .95]]]],
  [() => [[...arc(.48, .3, .32, .25, -165, 35), [.14, .95], [.88, .95]]], () => [[...arc(.48, .28, .3, .23, -150, 50), [.3, .8], ...arc(.26, .85, .1, .09, -60, -330, 8), [.5, .87], [.9, .93]]]],
  [() => [[...arc(.45, .27, .3, .22, -150, 90), ...arc(.45, .71, .35, .24, -90, 150)]], () => [[[.18, .05], [.8, .05], [.45, .4], ...arc(.45, .68, .34, .27, -80, 145)]]],
  [() => [[[.68, .95], [.68, .05], [.1, .66], [.92, .66]]], () => [[[.24, .05], [.16, .55], [.88, .55]], [[.68, .2], [.66, .95]]], () => [[[.4, .05], [.1, .62], [.9, .62]], [[.62, .38], [.6, .95]]]],
  [() => [[[.8, .05], [.28, .05], [.23, .44], ...arc(.45, .66, .34, .28, -125, 145)]], () => [[[.26, .07], [.22, .45], ...arc(.45, .66, .34, .28, -125, 145)], [[.26, .07], [.82, .05]]]],
  [() => [[[.7, .05], [.42, .2], [.22, .48], ...arc(.48, .69, .3, .26, 180, -180, 20)]], () => [[...arc(.62, .52, .45, .48, -90, -180, 8), ...arc(.47, .7, .3, .25, 180, -180, 20)]]],
  [() => [[[.14, .06], [.86, .06], [.4, .95]]], () => [[[.14, .06], [.86, .06], [.42, .95]], [[.34, .5], [.76, .5]]], () => [[[.14, .2], [.16, .06], [.86, .06], [.56, .5], [.46, .95]]]],
  [() => [arc(.5, .27, .25, .22, 90, 450, 18), arc(.5, .72, .32, .24, -90, 270, 18)], () => [[...arc(.5, .28, .27, .23, -30, -250, 12), ...arc(.5, .73, .3, .22, -60, 230, 14), [.72, .2]]]],
  [() => [[...arc(.48, .3, .29, .25, 0, 360, 20), [.77, .3], [.72, .95]]], () => [[...arc(.48, .3, .29, .25, 0, 360, 20), ...arc(.4, .45, .37, .48, 0, 110, 8)]]],
];

/** Centre strokes and scale the longer side to `extent` of the image, exactly as drawings are treated too. */
export function fitStrokes(strokes, extent = .72, dx = 0, dy = 0) {
  const pts = strokes.flat(); if (!pts.length) return [];
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), k = extent / Math.max(x1 - x0, y1 - y0, 1e-3);
  return strokes.map((s) => s.map(([x, y]) => [.5 + dx + (x - (x0 + x1) / 2) * k, .5 + dy + (y - (y0 + y1) / 2) * k]));
}

/** Draw strokes (unit box) as an n×n greyscale image, 0 = paper, 1 = ink. `pen` is the line width as a fraction of the image. */
export function renderStrokes(strokes, n, pen = .1) {
  const out = new Float32Array(n * n), rad = pen * n / 2;
  for (const s of strokes) for (let i = 0; i < Math.max(1, s.length - 1); i++) {
    const [ax, ay] = s[i].map((v) => v * n), [bx, by] = (s[i + 1] ?? s[i]).map((v) => v * n), dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy || 1e-9, m = rad + 1;
    for (let y = Math.max(0, Math.floor(Math.min(ay, by) - m)); y < Math.min(n, Math.max(ay, by) + m); y++)
      for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - m)); x < Math.min(n, Math.max(ax, bx) + m); x++) {
        const px = x + .5, py = y + .5, t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2));
        const v = Math.max(0, Math.min(1, rad + .5 - Math.hypot(px - ax - t * dx, py - ay - t * dy)));
        if (v > out[y * n + x]) out[y * n + x] = v;
      }
  }
  return out;
}

/** Random strokes for one digit. wild 0 is textbook, 1 is messy. */
export function digitStrokes(d, r, wild = 1) {
  const u = (a) => (r() * 2 - 1) * a * wild, shear = u(.32), rot = u(.16), wide = 1 + u(.25), c = Math.cos(rot), s = Math.sin(rot);
  const w = [u(.05), u(.05), r() * 6.28, r() * 6.28], f = [3 + r() * 3, 3 + r() * 3];
  return r.pick(SHAPES[d])().map((line) => line.map(([x, y]) => {
    x += w[0] * Math.sin(f[0] * y + w[2]); y += w[1] * Math.sin(f[1] * x + w[3]);
    x = (x - .5) * wide - shear * (y - .5); y -= .5;
    return [c * x - s * y, s * x + c * y];
  }));
}
export function digit(d, r, n, wild = 1) {
  return renderStrokes(fitStrokes(digitStrokes(d, r, wild), .74 + (r() - .5) * .14 * wild, (r() - .5) * .08 * wild, (r() - .5) * .08 * wild), n, .1 + (r() - .5) * .07 * wild);
}
/** → { x: Float32Array(count·n·n), y: labels } with digits in random order. */
export function digitBatch(count, r, n, { wild = 1, only = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] } = {}) {
  const x = new Float32Array(count * n * n), y = [];
  for (let i = 0; i < count; i++) { const d = r.pick(only); y.push(d); x.set(digit(d, r, n, wild), i * n * n); }
  return { x, y };
}

/** Paint an h×w block of numbers. at(i) → value; mode 'seq' (0..1) or 'diverge' (-1..1). */
export function paintImage(g, at, h, w, x, y, W, H, mode = 'seq') {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const cg = c.getContext('2d'), im = cg.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { const [a, b, d] = mode === 'seq' ? color.seqRGB(at(i)) : color.divergeRGB(at(i)); im.data.set([a, b, d, 255], i * 4); }
  cg.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(c, x, y, W, H);
}
