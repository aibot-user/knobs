// A small tensor library with reverse-mode autograd. Everything the labs train runs on this file.

// ---------- seeded randomness ----------
export function rng(seed = 1) {
  let a = (seed >>> 0) + 0x6d2b79f5;
  const next = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.normal = () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next());
  next.int = (n) => Math.floor(next() * n);
  next.pick = (xs) => xs[next.int(xs.length)];
  next.shuffle = (xs) => {
    const o = [...xs];
    for (let i = o.length - 1; i > 0; i--) { const j = next.int(i + 1); [o[i], o[j]] = [o[j], o[i]]; }
    return o;
  };
  return next;
}

const size = (shape) => shape.reduce((a, b) => a * b, 1);
let gradEnabled = true;
/** Run fn without recording a graph (use it for inference). */
export function noGrad(fn) {
  const was = gradEnabled; gradEnabled = false;
  try { return fn(); } finally { gradEnabled = was; }
}

export class Tensor {
  constructor(data, shape, requiresGrad = false) {
    this.data = data instanceof Float32Array ? data : Float32Array.from(data);
    this.shape = shape ?? [this.data.length];
    if (size(this.shape) !== this.data.length) throw new Error(`shape [${this.shape}] does not fit ${this.data.length} values`);
    this.requiresGrad = requiresGrad;
    this.grad = null;
    this.parents = [];
    this.back = null;
  }
  get size() { return this.data.length; }
  item() { return this.data[0]; }
  g() { return (this.grad ??= new Float32Array(this.data.length)); }
  /** Fill in .grad for every tensor this scalar depends on. */
  backward() {
    if (this.size !== 1) throw new Error('backward() needs a scalar');
    const order = [], seen = new Set(), stack = [[this, 0]];
    seen.add(this);
    while (stack.length) {
      const top = stack[stack.length - 1];
      if (top[1] < top[0].parents.length) {
        const p = top[0].parents[top[1]++];
        if (p.requiresGrad && !seen.has(p)) { seen.add(p); stack.push([p, 0]); }
      } else { order.push(top[0]); stack.pop(); }
    }
    this.g()[0] = 1;
    for (let i = order.length - 1; i >= 0; i--) order[i].back?.();
  }
  add(b) { return add(this, b); }
  sub(b) { return add(this, mul(b, -1)); }
  mul(b) { return mul(this, b); }
  matmul(b) { return matmul(this, b); }
  relu() { return relu(this); }
  tanh() { return tanh(this); }
  sigmoid() { return sigmoid(this); }
  gelu() { return gelu(this); }
  reshape(...s) { return reshape(this, s.flat()); }
  transpose() { return transpose(this); }
  sum() { return sum(this); }
  mean() { return mean(this); }
}

export const tensor = (data, shape, requiresGrad = false) => new Tensor(Array.isArray(data) ? data.flat(Infinity) : data, shape ?? shapeOf(data), requiresGrad);
function shapeOf(d) { const s = []; while (Array.isArray(d)) { s.push(d.length); d = d[0]; } return s.length ? s : [d.length]; }
export const zeros = (shape, rg = false) => new Tensor(new Float32Array(size(shape)), shape, rg);
export const randn = (shape, r, std = 1, rg = false) => new Tensor(Float32Array.from({ length: size(shape) }, () => r.normal() * std), shape, rg);
const wrap = (x) => (x instanceof Tensor ? x : new Tensor([x], [1]));

/** Make an op result. `back` receives the output and must add into the parents' gradients. */
export function op(data, shape, parents, back) {
  const out = new Tensor(data, shape);
  if (gradEnabled && parents.some((p) => p.requiresGrad)) {
    out.requiresGrad = true;
    out.parents = parents;
    out.back = () => { if (out.grad) back(out); }; // no gradient arrived: nothing to pass on
  }
  return out;
}

// ---------- elementwise with broadcasting ----------
function broadcast(a, b) {
  const n = Math.max(a.length, b.length), out = [];
  for (let i = 0; i < n; i++) {
    const x = a[a.length - n + i] ?? 1, y = b[b.length - n + i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new Error(`cannot broadcast [${a}] with [${b}]`);
    out.push(Math.max(x, y));
  }
  return out;
}
function indexMap(shape, out) {
  const n = size(out), map = new Int32Array(n), pad = out.length - shape.length;
  const stride = new Array(out.length).fill(0);
  let s = 1;
  for (let i = shape.length - 1; i >= 0; i--) { stride[i + pad] = shape[i] === 1 ? 0 : s; s *= shape[i]; }
  const idx = new Array(out.length).fill(0);
  let pos = 0;
  for (let k = 0; k < n; k++) {
    map[k] = pos;
    for (let d = out.length - 1; d >= 0; d--) {
      idx[d]++; pos += stride[d];
      if (idx[d] < out[d]) break;
      pos -= stride[d] * out[d]; idx[d] = 0;
    }
  }
  return map;
}
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
function binary(a, b, f, da, db) {
  a = wrap(a); b = wrap(b);
  const shape = broadcast(a.shape, b.shape), n = size(shape);
  const ia = same(a.shape, shape) ? null : indexMap(a.shape, shape), ib = same(b.shape, shape) ? null : indexMap(b.shape, shape);
  const out = new Float32Array(n), A = a.data, B = b.data;
  for (let i = 0; i < n; i++) out[i] = f(A[ia ? ia[i] : i], B[ib ? ib[i] : i]);
  return op(out, shape, [a, b], (o) => {
    const G = o.grad;
    if (a.requiresGrad) { const g = a.g(); for (let i = 0; i < n; i++) { const p = ia ? ia[i] : i; g[p] += G[i] * da(A[p], B[ib ? ib[i] : i]); } }
    if (b.requiresGrad) { const g = b.g(); for (let i = 0; i < n; i++) { const q = ib ? ib[i] : i; g[q] += G[i] * db(A[ia ? ia[i] : i], B[q]); } }
  });
}
export const add = (a, b) => binary(a, b, (x, y) => x + y, () => 1, () => 1);
export const mul = (a, b) => binary(a, b, (x, y) => x * y, (x, y) => y, (x) => x);

function unary(a, f, df) {
  const n = a.size, out = new Float32Array(n), A = a.data;
  for (let i = 0; i < n; i++) out[i] = f(A[i]);
  return op(out, a.shape, [a], (o) => { const g = a.g(), G = o.grad; for (let i = 0; i < n; i++) g[i] += G[i] * df(A[i], out[i]); });
}
export const relu = (a) => unary(a, (x) => (x > 0 ? x : 0), (x) => (x > 0 ? 1 : 0));
export const leakyRelu = (a, k = 0.1) => unary(a, (x) => (x > 0 ? x : k * x), (x) => (x > 0 ? 1 : k));
export const tanh = (a) => unary(a, Math.tanh, (x, y) => 1 - y * y);
export const sigmoid = (a) => unary(a, (x) => 1 / (1 + Math.exp(-x)), (x, y) => y * (1 - y));
export const exp = (a) => unary(a, Math.exp, (x, y) => y);
export const log = (a) => unary(a, (x) => Math.log(Math.max(x, 1e-12)), (x) => 1 / Math.max(x, 1e-12));
export const square = (a) => unary(a, (x) => x * x, (x) => 2 * x);
const S2PI = Math.sqrt(2 / Math.PI);
export const gelu = (a) => unary(a, // tanh approximation, as in GPT-2
  (x) => 0.5 * x * (1 + Math.tanh(S2PI * (x + 0.044715 * x ** 3))),
  (x) => { const t = Math.tanh(S2PI * (x + 0.044715 * x ** 3)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * S2PI * (1 + 0.134145 * x * x); });

// ---------- shape ----------
export function reshape(a, shape) {
  shape = [...shape];
  const k = shape.indexOf(-1);
  if (k >= 0) shape[k] = a.size / -size(shape);
  return op(a.data, shape, [a], (o) => { const g = a.g(); for (let i = 0; i < g.length; i++) g[i] += o.grad[i]; });
}
function gather(a, map, shape) {
  const out = new Float32Array(map.length);
  for (let i = 0; i < map.length; i++) out[i] = a.data[map[i]];
  return op(out, shape, [a], (o) => { const g = a.g(); for (let i = 0; i < map.length; i++) g[map[i]] += o.grad[i]; });
}
/** Reorder axes, e.g. permute(x, [0, 2, 1, 3]). */
export function permute(a, axes) {
  const st = new Array(a.shape.length); let s = 1;
  for (let i = a.shape.length - 1; i >= 0; i--) { st[i] = s; s *= a.shape[i]; }
  const shape = axes.map((i) => a.shape[i]), stride = axes.map((i) => st[i]);
  const map = new Int32Array(a.size), idx = shape.map(() => 0);
  for (let k = 0, pos = 0; k < map.length; k++) {
    map[k] = pos;
    for (let d = shape.length - 1; d >= 0; d--) { idx[d]++; pos += stride[d]; if (idx[d] < shape[d]) break; pos -= stride[d] * shape[d]; idx[d] = 0; }
  }
  return gather(a, map, shape);
}
/** Swap the last two axes. */
export function transpose(a) {
  const n = a.shape.length, ax = a.shape.map((_, i) => i);
  [ax[n - 1], ax[n - 2]] = [n - 2, n - 1];
  return permute(a, ax);
}
/** Rows (first axis) by index. This is an embedding lookup. */
export function take(a, ids) {
  const w = a.size / a.shape[0], map = new Int32Array(ids.length * w);
  for (let i = 0; i < ids.length; i++) for (let j = 0; j < w; j++) map[i * w + j] = ids[i] * w + j;
  return gather(a, map, [ids.length, ...a.shape.slice(1)]);
}
/** Slice [from, to) of the last axis. */
export function sliceLast(a, from, to) {
  const w = a.shape.at(-1), n = a.size / w, k = to - from, map = new Int32Array(n * k);
  for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) map[i * k + j] = i * w + from + j;
  return gather(a, map, [...a.shape.slice(0, -1), k]);
}
/** Join along the last axis. */
export function concatLast(ts) {
  const ws = ts.map((t) => t.shape.at(-1)), w = ws.reduce((a, b) => a + b, 0), n = ts[0].size / ws[0];
  const out = new Float32Array(n * w);
  const each = (fn) => { let off = 0; ts.forEach((t, k) => { for (let i = 0; i < n; i++) for (let j = 0; j < ws[k]; j++) fn(t, i * w + off + j, i * ws[k] + j); off += ws[k]; }); };
  each((t, o, i) => { out[o] = t.data[i]; });
  return op(out, [...ts[0].shape.slice(0, -1), w], ts, (o) => { ts.forEach((t) => t.requiresGrad && t.g()); each((t, p, i) => { if (t.requiresGrad) t.grad[i] += o.grad[p]; }); });
}

// ---------- reductions ----------
export function sum(a) {
  let s = 0; for (const v of a.data) s += v;
  return op([s], [1], [a], (o) => { const g = a.g(); for (let i = 0; i < g.length; i++) g[i] += o.grad[0]; });
}
export const mean = (a) => mul(sum(a), 1 / a.size);

// ---------- matrix multiply: [..., n, k] x [k, m] or [..., k, m] ----------
export function matmul(a, b) {
  const n = a.shape.at(-2), k = a.shape.at(-1), m = b.shape.at(-1);
  if (b.shape.at(-2) !== k) throw new Error(`matmul: [${a.shape}] x [${b.shape}]`);
  const batch = size(a.shape.slice(0, -2)), shared = b.shape.length === 2;
  if (!shared && size(b.shape.slice(0, -2)) !== batch) throw new Error(`matmul batch: [${a.shape}] x [${b.shape}]`);
  const out = new Float32Array(batch * n * m), A = a.data, B = b.data;
  for (let t = 0; t < batch; t++) {
    const ao = t * n * k, bo = shared ? 0 : t * k * m, oo = t * n * m;
    for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) {
      const v = A[ao + i * k + p]; if (v === 0) continue;
      const br = bo + p * m, or = oo + i * m;
      for (let j = 0; j < m; j++) out[or + j] += v * B[br + j];
    }
  }
  return op(out, [...a.shape.slice(0, -1), m], [a, b], (o) => {
    const G = o.grad, ga = a.requiresGrad ? a.g() : null, gb = b.requiresGrad ? b.g() : null;
    for (let t = 0; t < batch; t++) {
      const ao = t * n * k, bo = shared ? 0 : t * k * m, oo = t * n * m;
      for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) {
        const br = bo + p * m, or = oo + i * m, v = A[ao + i * k + p];
        if (ga) { let s = 0; for (let j = 0; j < m; j++) s += G[or + j] * B[br + j]; ga[ao + i * k + p] += s; }
        if (gb && v !== 0) for (let j = 0; j < m; j++) gb[br + j] += v * G[or + j];
      }
    }
  });
}

// ---------- softmax family (last axis) ----------
export function softmax(a) {
  const w = a.shape.at(-1), n = a.size / w, out = new Float32Array(a.size), A = a.data;
  for (let i = 0; i < n; i++) {
    let mx = -Infinity, s = 0;
    for (let j = 0; j < w; j++) mx = Math.max(mx, A[i * w + j]);
    for (let j = 0; j < w; j++) s += out[i * w + j] = Math.exp(A[i * w + j] - mx);
    for (let j = 0; j < w; j++) out[i * w + j] /= s;
  }
  return op(out, a.shape, [a], (o) => {
    const g = a.g(), G = o.grad;
    for (let i = 0; i < n; i++) {
      let d = 0; for (let j = 0; j < w; j++) d += G[i * w + j] * out[i * w + j];
      for (let j = 0; j < w; j++) g[i * w + j] += out[i * w + j] * (G[i * w + j] - d);
    }
  });
}
/** Mean cross-entropy of logits [n, classes] against integer targets. Targets below 0 are ignored. */
export function crossEntropy(logits, targets) {
  const w = logits.shape.at(-1), n = logits.size / w, L = logits.data, p = new Float32Array(logits.size);
  let loss = 0, count = 0;
  for (let i = 0; i < n; i++) {
    let mx = -Infinity, s = 0;
    for (let j = 0; j < w; j++) mx = Math.max(mx, L[i * w + j]);
    for (let j = 0; j < w; j++) s += p[i * w + j] = Math.exp(L[i * w + j] - mx);
    for (let j = 0; j < w; j++) p[i * w + j] /= s;
    if (targets[i] >= 0) { loss += Math.log(s) + mx - L[i * w + targets[i]]; count++; }
  }
  count ||= 1;
  return op([loss / count], [1], [logits], (o) => {
    const g = logits.g(), k = o.grad[0] / count;
    for (let i = 0; i < n; i++) if (targets[i] >= 0) for (let j = 0; j < w; j++) g[i * w + j] += k * (p[i * w + j] - (j === targets[i] ? 1 : 0));
  });
}
/** Binary cross-entropy on raw scores; targets are 0..1. */
export function bceLogits(a, y) {
  const n = a.size, A = a.data; let s = 0;
  for (let i = 0; i < n; i++) s += Math.max(A[i], 0) - A[i] * y[i] + Math.log1p(Math.exp(-Math.abs(A[i])));
  return op([s / n], [1], [a], (o) => { const g = a.g(); for (let i = 0; i < n; i++) g[i] += o.grad[0] / n * (1 / (1 + Math.exp(-A[i])) - y[i]); });
}
export const mse = (a, b) => mean(square(add(a, mul(b, -1))));

/** Normalise the last axis to mean 0, variance 1. Scale and shift belong to the LayerNorm layer. */
export function normLast(a, eps = 1e-5) {
  const w = a.shape.at(-1), n = a.size / w, out = new Float32Array(a.size), sd = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let m = 0, v = 0;
    for (let j = 0; j < w; j++) m += a.data[i * w + j]; m /= w;
    for (let j = 0; j < w; j++) v += (a.data[i * w + j] - m) ** 2;
    sd[i] = Math.sqrt(v / w + eps);
    for (let j = 0; j < w; j++) out[i * w + j] = (a.data[i * w + j] - m) / sd[i];
  }
  return op(out, a.shape, [a], (o) => {
    const g = a.g(), G = o.grad;
    for (let i = 0; i < n; i++) {
      let mg = 0, d = 0;
      for (let j = 0; j < w; j++) { mg += G[i * w + j]; d += G[i * w + j] * out[i * w + j]; }
      for (let j = 0; j < w; j++) g[i * w + j] += (G[i * w + j] - mg / w - out[i * w + j] * d / w) / sd[i];
    }
  });
}
export function dropout(a, p, r) {
  if (!p || !gradEnabled) return a;
  return mul(a, new Tensor(Float32Array.from({ length: a.size }, () => (r() < p ? 0 : 1 / (1 - p))), a.shape));
}

// ---------- images: x [batch, channels, h, w], k [out, in, kh, kw] ----------
export function conv2d(x, k, pad = 0) {
  const [B, C, H, W] = x.shape, [O, C2, KH, KW] = k.shape;
  if (C !== C2) throw new Error(`conv2d: ${C} channels into a kernel for ${C2}`);
  const oh = H + 2 * pad - KH + 1, ow = W + 2 * pad - KW + 1, out = new Float32Array(B * O * oh * ow);
  // Visit every (output cell, kernel cell) run that lands inside the image.
  const each = (fn) => {
    for (let b = 0; b < B; b++) for (let o = 0; o < O; o++) for (let c = 0; c < C; c++)
      for (let ky = 0; ky < KH; ky++) for (let kx = 0; kx < KW; kx++) {
        const ki = ((o * C + c) * KH + ky) * KW + kx;
        const x0 = Math.max(0, pad - kx), x1 = Math.min(ow, W + pad - kx);
        for (let y = Math.max(0, pad - ky); y < Math.min(oh, H + pad - ky); y++)
          fn(ki, ((b * O + o) * oh + y) * ow + x0, ((b * C + c) * H + y + ky - pad) * W + x0 + kx - pad, x1 - x0);
      }
  };
  each((ki, oi, xi, n) => { const v = k.data[ki]; for (let i = 0; i < n; i++) out[oi + i] += v * x.data[xi + i]; });
  return op(out, [B, O, oh, ow], [x, k], (o) => {
    const G = o.grad, gx = x.requiresGrad ? x.g() : null, gk = k.requiresGrad ? k.g() : null;
    each((ki, oi, xi, n) => {
      if (gk) { let s = 0; for (let i = 0; i < n; i++) s += G[oi + i] * x.data[xi + i]; gk[ki] += s; }
      if (gx) { const v = k.data[ki]; for (let i = 0; i < n; i++) gx[xi + i] += v * G[oi + i]; }
    });
  });
}
export function maxPool(x, s = 2) {
  const [B, C, H, W] = x.shape, h = Math.floor(H / s), w = Math.floor(W / s), map = new Int32Array(B * C * h * w);
  let n = 0;
  for (let t = 0; t < B * C; t++) for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    let best = -1;
    for (let a = 0; a < s; a++) for (let b = 0; b < s; b++) { const p = (t * H + i * s + a) * W + j * s + b; if (best < 0 || x.data[p] > x.data[best]) best = p; }
    map[n++] = best;
  }
  return gather(x, map, [B, C, h, w]);
}

// ---------- layers: each has params and is called with .f(x) ----------
export class Linear {
  constructor(i, o, r, { bias = true, gain = 1 } = {}) {
    this.w = randn([i, o], r, gain / Math.sqrt(i), true);
    this.b = bias ? zeros([o], true) : null;
  }
  get params() { return this.b ? [this.w, this.b] : [this.w]; }
  f(x) { const y = matmul(x, this.w); return this.b ? add(y, this.b) : y; }
}
export class Embedding {
  constructor(n, d, r, std = 0.1) { this.w = randn([n, d], r, std, true); }
  get params() { return [this.w]; }
  f(ids) { return take(this.w, ids); }
}
export class LayerNorm {
  constructor(d) { this.s = new Tensor(new Float32Array(d).fill(1), [d], true); this.b = zeros([d], true); }
  get params() { return [this.s, this.b]; }
  f(x) { return add(mul(normLast(x), this.s), this.b); }
}
export class Conv {
  constructor(i, o, k, r, pad = 0) { this.w = randn([o, i, k, k], r, Math.sqrt(2 / (i * k * k)), true); this.b = zeros([o, 1, 1], true); this.pad = pad; }
  get params() { return [this.w, this.b]; }
  f(x) { return add(conv2d(x, this.w, this.pad), this.b); }
}

// ---------- optimisers ----------
/** kind: 'sgd' | 'momentum' | 'rmsprop' | 'adam'. Call step() after backward(); it also clears gradients. */
export class Optimizer {
  constructor(params, { kind = 'adam', lr = 0.01, decay = 0, clip = 0 } = {}) {
    Object.assign(this, { params, kind, lr, decay, clip, t: 0 });
    this.m = params.map((p) => new Float32Array(p.size));
    this.v = params.map((p) => new Float32Array(p.size));
  }
  /** Returns the gradient norm before clipping. */
  step() {
    this.t++;
    let norm = 0;
    for (const p of this.params) if (p.grad) for (const g of p.grad) norm += g * g;
    norm = Math.sqrt(norm);
    const k = this.clip && norm > this.clip ? this.clip / norm : 1;
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t;
    this.params.forEach((p, n) => {
      if (!p.grad) return;
      const m = this.m[n], v = this.v[n], w = p.data;
      for (let i = 0; i < w.length; i++) {
        const g = p.grad[i] * k;
        if (this.decay) w[i] -= this.lr * this.decay * w[i];
        if (this.kind === 'sgd') w[i] -= this.lr * g;
        else if (this.kind === 'momentum') { m[i] = 0.9 * m[i] + g; w[i] -= this.lr * m[i]; }
        else if (this.kind === 'rmsprop') { v[i] = 0.99 * v[i] + 0.01 * g * g; w[i] -= this.lr * g / (Math.sqrt(v[i]) + 1e-8); }
        else { m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g; w[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); }
      }
      p.grad = null;
    });
    return norm;
  }
}
