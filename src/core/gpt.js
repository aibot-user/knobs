// A small GPT: pre-norm blocks, causal multi-head attention, GELU MLP, learned positions.
import { Embedding, LayerNorm, Linear, Tensor, add, matmul, mul, noGrad, op, permute, reshape, rng, softmax, transpose } from './engine.js';

// ---------- the same maths as engine.js, fused and unrolled, because these run on every token of every step ----------
/** x W + b in one operation, four inputs at a time. */
class Dense extends Linear {
  f(x) {
    const w = this.w, b = this.b, [k, m] = w.shape, N = x.size / k, k4 = k - (k % 4), X = x.data, W = w.data, out = new Float32Array(N * m);
    for (let i = 0; i < N; i++) {
      const o = i * m, a = i * k; let p = 0;
      if (b) for (let j = 0; j < m; j++) out[o + j] = b.data[j];
      for (; p < k4; p += 4) {
        const v0 = X[a + p], v1 = X[a + p + 1], v2 = X[a + p + 2], v3 = X[a + p + 3], r0 = p * m, r1 = r0 + m, r2 = r1 + m, r3 = r2 + m;
        for (let j = 0; j < m; j++) out[o + j] += v0 * W[r0 + j] + v1 * W[r1 + j] + v2 * W[r2 + j] + v3 * W[r3 + j];
      }
      for (; p < k; p++) for (let j = 0, v = X[a + p]; j < m; j++) out[o + j] += v * W[p * m + j];
    }
    return op(out, [...x.shape.slice(0, -1), m], b ? [x, w, b] : [x, w], ({ grad: G }) => {
      const gx = x.requiresGrad ? x.g() : null, gw = w.requiresGrad ? w.g() : null, gb = b?.requiresGrad ? b.g() : null;
      if (gb) for (let i = 0; i < N; i++) for (let j = 0; j < m; j++) gb[j] += G[i * m + j];
      if (gx) for (let i = 0; i < N; i++) {
        const o = i * m, a = i * k; let p = 0;
        for (; p < k4; p += 4) {
          const r0 = p * m, r1 = r0 + m, r2 = r1 + m, r3 = r2 + m; let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
          for (let j = 0; j < m; j++) { const g = G[o + j]; s0 += g * W[r0 + j]; s1 += g * W[r1 + j]; s2 += g * W[r2 + j]; s3 += g * W[r3 + j]; }
          gx[a + p] += s0; gx[a + p + 1] += s1; gx[a + p + 2] += s2; gx[a + p + 3] += s3;
        }
        for (; p < k; p++) { let t = 0; for (let j = 0; j < m; j++) t += G[o + j] * W[p * m + j]; gx[a + p] += t; }
      }
      if (gw) { // four tokens at a time
        const N4 = N - (N % 4); let i = 0;
        for (; i < N4; i += 4) {
          const o0 = i * m, o1 = o0 + m, o2 = o1 + m, o3 = o2 + m, a = i * k;
          for (let p = 0; p < k; p++) {
            const v0 = X[a + p], v1 = X[a + k + p], v2 = X[a + 2 * k + p], v3 = X[a + 3 * k + p], r = p * m;
            for (let j = 0; j < m; j++) gw[r + j] += v0 * G[o0 + j] + v1 * G[o1 + j] + v2 * G[o2 + j] + v3 * G[o3 + j];
          }
        }
        for (; i < N; i++) for (let p = 0; p < k; p++) for (let j = 0, v = X[i * k + p]; j < m; j++) gw[p * m + j] += v * G[i * m + j];
      }
    });
  }
}
/** Layer norm with its scale and shift. */
class Norm extends LayerNorm {
  f(x) {
    const { s, b } = this, w = s.size, n = x.size / w, X = x.data, z = new Float32Array(x.size), sd = new Float32Array(n), out = new Float32Array(x.size);
    for (let i = 0; i < n; i++) {
      const o = i * w; let mean = 0, v = 0;
      for (let j = 0; j < w; j++) mean += X[o + j]; mean /= w;
      for (let j = 0; j < w; j++) { const d = X[o + j] - mean; v += d * d; }
      const d = sd[i] = Math.sqrt(v / w + 1e-5);
      for (let j = 0; j < w; j++) { z[o + j] = (X[o + j] - mean) / d; out[o + j] = z[o + j] * s.data[j] + b.data[j]; }
    }
    return op(out, x.shape, [x, s, b], ({ grad: G }) => {
      const gx = x.requiresGrad ? x.g() : null, gs = s.requiresGrad ? s.g() : null, gb = b.requiresGrad ? b.g() : null;
      for (let i = 0; i < n; i++) {
        const o = i * w; let mg = 0, d = 0;
        for (let j = 0; j < w; j++) { const g = G[o + j]; if (gs) gs[j] += g * z[o + j]; if (gb) gb[j] += g; mg += g * s.data[j]; d += g * s.data[j] * z[o + j]; }
        mg /= w; d /= w;
        if (gx) for (let j = 0; j < w; j++) gx[o + j] += (G[o + j] * s.data[j] - mg - z[o + j] * d) / sd[i];
      }
    });
  }
}
/** GELU (tanh form) that keeps its slope from the forward pass instead of computing tanh twice. */
function gelu(x) {
  const n = x.size, X = x.data, out = new Float32Array(n), slope = new Float32Array(n), c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < n; i++) { const v = X[i], q = v * v, t = Math.tanh(c * v * (1 + 0.044715 * q)); out[i] = 0.5 * v * (1 + t); slope[i] = 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * c * (1 + 0.134145 * q); }
  return op(out, x.shape, [x], ({ grad: G }) => { const g = x.g(); for (let i = 0; i < n; i++) g[i] += G[i] * slope[i]; });
}
/** Residual addition of two equal shapes. */
function plus(a, b) {
  const n = a.size, out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = a.data[i] + b.data[i];
  return op(out, a.shape, [a, b], ({ grad: G }) => { for (const t of [a, b]) if (t.requiresGrad) { const g = t.g(); for (let i = 0; i < n; i++) g[i] += G[i]; } });
}

const masks = {};
/** 0 where a token may look, a huge negative number where that would be peeking at the future. */
const causalMask = (T) => (masks[T] ??= new Tensor(Float32Array.from({ length: T * T }, (_, i) => (i % T > Math.floor(i / T) ? -1e9 : 0)), [T, T]));

class Block {
  constructor(dim, heads, layers, r) {
    const out = { gain: 0.7 / Math.sqrt(2 * layers) }; // quiet start, so the residual stream passes through untouched
    this.heads = heads;
    this.ln1 = new Norm(dim); this.ln2 = new Norm(dim);
    this.q = new Dense(dim, dim, r, { bias: false }); this.k = new Dense(dim, dim, r, { bias: false }); this.v = new Dense(dim, dim, r, { bias: false });
    this.proj = new Dense(dim, dim, r, out);
    this.up = new Dense(dim, 4 * dim, r); this.down = new Dense(4 * dim, dim, r, out);
  }
  get layers() { return { ln1: this.ln1, q: this.q, k: this.k, v: this.v, proj: this.proj, ln2: this.ln2, up: this.up, down: this.down }; }
  get params() { return Object.values(this.layers).flatMap((l) => l.params); }

  attend(x, B, T, t) {
    const H = this.heads, D = x.shape.at(-1), d = D / H;
    const split = (y) => permute(reshape(y, [B, T, H, d]), [0, 2, 1, 3]); // [B, H, T, d]
    const q = split(this.q.f(x)), k = split(this.k.f(x)), v = split(this.v.f(x));
    t.att = softmax(add(mul(matmul(q, transpose(k)), 1 / Math.sqrt(d)), causalMask(T))); // [B, H, T, T]
    return this.proj.f(reshape(permute(matmul(t.att, v), [0, 2, 1, 3]), [B, T, D]));
  }

  f(x, B, T, off) {
    const t = this.trace = {}, norm = (ln, y) => (off.norm ? y : ln.f(y)), join = (a, b) => (off.residual ? b : plus(a, b));
    if (!off.attention) { t.attnOut = this.attend(norm(this.ln1, x), B, T, t); x = join(x, t.attnOut); }
    t.mid = x;
    if (!off.mlp) { t.hidden = gelu(this.up.f(norm(this.ln2, x))); t.mlpOut = this.down.f(t.hidden); x = join(x, t.mlpOut); }
    return (t.out = x);
  }
}

export class GPT {
  /** `off` switches parts out while running: { position, attention, mlp, residual, norm }. */
  constructor({ vocab, ctx = 32, dim = 32, heads = 4, layers = 2, seed = 1 }) {
    if (dim % heads) throw new Error('dim must be divisible by heads');
    const r = rng(seed);
    Object.assign(this, { vocab, ctx, dim, heads, off: {} });
    this.tok = new Embedding(vocab, dim, r); this.pos = new Embedding(ctx, dim, r);
    this.blocks = Array.from({ length: layers }, () => new Block(dim, heads, layers, r));
    this.ln = new Norm(dim); this.head = new Dense(dim, vocab, r, { bias: false, gain: 0.5 });
  }
  get params() { return [...this.tok.params, ...this.pos.params, ...this.blocks.flatMap((b) => b.params), ...this.ln.params, ...this.head.params]; }

  /** Turn any point in the residual stream into scores over the vocabulary. The last step of f(), and the logit lens. */
  read(x) { return this.head.f(this.off.norm ? x : this.ln.f(x)); }

  /**
   * ids: B*T token ids, row by row, T ≤ ctx. Returns logits [B, T, vocab].
   * this.trace then holds { tok, pos, embed, blocks: [{ att [B,H,T,T], attnOut, mid, hidden, mlpOut, out }], logits }.
   * Entries for parts that are switched off are undefined.
   */
  f(ids, B, T) {
    const t = this.trace = {};
    t.tok = reshape(this.tok.f(ids), [B, T, this.dim]);
    t.pos = this.off.position ? undefined : this.pos.f(Array.from({ length: T }, (_, i) => i));
    let x = t.embed = t.pos ? add(t.tok, t.pos) : t.tok;
    for (const b of this.blocks) x = b.f(x, B, T, this.off);
    t.blocks = this.blocks.map((b) => b.trace);
    return (t.logits = this.read(x));
  }

  /** Probabilities for the token after `ids` (cropped to the context window). */
  next(ids, temperature = 1) {
    const c = ids.slice(-this.ctx), l = noGrad(() => this.f(c, 1, c.length)).data.slice(-this.vocab);
    return softmax(new Tensor(l.map((v) => v / Math.max(temperature, 1e-3)), [1, this.vocab])).data;
  }
}
