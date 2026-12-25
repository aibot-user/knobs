import test from 'node:test';
import assert from 'node:assert/strict';
import { PLOTTED, SkipGram, analogy, cosine, expected, makeCorpus, makePairs, pca, purity } from '../src/labs/embeddings.js';

const corpus = makeCorpus();
const train = (o, steps) => { const m = new SkipGram(corpus, { lr: 0.01, ...o }); let first; for (let i = 0; i < steps; i++) { const l = m.step(64); first ??= l; m.last = l; } m.first = first; return m; };

test('every plotted word occurs in the corpus', () => { const seen = new Set(corpus.sents.flat()); for (const w of PLOTTED) assert.ok(seen.has(corpus.index.get(w)), w); });
test('pairs respect the window', () => assert.deepEqual([...makePairs([[1, 2, 3]], 1)], [1, 2, 2, 1, 2, 3, 3, 2]));
test('the default model learns groups and both famous analogies', () => {
  const m = train({}, 1000);
  assert.ok(m.last < m.first * 0.6, `${m.first} to ${m.last}`);
  assert.ok(purity(m) > 0.8, `purity ${purity(m)}`);
  assert.equal(analogy(m, 'king', 'man', 'woman').top[0].w, 'queen');
  assert.equal(analogy(m, 'paris', 'france', 'japan').top[0].w, 'tokyo');
});
test('untrained vectors are not grouped', () => assert.ok(purity(new SkipGram(corpus)) < 0.4));
test('two dimensions can still reach 70%, and analogies fail there', () => {
  const m = train({ dim: 2 }, 2500); assert.ok(purity(m) >= 0.7, `purity ${purity(m)}`);
  const wrong = [['king', 'man', 'woman'], ['prince', 'boy', 'girl'], ['paris', 'france', 'italy'], ['rome', 'italy', 'egypt']].filter(([a, b, c]) => analogy(m, a, b, c).top[0].w !== expected(a, b, c));
  assert.ok(wrong.length > 0);
});
test('a huge learning rate breaks it', () => { const p = purity(train({ lr: 1 }, 600)); assert.ok(p < 0.6, `purity ${p}`); });
test('expected answers', () => {
  assert.equal(expected('king', 'man', 'woman'), 'queen'); assert.equal(expected('japan', 'tokyo', 'cairo'), 'egypt');
  assert.equal(expected('dog', 'cat', 'soup'), null); assert.equal(expected('king', 'king', 'man'), null);
});
test('pca finds the long axis and cosine is scale free', () => {
  const p = pca([[3, 0.1, 0], [-3, 0, 0.1], [1, -0.1, 0], [-1, 0, -0.1]]);
  assert.ok(Math.abs(p.dirs[0][0]) > 0.99); assert.ok(Math.abs(cosine([1, 2], [2, 4]) - 1) < 1e-6);
});
