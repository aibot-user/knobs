import test from 'node:test';
import assert from 'node:assert/strict';
import { CORPUS, chars, decode, encode, pieces, show, trainBPE, vocabulary } from '../src/labs/tokenizer.js';

const merges = trainBPE(CORPUS, 200), vocab = vocabulary(merges);
test('the slider range is all usable with the starting corpus', () => assert.ok(merges.length === 200, `${merges.length}`));
test('pieces lose nothing', () => { for (const s of [CORPUS, ' a  b\n\tc!? 12é 👩‍🚀', '']) assert.equal(pieces(s).join(''), s); });
test('first merge is the most frequent pair', () => {
  const m = trainBPE('aab aab aab ab', 2); // " a"x3? pairs within pieces: ab occurs 4 times
  assert.deepEqual([m[0].a, m[0].b, m[0].count], [97, 98, 4]);
});
test('encoding round-trips any text at any vocabulary size', () => {
  for (const s of ['The baker', 'नमस्ते दुनिया', '我们 👩‍🚀👍🏽', 'a\n\n  b\t', 'naïve 123', ''])
    for (const k of [0, 1, 50, merges.length]) assert.equal(decode(encode(s, merges.slice(0, k)), vocab), s);
});
test('encoding the corpus gives the length training reported', () => { for (const k of [1, 40, 100, merges.length]) assert.equal(encode(CORPUS, merges.slice(0, k)).length, merges[k - 1].tokens); });
test('more merges never cost more tokens on the corpus', () => assert.ok(merges.every((m, i) => !i || m.tokens < merges[i - 1].tokens)));
test('overlapping pairs count honestly', () => assert.equal(decode(encode('aaaaa', trainBPE('aaaa aaaa aaaa', 5)), vocabulary(trainBPE('aaaa aaaa aaaa', 5))), 'aaaaa'));
test('partial characters show as hex', () => { assert.deepEqual(show([0xe0, 0xa4]), { text: 'E0 A4', whole: false }); assert.equal(show([32, 97]).text, '␣a'); });
test('experiments are achievable', () => {
  assert.ok(merges.some((m) => /^␣?\p{L}{7,}$/u.test(show(vocab[m.id]).text)));
  const s = 'the people in the morning people'; assert.ok(chars(s) / encode(s, merges).length >= 4, `${chars(s) / encode(s, merges).length}`);
  assert.equal(chars('👩‍🚀'), 1); assert.ok(encode('👩‍🚀', merges).length >= 10);
  const zh = trainBPE('我们学习 我们学习 我们', 50), v = vocabulary(zh); assert.ok(zh.some((m) => v[m.id].length === 3 && show(v[m.id]).whole));
});
test('other scripts cost more per character than familiar words', () => { const c = (s) => encode(s, merges).length / chars(s); assert.ok(c('नमस्ते दुनिया') > 3 * c('the people in the morning')); });
