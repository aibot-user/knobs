import test from 'node:test';
import assert from 'node:assert/strict';
import { SURFACES, KINDS, Runner } from '../src/labs/descent.js';
import { rng } from '../src/core/engine.js';

const race = (map, start, lr, n, noise = 0) => { const S = SURFACES[map], r = rng(1); return KINDS.map(([k]) => { const u = new Runner(k, ...start, lr); for (let i = 0; i < n; i++) u.step(S, noise, r); return u; }); };
test('slopes match the surfaces', () => { for (const S of Object.values(SURFACES)) for (const [x, y] of [[0.3, -1.1], [-1.7, 0.4], [1.2, 1.9]]) { const e = 1e-5, [a, b] = S.g(x, y); assert.ok(Math.abs((S.f(x + e, y) - S.f(x - e, y)) / (2 * e) - a) < 1e-5); assert.ok(Math.abs((S.f(x, y + e) - S.f(x, y - e)) / (2 * e) - b) < 1e-5); } });
test('all four reach the bottom of the bowl', () => race('bowl', [-1.6, 1.3], 0.03, 600).forEach((u) => assert.ok(u.arrived, u.kind)));
test('ravine: momentum arrives first at the default settings', () => { const [s, m] = race('ravine', SURFACES.ravine.start, 0.03, 600); assert.ok(m.arrived && (!s.arrived || s.arrived > m.arrived + 30), `${s.arrived} ${m.arrived}`); });
test('ravine experiment: a tuned rate makes SGD quick', () => { const n = race('ravine', [-1.8, 0.9], 0.45, 60)[0].arrived; assert.ok(n && n <= 60); });
test('saddle experiment is achievable at the default settings', () => { const S = SURFACES.saddle; let ok = false; for (let n = 1; n < 400 && !ok; n += 3) { const u = race('saddle', S.start, 0.03, n); ok = u[0].loss(S) > 0.4 && u.slice(1).some((v) => v.arrived); } assert.ok(ok); });
test('valleys: a small rate gets trapped, a better one reaches the centre', () => { const at = [-1.8, 1.8]; assert.ok(race('valleys', at, 0.01, 600).every((u) => !u.arrived)); assert.ok(race('valleys', at, 0.1, 600)[1].arrived); });
test('SGD diverges in the ravine above 0.5 and not below', () => { assert.ok(race('ravine', [-1.8, 0.9], 0.55, 100)[0].lost); assert.ok(!race('ravine', [-1.8, 0.9], 0.45, 100)[0].lost); });
