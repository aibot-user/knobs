// Presses on the map at a row and column, as a learner would.
const paint = (rows, cols, r, c) => `{ const n = all('canvas')[0], b = n.getBoundingClientRect(), z = Math.min(b.width / ${cols}, b.height / ${rows});
  const at = { bubbles: true, pointerId: 1, clientX: b.left + b.width / 2 + (${c} + .5 - ${cols} / 2) * z, clientY: b.top + b.height / 2 + (${r} + .5 - ${rows} / 2) * z };
  n.setPointerCapture = () => {}; for (const t of ['pointerdown', 'pointerup']) n.dispatchEvent(new PointerEvent(t, at)); }`;
export default {
  detour: { url: 'speed=fast', js: `await nap(3000); ${paint(7, 8, 4, 4)}` },
  safe: { url: 'map=cliff&rule=sarsa&speed=fast' },
  edge: { url: 'map=cliff&speed=fast' },
  hack: { url: 'map=hack&speed=fast' },
  fix: { url: 'map=hack&speed=fast', js: `await nap(3000); set('Paint with', '.'); ${paint(5, 7, 2, 1)}` },
};
