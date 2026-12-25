// Draws with pointer events on the pad. Synthetic pointers cannot be captured, so capture is switched off.
const pen = `
  Element.prototype.setPointerCapture = () => {};
  const pad = document.querySelector('.lab canvas.interactive');
  const draw = (strokes) => {
    click('Clear'); const b = pad.getBoundingClientRect(), s = Math.min(b.width, b.height), ox = b.left + (b.width - s) / 2;
    const send = (t, [x, y]) => pad.dispatchEvent(new PointerEvent(t, { bubbles: true, pointerId: 1, clientX: ox + x * s, clientY: b.top + y * s }));
    for (const st of strokes) { send('pointerdown', st[0]); st.forEach((p) => send('pointermove', p)); send('pointerup', st.at(-1)); }
  };`;
export default {
  read: { js: `${pen} await nap(6000); for (;;) { draw([[[.5, .1], [.5, .5], [.5, .9]]]); set('I meant to draw', 1); await nap(3000); }` },
  fool: { js: `${pen} await nap(8000);
    const odd = [[[[.2, .2], [.8, .8]], [[.8, .2], [.2, .8]]], [[[.1, .5], [.9, .5]]], [[[.2, .2], [.8, .2], [.8, .8], [.2, .8], [.2, .2]]], [[[.5, .1], [.9, .9], [.1, .9], [.5, .1]]], [[[.2, .1], [.2, .9], [.8, .9]]]];
    for (;;) for (const s of odd) { draw(s); set('I meant to draw', 'x'); await nap(2000); }`, seconds: 45 },
  one: { url: 'filters=1&lr=0.01&speed=fast', seconds: 60 },
  break: { url: 'lr=1' },
};
