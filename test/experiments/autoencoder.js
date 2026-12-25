export default {
  between: { url: 'speed=fast', js: `Element.prototype.setPointerCapture = () => {}; const map = document.querySelector('.lab canvas.interactive'); await nap(3000);
    const send = (t, x, y) => { const b = map.getBoundingClientRect(); map.dispatchEvent(new PointerEvent(t, { bubbles: true, pointerId: 1, clientX: b.left + x * b.width, clientY: b.top + y * b.height })); };
    click('Pause'); send('pointerdown', .5, .5); for (;;) for (let y = .02; y < 1; y += .04) { for (let x = .02; x < 1; x += .04) send('pointermove', x, y); await nap(20); }` },
  wide: { url: 'k=16&speed=fast', seconds: 60 },
  clean: { url: 'k=16&noise=0.4&speed=fast', seconds: 60 },
  collapse: { url: 'tidy=40&speed=fast' },
};
