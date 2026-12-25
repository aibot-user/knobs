// The home page picture is a real network, learning a spiral from scratch while you read.
import { createUI, reducedMotion } from './core/ui.js';
import { makeData, MLP, drawField } from './labs/network.js';
import { Optimizer, bceLogits, tensor } from './core/engine.js';

export function hero(parent) {
  const ui = createUI({ controls: parent, state: { get: () => null, set() {} } });
  const data = makeData('spiral', 240, 0.04, 5), x = tensor(data.flatMap((p) => [p.x, p.y]), [data.length, 2]), y = data.map((p) => p.c);
  let net, opt, n;
  const restart = () => { net = new MLP([2, 16, 16, 1], 'tanh', 4); opt = new Optimizer(net.params, { lr: 0.015 }); n = 0; };
  const step = () => { bceLogits(net.f(x), y).backward(); opt.step(); n++; };
  restart();
  const cv = ui.canvas(parent, { label: 'A neural network learning to separate two spirals, live', height: (w) => Math.min(w, 460), draw: (g, w, h) => drawField(g, w, h, net, data, { res: 56 }) });
  if (reducedMotion()) { for (let i = 0; i < 500; i++) step(); cv.redraw(); } else ui.frames(() => { if (document.hidden || n >= 1400) return; for (let i = 0; i < 3; i++) step(); cv.redraw(); });
  const again = () => cv.redraw(); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', again);
  const mo = new MutationObserver(again); mo.observe(document.documentElement, { attributes: true });
  return () => { mo.disconnect(); matchMedia('(prefers-color-scheme: dark)').removeEventListener('change', again); ui.dispose(); };
}
