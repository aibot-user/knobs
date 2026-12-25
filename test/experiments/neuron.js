const hand = (a, b, c) => `set('Weight on x (w₁)', ${a}); set('Weight on y (w₂)', ${b}); set('Bias (b)', ${c});`;
export default {
  hand: { js: hand(4, -3, 0) },
  wrong: { js: hand(-4, 3, 0) },
  xor: { js: `set('Pattern', 'xor'); set('Speed', 'fast'); click('Train'); await nap(5000); ${hand(4, 4, 2)}` },
  flat: { js: `set('Activation', 'step'); click('Train');` },
};
