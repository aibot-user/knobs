export default {
  overfit: { js: `set('Training points', 60); set('Speed', 'fast');`, seconds: 90 },
  rewind: { js: `set('Speed', 'fast'); for (;;) { await nap(5000); click('Rewind to best step'); click('Train'); }`, seconds: 60 },
  tame: { js: `set('Weight decay', 2); set('Speed', 'fast');`, seconds: 90 },
  break: { js: `set('Neurons per layer', 1); set('Weight decay', 4);`, seconds: 45 },
};
