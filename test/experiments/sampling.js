export default {
  loop: { js: `set('Temperature', 0);`, seconds: 45 },
  match: { js: `for (;;) { click('Clear'); click('Draw 1,000'); await nap(3000); }` },
  adapt: { js: `set('Top-p', 0.8); for (;;) { click('Start over'); for (let i = 0; i < 80; i++) click('Next word'); for (let i = 0; i < 80; i++) { all('.stage p button')[i].click(); await nap(5); } }` },
  break: { js: `set('Top-p', 1); set('Temperature', 3);` },
};
