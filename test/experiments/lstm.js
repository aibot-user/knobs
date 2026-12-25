export default {
  all: { url: 'gap=3&speed=fast', seconds: 45 },
  fair: { url: 'speed=fast', js: `for (;;) { await nap(8000); click('Restart'); }`, seconds: 90 },
  hold: { js: `set('Forget gate', 1); set('Input gate, later steps', 0); set('Output gate', 1);` },
  break: { url: 'bias=-4&speed=fast', seconds: 60 },
};
