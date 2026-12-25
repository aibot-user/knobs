const again = `for (;;) { await nap(12000); click('Restart'); click('Train'); }`; // chance matters, so allow a few starts
export default {
  gain: { url: 'children=1&speed=fast', js: again, seconds: 60 },
  goodhart: { url: 'tasks=1&points=10&children=8&speed=fast', js: again, seconds: 60 },
  honest: { url: 'tasks=10&points=200&recheck=true&speed=fast', js: `for (;;) { await nap(25000); click('Restart'); click('Train'); }`, seconds: 100 },
  plateau: { url: 'tasks=1&points=10&children=8&speed=fast', js: again, seconds: 60 },
};
