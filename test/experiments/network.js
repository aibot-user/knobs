export default {
  circle: { url: 'data=circle&layers=1&width=6' },
  minimal: { url: 'data=xor&layers=1&width=3&speed=fast', js: `for (;;) { await nap(5000); click('Restart'); }`, seconds: 60 }, // some random starts get stuck
  spiral: { url: 'data=spiral&layers=3&width=8&speed=fast', seconds: 45 },
  diverge: { url: 'data=spiral&layers=3&width=8&lr=3' },
};
