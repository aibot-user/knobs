export default {
  forget: { url: 'method=full' },
  cheap: { url: 'rank=1', seconds: 45 },
  unplug: { js: `await nap(1000); while (parseInt(all('.stats dd')[4].textContent) < 91 || all('.stats dd')[0].textContent !== 'learning B') await nap(200); await nap(500); set('Adapter plugged in', false);` },
  break: { url: 'task=ring&method=head&speed=fast', seconds: 45 },
};
