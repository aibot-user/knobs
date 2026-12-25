export default {
  context: { url: 'context=8&speed=fast', seconds: 60 },
  words: { url: 'layers=1&heads=1&speed=fast', seconds: 80 },
  reverse: { url: 'task=reverse&speed=fast', seconds: 80 },
  blind: { url: 'task=reverse&speed=fast', js: `while (!document.querySelector('.done[data-id=reverse]')) await nap(200); set('Position', false);`, seconds: 90 },
  alone: { url: 'attention=false&speed=fast', seconds: 60 },
};
