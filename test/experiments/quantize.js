export default {
  small: { url: 'bits=3&scale=neuron' },
  neuron: { url: 'bits=3&scale=neuron' },
  rescue: { url: 'bits=2&scale=neuron&speed=fast', js: `while (!/of points/.test(all('.panel .note')[0].textContent)) await nap(200); set('Fine-tune through the rounding', true);`, seconds: 60 },
  break: { url: 'bits=1' },
};
