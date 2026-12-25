export default {
  zero: { js: `set('Weight w', 0); set('Bias b', -0.55);` },
  stuck: { js: `set('Weight w', 3); set('Bias b', 1);` },
  fooled: { js: `set('Input x', 3); set('Weight w', 0); set('Bias b', -0.4); set('By how much', -2);` },
  explode: { js: `set('Activation', 'none'); set('Weight scale', 2);` },
  deep: { js: `set('Layers', 40); set('Activation', 'none');` },
};
