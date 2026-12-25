export default {
  own: { js: `set('Weights, row by row', '0 0 0 -1 0 1 0 0 0');` },
  same: { js: `set('Padding', 1);` },
  small: { js: `set('Stride', 4);` },
  dead: { js: `set('ReLU: drop negatives', true); set('Weights, row by row', '-1 -1 -1 -1 -1 -1 -1 -1 -1');` },
};
