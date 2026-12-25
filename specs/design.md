# Design

## Shape
Static ES modules served as they are. No dependencies, no bundler. `index.html` → `src/app.js` (hash router) → `src/labs/<id>.js`, loaded on demand.

| Module | Job |
|---|---|
| `src/core/engine.js` | Tensors, reverse-mode autograd, layers, optimisers, seeded random |
| `src/core/ui.js` | Controls, canvas, charts, heatmaps, training loop, theme colours |
| `src/core/shell.js` | Lab page: stage, controls, depths, experiments, URL state |
| `src/labs/index.js` | Catalogue: order, groups, titles |
| `src/labs/*.js` | One file per lab. Labs never import each other |

## Lab contract
```js
export default {
  id, tagline,
  depths: { intuition, mechanics, maths },   // HTML strings
  code: `...`,                               // PyTorch-style equivalent
  experiments: [{ id, text }],               // completed with ctx.achieve(id)
  mount(ctx) { ...; return () => cleanup }
}
```
`ctx` = `{ stage, controls, ui, achieve(id), say(text) }`. Pure model code is exported by name, so it can be tested without a DOM.

## Visual language
- Sign is colour everywhere: **orange is positive, blue is negative**. Magnitude is intensity or thickness. The number is always available too.
- Data is the decoration. Chrome is quiet: one ink, one paper, hairlines.

## Decisions
| Decision | Why | Rejected |
|---|---|---|
| Own engine | Readable by learners, a few KB, every activation inspectable | TensorFlow.js: large and opaque |
| Main thread, time-sliced | Weights are directly drawable each frame | Workers: copying state every frame |
| No build step | View Source is part of the lesson; hosts anywhere | Vite/React |
| Hash routing | Works on any static host | History API needs rewrites |

## Failure handling
A lab that throws shows an error card with a reset button; the rest of the site keeps working. Non-finite loss stops training with advice (R2.3).
