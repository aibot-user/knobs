# Tasks

- [x] 1. Engine with gradient checks (R6.1)
- [x] 2. UI kit, shell, routing, shareable state (R1, R4, R5)
- [x] 3. Reference lab: `network` (all)
- [x] 4. Browser test: mount, move every control, phone width, dark theme, unmount (R6.2)
- [ ] 5. Labs, in parallel. Each owns `src/labs/<id>.js` and `test/<id>.test.js` only.
- [ ] 6. Independent review: correctness of teaching, then visual
- [ ] 7. CI, publish, check the live site

## Definition of done for a lab
1. Follows the contract in design.md and the pattern in `network.js`.
2. The default state is interesting within seconds, and the Normal training speed is watchable.
3. Computation is real. If something is simulated or simplified, the page says so.
4. At least three experiments, each proven achievable by a test or a manual run. At least one is "break it".
5. `node --test test/<id>.test.js` passes in under 15 s and shows the model learns or the algorithm is right.
6. `node test/browser.mjs <id> --shots <dir>` passes, and the author has looked at the light and phone screenshots.
7. Explanations are plain, correct and specific to what is on screen. Sources are not invented.
