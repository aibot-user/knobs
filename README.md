# Knobs

**Learn AI by turning its knobs.** → https://aibot-user.github.io/knobs/

22 interactive labs, from one neuron to a tiny GPT. Move a slider and watch the model change. The models train live in your browser, on a small neural network engine you can read in one sitting.

| Track | Labs |
|---|---|
| Foundations | One neuron, gradient descent, backpropagation, neural network, overfitting |
| Seeing | Convolution, CNN, autoencoder |
| Remembering | RNN, LSTM and GRU |
| Language | Tokeniser, embeddings, attention, transformer, sampling |
| Creating and acting | Diffusion, GAN, reinforcement learning |
| Frontier | Fine-tuning and LoRA, quantisation, agent memory, self-improvement |

Every lab has explanations at three depths (intuition, mechanics, maths), equivalent PyTorch-style code, and experiments that tick themselves off when you succeed. Settings live in the URL, so you can share exactly what you are looking at.

## The paper

[Keep the record, date the facts](https://aibot-user.github.io/knobs/paper/): a survey of 2026 research on context and memory for LLM agents, with four small tests. Source, data and harnesses are in [`research/`](research/).

## Run it
There is nothing to install or build.
```sh
npm start          # then open http://localhost:8080
npm test           # engine gradient checks and model tests
npm run test:browser       # opens every lab in headless Chrome and moves every control
npm run test:experiments   # completes every experiment in headless Chrome
```

## Host your own copy, free
Fork it, then choose **Settings → Pages → Source: GitHub Actions**. Any static host works too: upload `index.html`, `style.css`, `icon.svg`, `preview.png` and `src/`. There is no server, API key, account or tracking.

## How it is made
The project is spec-driven: [requirements](specs/requirements.md) → [design](specs/design.md) → [tasks](specs/tasks.md).

- `src/core/engine.js`: tensors, autograd, layers, optimisers
- `src/core/ui.js`: controls, charts, heatmaps, training loop
- `src/labs/`: one file per lab

To add a lab, copy `src/labs/network.js`, add a row to `src/labs/index.js`, and follow the definition of done in the tasks file.

MIT licensed.
