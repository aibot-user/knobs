// The course, in order. `file` defaults to `${id}.js`.
export const groups = [
  { title: 'Foundations', blurb: 'What a network is, and how it learns.', labs: [
    { id: 'neuron', title: 'One neuron', line: 'Two weights and a bias draw a line.' },
    { id: 'descent', title: 'Gradient descent', line: 'Race optimisers down a landscape.' },
    { id: 'backprop', title: 'Backpropagation', line: 'Follow blame backwards through a graph.' },
    { id: 'network', title: 'Neural network', line: 'Neurons team up to bend space.' },
    { id: 'overfit', title: 'Overfitting', line: 'When memorising beats understanding.' } ] },
  { title: 'Seeing', blurb: 'Networks for images.', labs: [
    { id: 'convolution', title: 'Convolution', line: 'Slide a tiny window over a picture.' },
    { id: 'cnn', title: 'CNN', line: 'Train it, then draw for it.' },
    { id: 'autoencoder', title: 'Autoencoder', line: 'Squeeze images through two numbers.' } ] },
  { title: 'Remembering', blurb: 'Networks for sequences.', labs: [
    { id: 'rnn', title: 'RNN', line: 'A network with a loop, writing letters.' },
    { id: 'lstm', title: 'LSTM and GRU', line: 'Gates that decide what to keep.' } ] },
  { title: 'Language', blurb: 'How a transformer reads and writes.', labs: [
    { id: 'tokenizer', title: 'Tokeniser', line: 'Text becomes numbers.' },
    { id: 'embeddings', title: 'Embeddings', line: 'Meaning becomes distance.' },
    { id: 'attention', title: 'Attention', line: 'Words look at each other.' },
    { id: 'transformer', title: 'Transformer', line: 'Train a tiny GPT in this tab.' },
    { id: 'sampling', title: 'Sampling', line: 'Temperature, top-k and top-p.' } ] },
  { title: 'Creating and acting', blurb: 'Generators and agents.', labs: [
    { id: 'diffusion', title: 'Diffusion', line: 'Make order out of noise.' },
    { id: 'gan', title: 'GAN', line: 'A forger against a detective.' },
    { id: 'rl', title: 'Reinforcement learning', line: 'Learn from reward alone.' } ] },
  { title: 'Frontier', blurb: 'What today’s systems add.', labs: [
    { id: 'lora', title: 'Fine-tuning and LoRA', line: 'Teach an old model a new trick, cheaply.' },
    { id: 'quantize', title: 'Quantisation', line: 'How few bits can a model survive on?' },
    { id: 'memory', title: 'Agent memory', line: 'What should an agent keep in context?' },
    { id: 'rsi', title: 'Self-improvement', line: 'A learner that improves how it learns.' } ] },
];
export const labs = groups.flatMap((g) => g.labs);
