const again = `for (;;) { await nap(18000); click('Restart'); }`; // GANs depend on luck
export default {
  all: { url: 'z=2&speed=fast', js: again, seconds: 80 },
  collapse: { url: 'g=15&d=1&lr=0.02&blur=0&speed=fast', js: again, seconds: 80 },
  recover: { url: 'g=15&d=1&lr=0.02&blur=0&speed=fast', js: `while (!document.querySelector('.done[data-id=collapse]')) await nap(200); set('Generator turns', 1); set('Discriminator turns', 2); set('Blur', 0.1); set('Learning rate', 450);`, seconds: 90 },
  grid: { url: 'data=grid&blur=0.02&speed=fast', js: again, seconds: 80 },
};
