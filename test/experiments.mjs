// Proves that experiments can be completed by a learner, in a real browser.
// Usage: node test/experiments.mjs [--idle] [labId ...]
// --idle does the opposite: it opens each lab, touches nothing for 25 s, and fails if anything is ticked off.
// Recipes live in test/experiments/<labId>.js:
//   export default { experimentId: { url: 'key=value&…', js: 'optional page script, may use await, nap(ms), set(label, value), click(label)', seconds: 30 } }
import { existsSync } from 'node:fs';
import { labs } from '../src/labs/index.js';
import { launch } from './chrome.mjs';

const args = process.argv.slice(2), idle = args[0] === '--idle' && !!args.shift(), ids = args.length ? args : labs.map((l) => l.id);
const jobs = []; let bad = 0;
for (const id of ids) {
  if (idle) { jobs.push({ lab: id, id: 'idle', seconds: 25 }); continue; }
  const lab = (await import(`../src/labs/${id}.js`)).default, f = new URL(`./experiments/${id}.js`, import.meta.url);
  const recipes = existsSync(f) ? (await import(f)).default : {};
  for (const x of lab.experiments) recipes[x.id] ? jobs.push({ lab: id, id: x.id, seconds: 30, ...recipes[x.id] }) : (bad++, console.log(`FAIL ${id}/${x.id}: no recipe`));
}
const { base, send, sleep, close } = await launch();
const helpers = `
  const nap = (ms) => new Promise((r) => setTimeout(r, ms)), all = (q) => [...document.querySelectorAll('.lab ' + q)];
  const fire = (n, t) => n.dispatchEvent(new Event(t, { bubbles: true }));
  const click = (t) => { const b = all('button').find((n) => n.textContent.trim() === t); if (!b) throw new Error('no button ' + t); b.click(); };
  // label: visible label text; value: slider position, option value, true/false or text
  const set = (t, v) => {
    const c = all('.control').find((n) => (n.querySelector('.label, label')?.textContent ?? '').trim() === t); if (!c) throw new Error('no control ' + t);
    const r = [...c.querySelectorAll('input[type=radio]')]; if (r.length) return r.find((n) => n.value === String(v)).click();
    const n = c.querySelector('input, select, textarea'); if (n.type === 'checkbox') { if (n.checked !== v) n.click(); return; }
    n.value = v; fire(n, n.tagName === 'SELECT' ? 'change' : 'input');
  };`;
async function attempt(job) {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank', newWindow: true }), { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const S = (m, p) => send(m, p, sessionId), t0 = Date.now();
  const run = async (e) => { const r = await S('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? 'script failed'); return r.result.value; };
  let ok = false, note = '';
  try {
    await S('Page.enable'); await S('Emulation.setFocusEmulationEnabled', { enabled: true });
    await S('Emulation.setDeviceMetricsOverride', { width: 1360, height: 950, deviceScaleFactor: 1, mobile: false });
    // Tabs share storage, so give each one its own.
    await S('Page.addScriptToEvaluateOnNewDocument', { source: `{ const m = {}; Object.defineProperty(window, 'localStorage', { value: { getItem: (k) => m[k] ?? null, setItem: (k, v) => { m[k] = String(v); } } }); }` });
    await S('Page.navigate', { url: `${base}#/${job.lab}${job.url ? `?${job.url}` : ''}` });
    for (let i = 0; i < 100 && !await run(`!!document.querySelector('.experiments li')`); i++) await sleep(100);
    if (job.js) run(`(async () => { ${helpers} ${job.js} })()`).catch((e) => { note = e.message; });
    if (idle) { await sleep(job.seconds * 1000); const done = await run(`[...document.querySelectorAll('.experiments li.done')].map((n) => n.dataset.id).join()`); ok = !done; note = done && `ticked off by itself: ${done}`; }
    while (!ok && !note && Date.now() - t0 < job.seconds * 1000) { ok = await run(`!!document.querySelector('.experiments li.done[data-id="${job.id}"]')`); if (!ok) await sleep(250); }
  } catch (e) { note = e.message; }
  await send('Target.closeTarget', { targetId }).catch(() => {});
  if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${job.lab}/${job.id} ${((Date.now() - t0) / 1000).toFixed(1)}s ${note}`);
}
await Promise.all(Array.from({ length: 4 }, async () => { while (jobs.length) await attempt(jobs.shift()); }));
await close();
process.exit(bad ? 1 : 0);
