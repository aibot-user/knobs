// Opens labs in headless Chrome, moves every control, checks for errors, overflow and leaks. No dependencies.
// Usage: node test/browser.mjs [labId ...] [--shots dir]     (no ids = every lab whose file exists)
// --complete also fails if a lab in the catalogue has not been built.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { labs } from '../src/labs/index.js';

const root = new URL('..', import.meta.url).pathname, args = process.argv.slice(2);
const c = args.indexOf('--complete'), complete = c >= 0 && !!args.splice(c, 1);
const h = args.indexOf('--shard'), [part, parts] = h >= 0 ? args.splice(h, 2)[1].split('/').map(Number) : [1, 1];
const s = args.indexOf('--shots'), shots = s >= 0 ? args.splice(s, 2)[1] : null;
if (shots) mkdirSync(shots, { recursive: true });
const all = !args.length, ids = all ? labs.map((l) => l.id).filter((id) => existsSync(join(root, `src/labs/${id}.js`))) : args;
const missing = labs.filter((l) => !existsSync(join(root, `src/labs/${l.id}.js`))).map((l) => l.id);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' };
const server = createServer(async (q, a) => {
  const p = normalize(decodeURIComponent(q.url.split('?')[0])), f = join(root, p.endsWith('/') ? `${p}index.html` : p);
  try { const b = await readFile(f); a.writeHead(200, { 'content-type': types[extname(f)] ?? 'text/plain', 'cache-control': 'no-store' }).end(b); } catch { a.writeHead(404).end(); }
}).listen(0, '127.0.0.1');
await new Promise((r) => server.once('listening', r));
const base = `http://127.0.0.1:${server.address().port}/`;
const bin = [process.env.CHROME, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((p) => p && existsSync(p));
if (!bin) throw new Error('Chrome not found; set CHROME');
const profile = mkdtempSync(join(tmpdir(), 'knobs-'));
const chrome = spawn(bin, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--mute-audio', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', ...(process.env.CI ? ['--no-sandbox'] : []), 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const url = await new Promise((ok, no) => { let b = ''; chrome.stderr.on('data', (d) => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); setTimeout(() => no(new Error('Chrome did not start')), 20000); });
const ws = new WebSocket(url); await new Promise((r) => { ws.onopen = r; });
let seq = 0; const wait = new Map(), handlers = new Map();
ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w.no(new Error(m.error.message)) : w.ok(m.result); } else handlers.get(m.sessionId)?.(m); };
const send = (method, params = {}, sessionId) => new Promise((ok, no) => { const id = ++seq; wait.set(id, { ok, no }); ws.send(JSON.stringify({ id, method, params, sessionId })); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function check(id) {
  const problems = [], { targetId } = await send('Target.createTarget', { url: 'about:blank', newWindow: true }), { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const S = (m, p) => send(m, p, sessionId);
  handlers.set(sessionId, (m) => {
    if (m.method === 'Runtime.exceptionThrown') problems.push(`exception: ${m.params.exceptionDetails.exception?.description?.slice(0, 400) ?? m.params.exceptionDetails.text}`);
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') problems.push(`console: ${m.params.args.map((a) => a.description ?? a.value).join(' ').slice(0, 400)}`);
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') problems.push(`log: ${m.params.entry.text}`);
  });
  const run = async (e) => { const r = await S('Runtime.evaluate', { expression: `(async () => { ${e} })()`, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? 'evaluate failed'); return r.result.value; };
  const view = (width, height, dark) => Promise.all([S('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false }), S('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: dark ? 'dark' : 'light' }] })]);
  const shot = async (name) => { if (shots) { const { data } = await S('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true }); writeFileSync(join(shots, `${id || 'home'}-${name}.png`), Buffer.from(data, 'base64')); } };
  const overflow = (w) => run('return document.documentElement.scrollWidth - innerWidth').then((o) => o > 0 && problems.push(`page is ${o}px too wide at ${w}px`));
  const blank = () => run(`return [...document.querySelectorAll('main canvas')].filter(c => c.offsetParent).filter(c => { if (!c.width) return true; const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data; return !d.some(v => v) }).map(c => c.getAttribute('aria-label'))`);
  try {
    await S('Page.enable'); await S('Runtime.enable'); await S('Log.enable'); await S('Emulation.setFocusEmulationEnabled', { enabled: true }); await view(1360, 950, false);
    await S('Page.navigate', { url: `${base}#/${id}` }); await sleep(2500);
    if (id) {
      if (!await run(`return !!document.querySelector('.stage canvas, .stage .panel')`)) problems.push('stage is empty');
      if (await run(`return document.querySelectorAll('.experiments li').length`) < 3) problems.push('fewer than 3 experiments');
      if (!await run(`return document.querySelector('.controls-body').childElementCount`)) problems.push('no controls');
    }
    for (const b of await blank()) problems.push(`blank canvas: ${b}`);
    await shot('light'); await overflow(1360);
    if (id) {
      const slow = await run(`
        const nap = ms => new Promise(r => setTimeout(r, ms)), slow = [], q = s => [...document.querySelectorAll('.controls-body ' + s)];
        const time = async (name, fn) => { const t = performance.now(); fn(); const d = performance.now() - t; if (d > 250) slow.push(name + ' took ' + Math.round(d) + 'ms'); await nap(40); };
        for (const i of q('input[type=range]')) for (const v of [i.min, i.max, (+i.min + +i.max) / 2]) await time(i.labels[0].textContent + '=' + v, () => { i.value = v; i.dispatchEvent(new Event('input', { bubbles: true })); });
        for (const i of q('select')) for (const o of [...i.options]) await time(o.value, () => { i.value = o.value; i.dispatchEvent(new Event('change', { bubbles: true })); });
        for (const i of [...q('input[type=radio]'), ...q('input[type=checkbox]')]) await time(i.value, () => i.click());
        for (const i of q('textarea, input:not([type])')) for (const v of ['', 'zz 😀 <b>', 'hello world']) await time('text', () => { i.value = v; i.dispatchEvent(new Event('input', { bubbles: true })); });
        for (const b of q('button')) { await time(b.textContent, () => b.click()); }
        await nap(300); return slow;`);
      problems.push(...slow.map((x) => `slow control: ${x}`));
      for (const b of await blank()) problems.push(`blank canvas after using the controls: ${b}`);
      if (await run(`return /This lab stopped working/.test(document.querySelector('main').textContent)`)) problems.push('error card shown');
      const nan = await run(`return [...document.querySelectorAll('main dd, main output')].filter(n => /NaN|undefined|object/.test(n.textContent)).map(n => n.textContent)`); if (nan.length) problems.push(`bad figures: ${nan}`);
      await S('Page.navigate', { url: `${base}#/` }); await S('Page.reload'); await sleep(300); await S('Page.navigate', { url: `${base}#/${id}` });
    }
    await view(360, 780, true); await sleep(1500); await overflow(360); await shot('phone-dark');
    if (id) { await run(`location.hash = '#/'`); await sleep(400); if (await run(`return !document.querySelector('.hero')`)) problems.push('could not leave the lab'); }
  } catch (e) { problems.push(`harness: ${e.message}`); }
  await send('Target.closeTarget', { targetId }).catch(() => {});
  return problems;
}

let bad = 0; const queue = (all ? ['', ...ids] : ids).filter((_, i) => i % parts === part - 1);
await Promise.all(Array.from({ length: 6 }, async () => { while (queue.length) { const id = queue.shift(), p = await check(id); if (p.length) bad++; console.log(`${p.length ? 'FAIL' : 'ok  '} ${id || 'home'}${p.map((x) => `\n       ${x}`).join('')}`); } }));
if (all && missing.length) { if (complete) bad++; console.log(`${complete ? 'FAIL' : 'note'} labs not built yet: ${missing}`); }
ws.close(); server.close(); chrome.kill(); await new Promise((r) => chrome.once('exit', r)); try { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); } catch { /* temp folder */ }
process.exit(bad ? 1 : 0);
