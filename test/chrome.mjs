// Serves the site and drives headless Chrome over its debugging protocol. No dependencies.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';

export async function launch() {
const root = new URL('..', import.meta.url).pathname;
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
const close = async () => { ws.close(); server.close(); chrome.kill(); await new Promise((r) => chrome.once('exit', r)); try { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); } catch { /* temp folder */ } };
return { base: process.env.KNOBS_URL ?? base, send, handlers, sleep, close };
}
