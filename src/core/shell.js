// The page around a lab: stage, controls, three depths of explanation, experiments and shareable state.
import { createUI, el, forgetColors } from './ui.js';

const KEY = 'knobs.done';
const readDone = () => { try { return JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { return {}; } };
export const doneCount = (id) => (readDone()[id] ?? []).length;
let live = null, writeTimer = 0;
export const redrawLive = () => { forgetColors(); live?.ui.redrawAll(); };

export function unmount() {
  clearTimeout(writeTimer);
  if (!live) return;
  try { live.cleanup?.(); } finally { live.ui.dispose(); live = null; }
}

/** entry: catalogue row; params: URLSearchParams from the hash; writeParams(params) updates the address. */
export function renderLab(main, entry, lab, params, writeParams, { prev, next }) {
  unmount();
  const stage = el('div', { class: 'stage' }), controls = el('div', { class: 'controls-body' });
  const message = el('p', { class: 'message', role: 'status' });
  const say = (t) => { message.textContent = t; message.hidden = !t; }; say('');
  const flush = () => { clearTimeout(writeTimer); writeParams(params); }; // browsers limit how often the address may change
  const state = { get: (k) => params.get(k), set: (k, v) => { params.set(k, v); clearTimeout(writeTimer); writeTimer = setTimeout(flush, 250); } };

  const items = lab.experiments.map((x) => ({ ...x, li: el('li', { 'data-id': x.id }, el('span', { class: 'tick', 'aria-hidden': 'true' }), el('span', { html: x.text }), el('span', { class: 'sr' })) }));
  const paintDone = () => { const d = readDone()[entry.id] ?? []; for (const x of items) { const ok = d.includes(x.id); x.li.classList.toggle('done', ok); x.li.lastChild.textContent = ok ? ' (done)' : ''; } };
  const achieve = (id) => {
    const all = readDone(), d = all[entry.id] ?? [];
    if (d.includes(id) || !items.some((x) => x.id === id)) return;
    all[entry.id] = [...d, id];
    try { localStorage.setItem(KEY, JSON.stringify(all)); } catch { /* private mode: progress lasts for this visit only */ }
    paintDone(); say(`Experiment done: ${items.find((x) => x.id === id).li.children[1].textContent}`);
  };

  const names = { intuition: 'Intuition', mechanics: 'Mechanics', maths: 'Maths', code: 'Code' };
  const bodies = Object.keys(names).map((k) => el('div', { class: `depth ${k}`, role: 'tabpanel', id: `d-${k}`, 'aria-labelledby': `t-${k}`, tabindex: 0, html: k === 'code' ? null : lab.depths[k] }, k === 'code' ? el('pre', {}, el('code', {}, lab.code.trim())) : null));
  const tabs = Object.entries(names).map(([k, t], i) => el('button', { type: 'button', role: 'tab', id: `t-${k}`, 'aria-controls': `d-${k}`, onclick: () => pick(i), onkeydown: (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); pick((i + d + tabs.length) % tabs.length); tabs.find((b) => b.tabIndex === 0).focus(); } } }, t));
  const pick = (i) => tabs.forEach((b, j) => { b.setAttribute('aria-selected', i === j); b.tabIndex = i === j ? 0 : -1; bodies[j].hidden = i !== j; });
  pick(0);

  const copy = el('button', { type: 'button', onclick: async () => { flush(); try { await navigator.clipboard.writeText(location.href); copy.textContent = 'Link copied'; } catch { copy.textContent = 'Copy the address bar'; } setTimeout(() => { copy.textContent = 'Copy link'; }, 1600); } }, 'Copy link');
  const reset = el('button', { type: 'button', onclick: () => { const p = new URLSearchParams(); writeParams(p); renderLab(main, entry, lab, p, writeParams, { prev, next }); } }, 'Reset');
  const link = (e, rel) => (e ? el('a', { href: `#/${e.id}`, class: rel }, el('small', {}, rel === 'prev' ? 'Previous' : 'Next'), e.title) : el('span'));

  // On phones the controls float over the page, so let them be folded away.
  const fold = el('button', { type: 'button', class: 'fold', 'aria-expanded': 'true', onclick: () => { const shut = panel.classList.toggle('folded'); fold.setAttribute('aria-expanded', !shut); fold.textContent = shut ? 'Show controls' : 'Hide controls'; } }, 'Hide controls');
  const panel = el('aside', { class: 'controls', 'aria-label': 'Controls' }, fold, controls, el('div', { class: 'buttons foot' }, reset, copy));

  main.replaceChildren(el('article', { class: 'lab' },
    el('header', {}, el('h1', { tabindex: -1 }, entry.title), el('p', { class: 'tagline' }, lab.tagline)),
    el('div', { class: 'bench' }, el('div', { class: 'stage-wrap' }, message, stage), panel),
    el('div', { class: 'below' },
      el('section', { class: 'depths' }, el('div', { role: 'tablist', 'aria-label': 'Depth of explanation' }, tabs), bodies),
      el('section', { class: 'experiments' }, el('h2', {}, 'Try to…'), el('ul', {}, items.map((x) => x.li)))),
    el('nav', { class: 'pager', 'aria-label': 'Labs' }, link(prev, 'prev'), link(next, 'next'))));
  paintDone();

  const ui = createUI({ controls, state, say });
  live = { ui };
  try { live.cleanup = lab.mount({ stage, controls, ui, achieve, say }); } catch (e) {
    console.error(e); unmount(); stage.replaceChildren(el('div', { class: 'panel wide' }, el('h3', {}, 'This lab stopped working'), el('p', {}, 'Press Reset to start it again. The rest of the site is fine.')));
  }
}
