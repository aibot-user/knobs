import { labs, groups } from './labs/index.js';
import { renderLab, unmount, redrawLive, doneCount } from './core/shell.js';
import { el } from './core/ui.js';
import { hero } from './hero.js';

const main = document.querySelector('main'), nav = document.querySelector('#course');
let dropHero = null, token = 0;

nav.append(...groups.map((g) => el('div', {}, el('h2', {}, g.title), el('ul', {}, g.labs.map((l) => el('li', {}, el('a', { href: `#/${l.id}` }, l.title)))))));

function home() {
  document.title = 'Knobs: learn AI by turning its knobs';
  const cv = el('div', { class: 'hero-net' });
  main.replaceChildren(
    el('section', { class: 'hero' }, el('div', {}, el('h1', { tabindex: -1 }, 'Learn AI by turning its knobs'),
      el('p', {}, `${labs.length} labs, from one neuron to a tiny GPT. The models train here, in your browser, while you change them.`),
      el('p', { class: 'buttons' }, el('a', { class: 'button primary', href: `#/${labs[0].id}` }, 'Start with one neuron'), el('a', { class: 'button', href: '#/transformer' }, 'Jump to the transformer'))), cv),
    ...groups.map((g) => el('section', { class: 'track' }, el('div', {}, el('h2', {}, g.title), el('p', {}, g.blurb)),
      el('ol', {}, g.labs.map((l) => { const d = doneCount(l.id); return el('li', {}, el('a', { href: `#/${l.id}` }, el('strong', {}, l.title), el('span', {}, l.line), d ? el('small', {}, `${d} done`) : null)); })))),
    el('section', { class: 'track' }, el('div', {}, el('h2', {}, 'Read the research'), el('p', {}, 'What 2026 papers say about context and memory for AI agents, with four small tests you can rerun.')),
      el('ol', {}, el('li', {}, el('a', { href: 'paper/' }, el('strong', {}, 'Keep the record, date the facts'), el('span', {}, 'A survey of 2026 research, about 20 minutes'))))));
  dropHero = hero(cv);
}

async function route() {
  const mine = ++token, [path, query = ''] = location.hash.replace(/^#\/?/, '').split('?');
  unmount(); dropHero?.(); dropHero = null;
  document.body.classList.remove('nav-open'); menu.setAttribute('aria-expanded', 'false');
  nav.querySelectorAll('a').forEach((a) => (a.getAttribute('href') === `#/${path}` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  const i = labs.findIndex((l) => l.id === path);
  document.body.classList.toggle('home', i < 0);
  if (i < 0) { home(); scrollTo(0, 0); return; }
  document.title = `${labs[i].title} · Knobs`;
  main.replaceChildren(el('p', { class: 'loading' }, 'Loading…'));
  try {
    const lab = (await import(`./labs/${labs[i].id}.js`)).default;
    if (mine !== token) return;
    renderLab(main, labs[i], lab, new URLSearchParams(query), (p) => history.replaceState(null, '', `#/${labs[i].id}${p.size ? `?${p}` : ''}`), { prev: labs[i - 1], next: labs[i + 1] });
    nav.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' }); scrollTo(0, 0); if (visited) main.querySelector('h1').focus({ preventScroll: true }); visited = true;
  } catch (e) { console.error(e); if (mine === token) main.replaceChildren(el('div', { class: 'panel' }, el('h1', {}, 'This lab did not load'), el('p', {}, 'Check your connection and reload the page.'))); }
}
let visited = false;

const menu = document.querySelector('#menu');
menu.onclick = () => menu.setAttribute('aria-expanded', document.body.classList.toggle('nav-open'));
const themeButton = document.querySelector('#theme');
const dark = () => (document.documentElement.dataset.theme ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
const paintTheme = () => { themeButton.textContent = dark() ? 'Light theme' : 'Dark theme'; redrawLive(); };
themeButton.onclick = () => { const t = dark() ? 'light' : 'dark'; document.documentElement.dataset.theme = t; try { localStorage.setItem('knobs.theme', t); } catch { /* not saved */ } paintTheme(); };
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paintTheme);
addEventListener('hashchange', route);
paintTheme(); route();
