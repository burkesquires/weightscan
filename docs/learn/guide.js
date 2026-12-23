'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('data').textContent);
const {pure, mixed, count, product} = data;
const pair = mixed.pairs['0+11'];
const pretty = number => number.toLocaleString('en-US');
const delta = n => (n > 0 ? '+' : '') + n;
const mb = n => (n / 1e6).toFixed(1) + ' MB';
const values = {
  room: count - data.prior, before: mixed.baseline, after: pair.correct,
  weights: pretty(data.shape[0] * data.shape[1]), prior: data.prior + ' out of ' + count,
  cost: mb(mixed.bytes_per_gate), answer: pretty(product.expected), wrong: pretty(product.pair),
  lead: pair.correct - data.bestControl, fixes: pair.fixed, recovered: pair.recovered,
  other: pair.fixed - pair.recovered
};
for (const el of document.querySelectorAll('[data-value]')) el.textContent = values[el.dataset.value];

function node(name, text, cls) {
  const el = document.createElement(name);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function table(id, labels, rows) {
  const el = node('table');
  for (const [i, row] of [labels, ...rows].entries()) {
    const tr = el.insertRow();
    for (const [j, text] of row.entries()) {
      const cell = node(i && j ? 'td' : 'th', text);
      if (!i || !j) cell.scope = i ? 'row' : 'col';
      tr.append(cell);
    }
  }
  $(id).append(el);
}
function bars(id, rows, max, label) {
  for (const [name, value] of rows) {
    const row = node('div', undefined, 'bar');
    const track = node('div', undefined, 'track');
    const bar = node('span');
    bar.style.width = (value / max * 100) + '%';
    track.append(bar);
    row.append(node('span', name), track, node('strong', label(value)));
    $(id).append(row);
  }
}
bars('sizes', [['Original (FP16)', data.sourceBytes], ['Mixed precision', data.mixedBytes]],
     data.sourceBytes, n => (n / 1e9).toFixed(2) + ' GB');
bars('room', [['Earlier test', data.prior], ['Fresh test', mixed.baseline]], count, n => n + '/' + count);
bars('controlsChart', Object.entries(mixed.pairs).map(([key, p]) => ['Blocks ' + key.replace('+', ' + '), p.correct]),
     count, n => n + '/' + count);
for (const [title, score] of [['Original questions', data.original], ['Easier questions', data.easy]]) {
  const box = node('div');
  box.append(node('span', title), node('strong', score.join(' / ')),
             node('span', Math.round(100 * score[0] / score[1]) + '% correct'));
  $('oldScores').append(box);
}
table('recipesTable', ['Recipe', 'Gate 0', 'Both', 'Change'], [['Pure four-bit', pure], ['Mixed', mixed]].map(
  ([label, r]) => [label, r.gates['0'].correct + '/' + count, r.pairs['0+11'].correct + '/' + count,
                  delta(r.effects.vs_gate_0.answers)]));
table('gateTable', ['Mixed model', 'Neither', 'Gate 0', 'Gate 11', 'Both'],
      [['Correct', mixed.baseline, mixed.gates['0'].correct, mixed.gates['11'].correct, pair.correct]]);
const gates = Object.entries(mixed.gates);
table('ties', ['Block', 'Fixed', 'Lost', 'Net'], gates.filter(([k]) => ['0','2','14','20'].includes(k))
  .map(([k,g]) => [k,g.fixed,g.lost,delta(g.gain)]));

$('quiz').addEventListener('click', event => {
  const choice = event.target.closest('button');
  if (!choice) return;
  const right = choice.dataset.correct === 'true';
  $('feedback').textContent = right
    ? 'Yes. Both products are 129,024, but only this record uses the requested inputs.'
    : 'Same answer, different inputs. The question asked for 512 and 252.';
  for (const b of $('quiz').children) b.setAttribute('aria-pressed', String(b === choice));
});
function updateGates() {
  const a = $('g0').checked, b = $('g11').checked;
  const pick = a && b ? pair : a ? mixed.gates['0'] : b ? mixed.gates['11'] : null;
  const score = pick ? pick.correct : mixed.baseline;
  $('result').replaceChildren(node('strong', score + '/' + count), node('span', 'correct answers'),
    node('p', pick ? pick.fixed + ' fixed, ' + pick.lost + ' lost' : 'Unchanged baseline'),
    node('span', mb((Number(a) + Number(b)) * mixed.bytes_per_gate) + ' added'));
}
for (const id of ['g0','g11']) $(id).addEventListener('change', updateGates);
updateGates();
function inspect(k) {
  const g = mixed.gates[k];
  for (const button of $('blocks').children) button.setAttribute('aria-pressed', String(button.dataset.block === k));
  $('blockInfo').textContent = 'Block ' + k + ' scored ' + g.correct + '/' + count + '. It fixed ' +
    g.fixed + (g.fixed === 1 ? ' mistake' : ' mistakes') + ' and lost ' + g.lost + '.';
}
for (const [k, g] of gates) {
  const button = node('button');
  button.dataset.block = k;
  button.setAttribute('aria-label', 'Block ' + k + ', change ' + delta(g.gain));
  button.style.setProperty('--gain', Math.min(.3, Math.abs(g.gain) * .046));
  if (g.gain < 0) button.className = 'loss';
  button.append(node('span', k), node('strong', delta(g.gain)));
  button.addEventListener('click', () => inspect(k));
  $('blocks').append(button);
}
inspect('0');

const pages = [...document.querySelectorAll('main > section')];
const site = 'https://burkesquires.github.io/weightscan/';
let current = 0;
pages.forEach((page, i) => {
  const title = page.querySelector('h1,h2').textContent;
  $('topics').add(new Option((i+1) + '. ' + title, page.id));
  if (!i) return;
  const chapter = node('p', page.dataset.chapter, 'chapter');
  page.prepend(chapter);
  const source = node('a', page.dataset.source);
  source.href = 'https://github.com/burkesquires/weightscan/blob/main/' + page.dataset.ref;
  const footer = node('div', undefined, 'source');
  const link = node('a', 'Weightscan ' + data.version + '  /  ' + (i+1) + ' of ' + pages.length, 'print');
  link.href = site + '#' + page.id;
  footer.append(source, link);
  page.append(footer);
});
function show() {
  current = Math.max(0, pages.findIndex(el => el.id === location.hash.slice(1)));
  pages.forEach((page, i) => { page.hidden = i !== current; });
  const active = pages[current];
  $('prev').disabled = current === 0;
  $('next').textContent = current === pages.length - 1 ? 'Restart' : 'Next →';
  $('topics').value = active.id;
  $('position').textContent = (current + 1) + ' / ' + pages.length;
  $('announce').textContent = $('topics').selectedOptions[0].textContent;
  document.documentElement.style.setProperty('--position', ((current + 1) * 100 / pages.length) + '%');
  window.scrollTo(0,0);
}
function go(i) {
  if (i >= 0 && i < pages.length) location.hash = pages[i].id;
}
$('begin').onclick = () => go(1);
$('prev').onclick = () => go(current - 1);
$('next').onclick = () => go((current + 1) % pages.length);
$('topics').onchange = () => { location.hash = $('topics').value; $('topics').blur(); };
window.addEventListener('hashchange', show);
window.addEventListener('keydown', e => {
  if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches('select,input,textarea')) return;
  const keys = {ArrowLeft: current - 1, ArrowRight: current + 1, Home: 0, End: pages.length - 1};
  if (Object.hasOwn(keys, e.key)) { e.preventDefault(); go(keys[e.key]); }
});
let swipe;
$('lesson').addEventListener('touchstart', e => {
  swipe = e.touches.length === 1 && !e.target.closest('button,a,input,label') ? e.touches[0] : null;
}, {passive:true});
$('lesson').addEventListener('touchend', e => {
  if (!swipe) return;
  const dx = e.changedTouches[0].clientX - swipe.clientX;
  const dy = e.changedTouches[0].clientY - swipe.clientY;
  if (Math.abs(dx) > Math.max(60, Math.abs(dy) * 2)) go(current + (dx < 0 ? 1 : -1));
  swipe = null;
}, {passive:true});
$('share').onclick = async () => {
  const url = site + '#' + pages[current].id;
  try {
    await navigator.clipboard.writeText(url);
    $('share').textContent = 'Copied';
    setTimeout(() => { $('share').textContent = 'Copy link'; }, 1800);
  } catch { window.prompt('Copy this link', url); }
};
show();
