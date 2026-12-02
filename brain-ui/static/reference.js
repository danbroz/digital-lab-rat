// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const $ = id => document.getElementById(id);
const pageSize = 5;
const sourceView = {request: null, loaded: null};
const state = {
  catalog: null,
  models: new Map(),
  parameters: [],
  chapters: new Map(),
  edits: new Map(),
  scope: 'all',
  query: '',
  source: '',
  page: 0,
  lastRun: null,
  restoredRun: null,
  lastInputs: {},
  busy: false,
  requestVersion: 0,
};
const format = number => number.toLocaleString('en-US');
const plural = (number, unit) => `${format(number)} ${unit}${number === 1 ? '' : 's'}`;
const valueOf = parameter => state.edits.get(parameter.key) ?? parameter.reference;
const node = (type, className, value) => {
  const el = document.createElement(type);
  if (className) el.className = className;
  if (value !== undefined) el.textContent = value;
  return el;
};

function libraryLink(model, tab, label) {
  const link = node('a', '', label);
  link.href = '/?' + new URLSearchParams({model, tab});
  link.target = '_blank';
  link.rel = 'noopener';
  link.setAttribute('aria-label', label + ' (opens in a new tab)');
  return link;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('The application did not return model data. Try again.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The request could not be completed.');
  return data;
}

function sourceAddress(selection) {
  const separator = selection.indexOf(':');
  return new URLSearchParams({tab: 'source', [selection.slice(0, separator)]: selection.slice(separator + 1)});
}

function updateTabAddress(id) {
  const url = new URL(window.location.href);
  for (const key of ['tab', 'model', 'file']) url.searchParams.delete(key);
  if (id !== 'molecular-tab') for (const key of ['pair','compound','target','study','coupling','input_key','input_value','mview']) url.searchParams.delete(key);
  if (id === 'source-tab') {
    for (const [key, value] of sourceAddress($('source-file').value)) url.searchParams.set(key, value);
  } else if (id === 'molecular-tab') {
    url.searchParams.set('tab', 'molecular');
    if (molecularModel) url.searchParams.set('model', molecularModel);
  } else if (id === 'method-tab') {
    url.searchParams.set('tab', 'methods');
  }
  history.replaceState(history.state, '', url);
}

function showSourceError(message, allowRetry) {
  $('source-status').textContent = '';
  $('source-error-text').textContent = message;
  $('source-retry').hidden = !allowRetry;
  $('source-error').hidden = false;
}

async function readSelectedSource() {
  const selection = $('source-file').value;
  if (sourceView.loaded === selection || sourceView.request?.selection === selection) return;
  sourceView.request?.controller.abort();
  sourceView.request = null;
  sourceView.loaded = null;
  const code = $('source-code');
  const scroll = $('source-code-scroll');
  code.textContent = '';
  scroll.hidden = true;
  $('source-error').hidden = true;
  const isModel = selection.startsWith('model:');
  const file = selection.slice(isModel ? 6 : 5);
  if (isModel && !state.catalog) {
    $('source-status').textContent = 'Waiting for the model library…';
    return;
  }
  if (isModel ? !state.models.has(file) : !$('workbench-files').contains($('source-file').selectedOptions[0])) {
    showSourceError('This file is outside the reference library. Choose a file from the list.', false);
    return;
  }
  $('source-status').textContent = 'Loading Python source…';
  const controller = new AbortController();
  const pending = {selection, controller};
  sourceView.request = pending;
  try {
    const query = new URLSearchParams(isModel ? {model: file} : {file});
    const path = isModel ? '/api/source?' : '/api/reference/source?';
    const data = await request(path + query, {signal: controller.signal});
    if (sourceView.request !== pending) return;
    const matches = isModel ? data.model_id === file : data.source === 'brain-ui/' + file;
    if (!matches || typeof data.content !== 'string') throw new Error('The returned source does not match the selected file.');
    code.textContent = data.content;
    scroll.hidden = false;
    scroll.scrollTo(0, 0);
    const lines = data.content.split('\n').length - Number(data.content.endsWith('\n'));
    $('source-status').textContent = file + ' · ' + plural(lines, 'line');
    sourceView.loaded = selection;
  } catch (error) {
    if (sourceView.request === pending && !controller.signal.aborted) showSourceError(error.message, true);
  } finally {
    if (sourceView.request === pending) sourceView.request = null;
  }
}

function renderSourceFiles() {
  const select = $('source-file');
  const selected = select.selectedOptions[0];
  const options = [...state.models.values()].map(model => new Option(model.name, 'model:' + model.id));
  if (selected.parentElement.id === 'model-files' && !options.some(option => option.value === selected.value)) {
    options.unshift(selected);
  }
  $('model-files').replaceChildren(...options);
  select.value = selected.value;
  if (!$('source-panel').hidden) readSelectedSource();
}

function selectTab(id, focus = false) {
  hideTermHelp();
  $('run-actions').hidden = id !== 'sim-tab';
  $('run').hidden = id !== 'sim-tab';
  for (const tab of document.querySelectorAll('.ref-tabs [role="tab"]')) {
    const active = tab.id === id;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    tab.classList.toggle('active', active);
    $(tab.getAttribute('aria-controls')).hidden = !active;
    if (active && focus) tab.focus();
  }
  updateTabAddress(id);
  if (id === 'source-tab') readSelectedSource();
  if (id === 'sim-tab') showHomeTime();
  if (id === 'molecular-tab') showMolecular();
}

function setBrowse(open) {
  document.querySelector('.ref-sidebar').classList.toggle('open', open);
  $('browse-toggle').setAttribute('aria-expanded', String(open));
}

function selectScope(scope) {
  state.scope = scope;
  state.page = 0;
  state.query = '';
  state.source = '';
  $('parameter-search').value = '';
  setBrowse(false);
  selectTab('sim-tab');
  renderScope();
  renderSources();
  renderParameters();
  if (window.matchMedia('(max-width: 920px)').matches) {
    $('editor').scrollIntoView({block: 'start'});
    $('parameter-search').focus({preventScroll: true});
  }
}

function renderScope() {
  for (const button of document.querySelectorAll('.scope-button')) {
    if (button.dataset.scope === state.scope) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
  }
  $('edit-count').textContent = format(state.edits.size);
}

function makeChapterNav() {
  const fragment = document.createDocumentFragment();
  const chapters = [...state.chapters.values()].sort((a, b) => a.order - b.order);
  for (const chapter of chapters) {
    const button = node('button', 'scope-button chapter-button');
    button.type = 'button';
    button.dataset.scope = chapter.id;
    button.append(node('span', '', chapter.name), node('small', '', format(chapter.keys.size)));
    button.setAttribute('aria-label', chapter.name + ', ' + plural(chapter.keys.size, 'parameter'));
    button.addEventListener('click', () => selectScope(chapter.id));
    fragment.append(button);
  }
  $('ref-chapters').replaceChildren(fragment);
  $('all-scope').dataset.scope = 'all';
  $('edit-scope').dataset.scope = 'edited';
  renderScope();
}

function renderSources() {
  const select = $('source-filter');
  select.replaceChildren(new Option('All source models', ''));
  const chapter = state.chapters.get(state.scope);
  for (const model of state.models.values()) {
    if (!chapter || chapter.id === model.category.id) select.add(new Option(model.name, model.id));
  }
  select.value = state.source;
  updateDefaultComparisonLink();
}

function updateDefaultComparisonLink() {
  const link = $('source-default-comparison');
  link.hidden = !state.models.has(state.source);
  if (!link.hidden) link.href = '/?' + new URLSearchParams({model: state.source, tab: 'comparison'});
  else link.removeAttribute('href');
}

function parameterDefinition(p, use) {
  const explanations = [p.definition];
  if (use?.definition && use.definition !== p.definition) {
    explanations.push(state.models.get(use.model).name + '\n' + use.definition);
  }
  if (p.shared_key_note) explanations.push(p.shared_key_note);
  return explanations.join('\n\n');
}

function referenceSetting(p) {
  return 'Reference ' + p.reference.toFixed(2) + '. ' + p.reference_basis;
}

function sourceTerm(p, model) {
  return p.name + ' in ' + model.name;
}

function indexParameter(p) {
  // Each entry corresponds to one bubble or one explanation in the editor.
  const general = [
    searchEntry('Parameter definition', p.name + '\n' + parameterDefinition(p)),
    searchEntry('Reference setting', referenceSetting(p)),
  ];
  const circuit = circuitInputDefinition(p);
  if (circuit) general.push(searchEntry('Cortical pulse definition', p.name + '\n' + circuit));
  const bindings = p.uses.map(use => {
    const model = state.models.get(use.model);
    return {model: model.id, chapter: model.category.id, entries: [
      searchEntry(model.name, sourceTerm(p, model) + '\n' + use.definition),
      searchEntry(model.name, p.name + '\n' + parameterDefinition(p, use)),
    ]};
  });
  return {general, names: [p.name, p.key].map(name => ' ' + normalizeSearch(name)), bindings};
}

function matchingParameters(excerpts = new Map(), search = parameterQuery(state.query)) {
  const chapter = state.chapters.get(state.scope);
  const exact = [];
  const matches = [];
  for (const p of state.parameters) {
    if (chapter && !chapter.keys.has(p.key) || state.scope === 'edited' && !state.edits.has(p.key) ||
        state.source && !p.models.includes(state.source)) continue;
    if (search.query && p.search.names.includes(' ' + search.query)) {
      exact.push(p);
      continue;
    }
    if (search.query && !p.search.names.some(search.matches)) {
      const matchesEntry = entry => search.matches(entry.normalized);
      let entry = p.search.general.find(matchesEntry);
      for (const binding of p.search.bindings) {
        if (entry) break;
        if ((!chapter || binding.chapter === chapter.id) && (!state.source || binding.model === state.source)) {
          entry = binding.entries.find(matchesEntry);
        }
      }
      if (!entry) continue;
      excerpts.set(p.key, entry);
    }
    matches.push(p);
  }
  return exact.concat(matches);
}

function referenceDetails(p) {
  const details = node('details', 'source-info');
  details.append(node('summary', '', 'Definition & ' + plural(p.models.length, 'source')));
  details.append(node('p', '', p.definition), node('code', '', p.key));
  if (p.shared_key_note) details.append(node('p', '', p.shared_key_note));
  details.append(node('p', '', referenceSetting(p)));
  const sources = node('ul', 'result-source');
  for (const use of p.uses) {
    const li = node('li');
    const model = state.models.get(use.model);
    li.append(libraryLink(use.model, 'source', model.name));
    appendTermHelp(li, sourceTerm(p, model), use.definition);
    li.append(' · ' + use.origin + ' ' + use.default);
    if (use.definition) li.append(node('p', 'binding-definition', use.definition));
    li.append(libraryLink(use.model, 'comparison', 'Compare model defaults ↗'));
    sources.append(li);
  }
  details.append(sources);
  return details;
}

function rememberValue(p, value) {
  hideTermHelp();
  if (value === p.reference) state.edits.delete(p.key);
  else state.edits.set(p.key, value);
  renderActivity();
}

function makeParameter(p, entry, search) {
  const row = node('div', 'parameter-row');
  const heading = node('div', 'parameter-heading');
  const label = node('label', '', p.name);
  const labelGroup = node('div', 'parameter-term');
  labelGroup.append(label);
  const selectedUse = p.uses.find(use => use.model === state.source);
  appendTermHelp(labelGroup, p.name, parameterDefinition(p, selectedUse));
  const number = node('input', 'parameter-number');
  const range = node('input', 'parameter-range');
  const caption = node('div', 'range-caption');
  const center = node('span');
  const impact = parameterImpact(p, p.models.length, true);
  impact.id = 'impact-' + p.key;
  number.id = 'number-' + p.key;
  label.htmlFor = number.id;
  number.type = 'number';
  range.type = 'range';
  range.setAttribute('aria-label', p.name + ' slider');
  number.required = true;
  for (const input of [number, range]) {
    input.setAttribute('aria-describedby', impact.id);
    input.min = p.min;
    input.max = p.max;
    input.step = p.step;
  }
  const updateTrack = value => {
    row.dataset.edited = String(value !== p.reference);
    range.value = value;
    range.style.setProperty('--range-fill', (100 * (value - p.min) / (p.max - p.min)) + '%');
    center.textContent = 'Reference ' + p.reference.toFixed(2);
  };
  const restore = () => {
    const value = valueOf(p);
    const formatted = value.toFixed(2);
    const precise = value !== Number(formatted);
    number.step = precise ? 'any' : p.step;
    number.value = precise ? String(value) : formatted;
    number.removeAttribute('aria-invalid');
    updateTrack(value);
  };
  restore();
  number.addEventListener('input', () => {
    if (!number.validity.valid || !Number.isFinite(number.valueAsNumber)) {
      number.setAttribute('aria-invalid', 'true');
      return;
    }
    number.removeAttribute('aria-invalid');
    rememberValue(p, number.valueAsNumber);
    updateTrack(number.valueAsNumber);
  });
  number.addEventListener('blur', () => {
    if (number.hasAttribute('aria-invalid')) {
      $('announcement').textContent = p.name + ' restored to ' + valueOf(p) + '. Choose a number from 0 to 1 in steps of 0.01.';
    }
    restore();
    if (state.scope === 'edited' && !state.edits.has(p.key)) renderParameters();
  });
  range.addEventListener('input', () => {
    rememberValue(p, Number(range.value));
    restore();
  });
  range.addEventListener('change', () => {
    if (state.scope === 'edited' && !state.edits.has(p.key)) renderParameters();
  });
  heading.append(labelGroup, number);
  caption.append(node('span', '', String(p.min)), center, node('span', '', String(p.max)));
  row.append(heading, impact);
  if (entry) row.append(parameterExcerpt(entry, search));
  row.append(range, caption, referenceDetails(p));
  return row;
}

function renderParameters() {
  hideTermHelp();
  const search = parameterQuery(state.query);
  const excerpts = new Map();
  const matches = matchingParameters(excerpts, search);
  const pages = Math.ceil(matches.length / pageSize);
  state.page = Math.min(state.page, Math.max(0, pages - 1));
  const start = state.page * pageSize;
  const scopeName = state.chapters.get(state.scope)?.name ||
    (state.scope === 'edited' ? 'Edited parameters' : 'All parameters');
  $('params-context').textContent = matches.length
    ? `${scopeName} · ${format(start + 1)}–${format(Math.min(start + pageSize, matches.length))} of ${format(matches.length)}`
    : scopeName + ' · 0 matches';
  const rows = matches.slice(start, start + pageSize).map(p => makeParameter(p, excerpts.get(p.key), search));
  if (!rows.length) {
    const message = state.scope === 'edited' && !state.edits.size
      ? 'Your edits will appear here when you change a parameter.'
      : 'No parameters match these filters. Change the search or source model.';
    rows.push(node('p', 'empty-filter', message));
  }
  $('parameter-rows').replaceChildren(...rows);
  $('pager').hidden = pages <= 1;
  $('previous').disabled = state.page === 0;
  $('next').disabled = state.page >= pages - 1;
  $('page-count').textContent = 'Page ' + (state.page + 1) + ' of ' + pages;
}

function renderDistribution() {
  const base = [0, 0, 0, 0, 0];
  const scenario = [0, 0, 0, 0, 0];
  const bin = value => Math.min(4, Math.floor(value * 5));
  for (const parameter of state.parameters) {
    base[bin(parameter.reference)]++;
    scenario[bin(valueOf(parameter))]++;
  }
  const max = Math.max(1, ...base, ...scenario);
  const fragment = document.createDocumentFragment();
  const descriptions = [];
  const labels = ['0–<.2', '.2–<.4', '.4–<.6', '.6–<.8', '.8–1'];
  labels.forEach((label, i) => {
    const column = node('div', 'chart-bin');
    const tracks = node('div', 'chart-tracks');
    const refBar = node('i', 'chart-bar reference');
    const curBar = node('i', 'chart-bar scenario');
    refBar.style.height = (base[i] / max * 100) + '%';
    curBar.style.height = (scenario[i] / max * 100) + '%';
    const description = label + ': reference ' + base[i] + ', scenario ' + scenario[i];
    descriptions.push(description);
    column.title = description;
    tracks.append(refBar, curBar);
    column.append(node('span', 'chart-bin-value', format(scenario[i])), tracks, node('span', 'bin-label', label));
    fragment.append(column);
  });
  $('profile-chart').replaceChildren(fragment);
  $('profile-chart').setAttribute('aria-label', 'Parameter counts by input value. ' + descriptions.join('. '));
}

function isCurrentRun() {
  const inputs = state.lastInputs;
  return Object.keys(inputs).length === state.edits.size &&
    [...state.edits].every(([key, value]) => inputs[key] === value);
}

let timeModel = '';
let molecularModel = '';

function showMolecular() {
  if (!state.catalog || $('molecular-panel').hidden) return;
  if (!state.models.has(molecularModel)) {
    molecularModel = state.models.has(state.source) ? state.source : 'major_depressive_disorder_model.py';
  }
  molecularTargets.show({
    model: state.models.get(molecularModel), choices: [...state.models.values()], token: state.catalog.token,
    onModel(id) {
      molecularModel = id;
      updateTabAddress('molecular-tab');
      showMolecular();
    }
  });
}
function showHomeTime() {
  if ($('sim-panel').hidden || !state.catalog) return;
  if (!state.models.has(timeModel)) timeModel = state.models.has(state.source) ? state.source :
    state.models.has('Bipolar-I-Disorder.py') ? 'Bipolar-I-Disorder.py' : state.models.keys().next().value;
  const model = state.models.get(timeModel);
  homeTime.show({model, token:state.catalog.token, choices:[...state.models.values()],
    select(id) { timeModel = id; showHomeTime(); },
    editorLabel:'Current reference workspace inputs',
    inputs() {
      const parameters = {};
      for (const p of state.parameters) {
        if (!p.models.includes(model.id)) continue;
        const v = valueOf(p);
        if (!Number.isFinite(v) || v < p.min || v > p.max) throw new Error('Check the input for ' + p.name + '.');
        parameters[p.key] = v;
      }
      return parameters;
    }});
}

function renderActivity() {
  homeTime.edited();
  const edits = state.edits.size;
  $('changed-models').disabled = state.busy;
  $('all-result-models').disabled = state.busy;
  $('changed-outputs').disabled = state.busy;
  renderScope();
  renderDistribution();
  $('clear-edits').disabled = edits === 0;
  $('profile-status').textContent = edits ? plural(edits, 'edit') : 'Reference';
  $('profile-status').classList.toggle('edited', Boolean(edits));
  $('run').disabled = !state.catalog || state.busy;
  $('run-from-editor').disabled = $('run').disabled;
  const runAction = state.restoredRun ? 'Run again with current code' : 'Run simulation';
  $('run-label').textContent = state.busy ? 'Running simulation…' : runAction;
  $('editor-run-label').textContent = $('run-label').textContent;
  $('run-note').textContent = edits
    ? plural(edits, 'changed input') + ' across the full scenario.'
    : 'Run the unchanged reference or edit a parameter first.';
  window.dispatchEvent(new CustomEvent('reference-circuit-stale', {detail: !isCurrentRun()}));
  $('run-note').classList.toggle('sr-only', !state.lastRun || isCurrentRun());
  const status = $('result-status');
  status.className = 'result-status';
  if (state.busy) {
    status.textContent = 'Running';
    status.classList.add('running');
  } else if (!state.lastRun) {
    status.textContent = 'Ready to run';
  } else if (state.restoredRun) {
    status.textContent = isCurrentRun() ? 'Saved results' : 'Saved results · inputs edited';
    status.classList.add(isCurrentRun() ? 'complete' : 'stale');
    if (!isCurrentRun()) $('run-note').textContent = 'Run again with current code to compare your edited profile.';
  } else if (isCurrentRun()) {
    status.textContent = 'Complete';
    status.classList.add('complete');
  } else {
    status.textContent = 'Inputs changed';
    status.classList.add('stale');
    $('run-note').textContent = 'Run again to compare your current input profile.';
  }
}

function outputValue(value) {
  if (value === 0) return '0.0000';
  if (Math.abs(value) < 0.0001) return value.toExponential(1);
  return value.toFixed(4);
}

const outputColumns = [
  ['Output', 'A named quantity calculated by the selected source model. Its definition explains what the quantity represents in those equations.'],
  ['Reference', 'The value the selected model calculates from the fixed hypothetical reference inputs.'],
  ['Scenario', 'The value the selected model calculates from the inputs used in the last completed run.'],
  ['Change', 'The scenario output minus the reference output for this model. A positive value means the output increased.']
];

function makeSection(section, index) {
  const block = node('section', 'section-results');
  const heading = node('h3', 'section-results-heading');
  const toggle = node('button', 'section-results-toggle', section.name + ' (' + section.rows.length + ')');
  toggle.type = 'button';
  heading.append(toggle);
  appendTermHelp(heading, section.name, section.definition);
  const table = node('table', 'output-table');
  table.id = 'outputs-section-' + index;
  table.hidden = index !== 0;
  toggle.setAttribute('aria-controls', table.id);
  toggle.setAttribute('aria-expanded', String(!table.hidden));
  toggle.addEventListener('click', () => {
    hideTermHelp();
    table.hidden = !table.hidden;
    toggle.setAttribute('aria-expanded', String(!table.hidden));
  });
  table.setAttribute('aria-label', section.name + ' reference and scenario values');
  const head = table.createTHead().insertRow();
  for (const [name, explanation] of outputColumns) {
    const th = node('th');
    th.scope = 'col';
    th.append(node('span', '', name));
    appendTermHelp(th, name, explanation);
    head.append(th);
  }
  const body = table.createTBody();
  for (const row of section.rows) {
    const tr = body.insertRow();
    const term = tr.insertCell();
    term.className = 'output-term';
    term.append(node('span', '', row.name));
    appendTermHelp(term, row.name, row.definition);
    tr.insertCell().textContent = outputValue(row.reference);
    tr.insertCell().textContent = outputValue(row.value);
    const delta = tr.insertCell();
    delta.textContent = (row.delta > 0 ? '+' : '') + outputValue(row.delta);
    if (row.delta) delta.className = 'delta';
  }
  block.append(heading, table);
  return block;
}

function renderDetail(detail) {
  hideTermHelp();
  $('output-filter-label').hidden = false;
  const links = node('div', 'model-links');
  if (!state.restoredRun || state.models.has(detail.id)) {
    const source = node('a', '', state.restoredRun ? 'Current Python source' : 'Python source');
    const selection = 'model:' + detail.id;
    source.href = '/reference-brain?' + sourceAddress(selection);
    source.addEventListener('click', event => {
      if (event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      $('source-file').value = selection;
      selectTab('source-tab', true);
    });
    const timeLink = libraryLink(detail.id, 'comparison', 'Explore a current time course ↗');
    timeLink.href += '&view=time';
    links.append(source, timeLink, libraryLink(detail.id, 'comparison', state.restoredRun ? 'Compare current model defaults ↗' : 'Compare model defaults ↗'), libraryLink(detail.id, 'chapter', state.restoredRun ? 'Current companion chapter ↗' : 'Companion chapter ↗'));
  }
  let sections = detail.sections;
  if ($('changed-outputs').checked) {
    sections = sections.map(section => ({...section, rows: section.rows.filter(row => row.delta !== 0)}))
      .filter(section => section.rows.length);
  }
  const output = sections.length ? sections.map(makeSection) : [
    node('p', 'empty-filter', 'No outputs changed in this model. Clear the output filter to see all values.')
  ];
  $('result-detail').replaceChildren(links, ...output);
}

function renderStoredModel(data, id) {
  if (data.detail && data.detail.id === id) {
    renderDetail(data.detail);
    return;
  }
  $('output-filter-label').hidden = true;
  const model = data.models.find(item => item.id === id);
  if (!model) {
    $('result-detail').replaceChildren(node('p', 'empty-filter', 'No models changed in this run.'));
    return;
  }
  const name = node('h3', 'saved-model-heading', model.name);
  const count = node('p', '', plural(model.changed_outputs, 'output') + ' changed out of ' + format(model.total_outputs) +
    '. Largest absolute change: ' + outputValue(model.max_abs_delta) + '.');
  const note = node('p', '', 'This report stores a summary for this model. Run again with current code to calculate its individual outputs.');
  $('result-detail').replaceChildren(name, count, note);
}

function modelOptions(data, selectedId) {
  const onlyChanged = $('changed-models').getAttribute('aria-pressed') === 'true';
  const select = $('result-model');
  const models = data.models.filter(model => !onlyChanged || model.changed_outputs > 0).sort((a, b) =>
    Number(b.changed_outputs > 0) - Number(a.changed_outputs > 0) || a.name.localeCompare(b.name));
  select.replaceChildren(...models.map(model => new Option(
    model.name + (model.changed_outputs ? ' · ' + model.changed_outputs + ' changed' : ''), model.id)));
  if (models.some(model => model.id === selectedId)) select.value = selectedId;
  select.disabled = !models.length;
  select.hidden = !models.length;
  $('all-result-models').hidden = !onlyChanged;
  $('result-model-label').textContent = onlyChanged ? 'Inspect changed models' : 'Inspect model outputs';
  return select.value;
}

function renderResults(data) {
  $('result-empty').hidden = true;
  $('result-data').hidden = false;
  const c = data.counts;
  const button = $('changed-models');
  button.setAttribute('aria-pressed', 'false');
  button.setAttribute('aria-label', 'Filter to changed models, ' + plural(c.changed_models, 'model'));
  if (data.changed_inputs === 0) {
    $('run-summary-text').textContent = 'Unchanged reference. All ' + format(c.outputs) + ' outputs match across ' + format(c.models) + ' models. ';
    button.textContent = '0 changed models';
    $('run-summary-tail').textContent = '';
  } else {
    $('run-summary-text').textContent = plural(data.changed_inputs, 'edited input') + ' · ' + plural(c.changed_outputs, 'output') + ' changed across ';
    button.textContent = format(c.changed_models) + ' of ' + format(c.models) + ' models';
    $('run-summary-tail').textContent = '.';
  }
  $('changed-outputs').checked = false;
  const id = modelOptions(data, data.detail?.id);
  renderStoredModel(data, id);
}

function filterResultModels(onlyChanged) {
  const data = state.lastRun;
  if (!data || state.busy) return;
  $('changed-models').setAttribute('aria-pressed', String(onlyChanged));
  const select = $('result-model');
  const previous = select.value;
  const id = modelOptions(data, previous || data.detail?.id);
  if (id !== previous) selectResultModel();
  if (id) select.focus();
  else $('all-result-models').focus();
  $('announcement').textContent = 'Showing ' + plural(select.options.length, onlyChanged ? 'changed model' : 'model') + '.';
}

function postRun(parameters, model) {
  return request('/api/reference/run', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Run-Token': state.catalog.token},
    body: JSON.stringify({parameters, model, save_report: true}),
  });
}

function initialModel(inputs) {
  if (state.source) return state.source;
  const changed = state.parameters.filter(p => Object.hasOwn(inputs, p.key));
  const counts = new Map();
  for (const p of changed) {
    for (const id of p.models) counts.set(id, (counts.get(id) || 0) + 1);
  }
  if (counts.size) return [...counts].sort((a, b) => b[1] - a[1])[0][0];
  const models = [...state.models.values()];
  return (models.find(model => model.category.id === state.scope) || models[0]).id;
}

async function run() {
  $('saved-run-error').hidden = true;
  const version = ++state.requestVersion;
  state.busy = true;
  $('run-error').hidden = true;
  $('result-model').disabled = true;
  bindReportDownloads(null);
  renderActivity();
  const inputs = Object.fromEntries(state.edits);
  try {
    const inspected = $('result-model').value;
    const model = state.restoredRun && state.models.has(inspected) ? inspected : initialModel(inputs);
    const data = await postRun(inputs, model);
    if (version !== state.requestVersion) return;
    savedRunImport.finishLiveRun();
    state.lastInputs = inputs;
    state.lastRun = data;
    renderResults(data);
    window.dispatchEvent(new CustomEvent('reference-circuit', {detail: data.circuit}));
    $('announcement').textContent = $('run-summary').textContent;
    const affectsPulse = Object.keys(inputs).length === 0 ||
      Object.keys(data.circuit?.inputs || {}).some(key => Object.hasOwn(inputs, key));
    const destination = affectsPulse && !$('circuit-panel').hidden ? $('circuit-panel') : $('results-title');
    destination.tabIndex = -1;
    destination.focus({preventScroll: true});
    if (window.matchMedia('(max-width: 920px)').matches) destination.scrollIntoView({block: 'start'});
  } catch (error) {
    if (version !== state.requestVersion) return;
    if (state.lastRun && !state.restoredRun) renderResults(state.lastRun);
    $('run-error').textContent = error.message;
    $('run-error').hidden = false;
  } finally {
    if (version === state.requestVersion) {
      state.busy = false;
      $('result-model').disabled = !state.lastRun;
      bindReportDownloads(state.lastRun);
      renderActivity();
    }
  }
}

async function selectResultModel() {
  hideTermHelp();
  const version = ++state.requestVersion;
  const id = $('result-model').value;
  if (!id || state.restoredRun || state.lastRun.detail?.id === id) {
    renderStoredModel(state.lastRun, id);
    bindReportDownloads(state.lastRun);
    return;
  }
  $('output-filter-label').hidden = true;
  $('result-detail').textContent = 'Loading model outputs…';
  bindReportDownloads(null);
  try {
    const data = await postRun(state.lastInputs, id);
    if (version !== state.requestVersion) return;
    state.lastRun = data;
    renderDetail(data.detail);
    bindReportDownloads(data);
    $('announcement').textContent = 'Showing outputs for ' + data.detail.name + '.';
  } catch (error) {
    if (version !== state.requestVersion) return;
    const message = node('p', 'error-message', error.message + ' ');
    message.setAttribute('role', 'alert');
    const retry = node('button', 'inline-action', 'Retry');
    retry.type = 'button';
    retry.addEventListener('click', selectResultModel);
    message.append(retry);
    $('result-detail').replaceChildren(message);
  }
}

const reportDownload = {run: null, controller: null};
const reportButtons = [...$('download-actions').querySelectorAll('[data-format]')];
const reportTypes = {pdf: 'application/pdf', txt: 'text/plain', md: 'text/markdown', json: 'application/json'};

function syncReportButtons() {
  for (const button of reportButtons) {
    const available = state.restoredRun && reportDownload.run
      ? button.dataset.format === 'json' : reportDownload.run?.downloads?.[button.dataset.format];
    button.disabled = Boolean(reportDownload.controller) || !available;
  }
  $('download-actions').setAttribute('aria-busy', String(Boolean(reportDownload.controller)));
}

function bindReportDownloads(run) {
  // Rebinding cancels a slow download for the previously selected profile or model.
  reportDownload.controller?.abort();
  reportDownload.controller = null;
  reportDownload.run = run;
  $('download-error').hidden = true;
  $('download-status').textContent = '';
  $('download-description').textContent = state.restoredRun && run
    ? 'Original JSON · ' + state.restoredRun.file.name
    : run ? 'Last completed run · ' + run.detail.name : 'Waiting for the selected results.';
  $('download-source-note').textContent = state.restoredRun
    ? 'Save a copy of the original JSON. Run again with current code to generate reports for a new comparison.'
    : 'All formats include the simulation source. Open the PDF’s attachments panel for the complete source ZIP and the inputs for this run.';
  syncReportButtons();
}

function saveDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = node('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function downloadReport(format) {
  const snapshot = reportDownload.run;
  if (state.restoredRun && snapshot) {
    if (format === 'json') {
      saveDownload(state.restoredRun.file, 'reference-brain-comparison.json');
      $('download-status').textContent = 'Original JSON download started.';
    }
    return;
  }
  const path = snapshot?.downloads?.[format];
  if (!path || reportDownload.controller) return;
  const controller = new AbortController();
  reportDownload.controller = controller;
  const label = format === 'md' ? 'Markdown' : format.toUpperCase();
  $('download-error').hidden = true;
  $('download-status').textContent = 'Preparing ' + label + ' download…';
  syncReportButtons();
  try {
    const response = await fetch(path, {signal: controller.signal});
    const mime = response.headers.get('content-type')?.split(';')[0].trim();
    if (!response.ok) {
      const error = mime === 'application/json' ? await response.json() : null;
      throw new Error(error?.error || 'The saved report could not be retrieved.');
    }
    if (mime !== reportTypes[format]) throw new Error('The server returned an unexpected report format.');
    const blob = await response.blob();
    if (reportDownload.controller !== controller) return;
    const filename = /filename="([^"]+)"/i.exec(response.headers.get('content-disposition') || '')?.[1];
    saveDownload(blob, format === 'json' ? 'reference-brain-comparison.json' :
      filename || 'reference-brain-' + snapshot.id.slice(0, 8) + '.' + format);
    $('download-status').textContent = label + ' download started.';
  } catch (error) {
    if (controller.signal.aborted || reportDownload.controller !== controller) return;
    $('download-status').textContent = '';
    $('download-error-text').textContent = label + ' download failed. ' + error.message;
    $('download-retry').dataset.format = format;
    $('download-error').hidden = false;
  } finally {
    if (reportDownload.controller === controller) {
      reportDownload.controller = null;
      syncReportButtons();
    }
  }
}

async function loadCatalog() {
  $('load-error').hidden = true;
  try {
    const data = await request('/api/reference');
    state.models = new Map(data.models.map(m => [m.id, m]));
    state.chapters.clear();
    for (const {category} of data.models) {
      if (!state.chapters.has(category.id)) state.chapters.set(category.id, {...category, keys: new Set()});
    }
    for (const p of data.parameters) {
      p.search = indexParameter(p);
      for (const model of p.models) state.chapters.get(state.models.get(model).category.id).keys.add(p.key);
    }
    // Expose the controls that drive the pulse figure first, then the most widely shared inputs.
    const pulseInputs = new Set(Object.keys(data.circuit?.inputs || {}));
    state.parameters = data.parameters.sort((a, b) =>
      Number(pulseInputs.has(b.key)) - Number(pulseInputs.has(a.key)) ||
      b.models.length - a.models.length || a.name.localeCompare(b.name));
    state.catalog = data;
    const linkedModel = entrance.get('model');
    if (!state.restoredRun && !entrance.has('tab') && state.models.has(linkedModel)) state.source = linkedModel;
    renderSourceFiles();
    for (const name of ['parameters', 'models', 'chapters']) $('metric-' + name).textContent = format(data.counts[name]);
    $('all-count').textContent = format(data.counts.parameters);
    $('method-text').textContent = data.method;
    $('parameter-search').disabled = false;
    $('source-filter').disabled = false;
    window.dispatchEvent(new CustomEvent('reference-circuit-parameters', {
      detail: data.parameters.filter(p => pulseInputs.has(p.key)),
    }));
    if (state.restoredRun) {
      savedRunImport.reconcileInputs();
      state.scope = state.edits.size ? 'edited' : 'all';
      renderResults(state.lastRun);
    }
    window.dispatchEvent(new CustomEvent('reference-circuit', {detail: state.restoredRun?.data.circuit ?? data.circuit}));
    makeChapterNav();
    renderSources();
    renderParameters();
    renderActivity();
    showHomeTime();
    showMolecular();
  } catch (error) {
    homeTime.show({unavailable:'Load the reference library to explore disorder time courses.'});
    $('load-error-text').textContent = 'The reference library could not load. ' + error.message;
    if (!state.restoredRun) window.dispatchEvent(new CustomEvent('reference-circuit', {detail: null}));
    $('params-context').textContent = 'Parameter library unavailable.';
    $('run-note').textContent = 'Load the library to run a simulation.';
    $('load-error').hidden = false;
    if (!$('source-panel').hidden && $('source-file').value.startsWith('model:') && !state.catalog) {
      showSourceError('The selected disorder file requires the model library. Retry loading the library.', true);
    }
  }
}

$('browse-toggle').addEventListener('click', () => setBrowse($('browse-toggle').getAttribute('aria-expanded') !== 'true'));
$('all-scope').addEventListener('click', () => { if (state.catalog) selectScope('all'); });
$('edit-scope').addEventListener('click', () => { if (state.catalog) selectScope('edited'); });
$('parameter-search').addEventListener('input', event => {
  state.query = normalizeSearch(event.target.value);
  state.page = 0;
  renderParameters();
});
$('source-filter').addEventListener('change', event => {
  state.source = event.target.value;
  if (state.source) { timeModel = state.source; showHomeTime(); }
  updateDefaultComparisonLink();
  state.page = 0;
  renderParameters();
});
for (const [id, direction] of [['previous', -1], ['next', 1]]) {
  $(id).addEventListener('click', () => {
    state.page += direction;
    renderParameters();
    $('announcement').textContent = $('params-context').textContent;
  });
}
$('clear-edits').addEventListener('click', () => {
  state.edits.clear();
  renderParameters();
  renderActivity();
  $('announcement').textContent = 'All parameters restored to their reference values.';
});
const tabs = [...document.querySelectorAll('.ref-tabs [role="tab"]')];
for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => selectTab(tab.id));
  tab.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    let next = (index + (event.key === 'ArrowLeft' ? -1 : 1) + tabs.length) % tabs.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = tabs.length - 1;
    selectTab(tabs[next].id, true);
  });
}
$('source-file').addEventListener('change', () => {
  updateTabAddress('source-tab');
  readSelectedSource();
});
$('source-retry').addEventListener('click', () => {
  if (!state.catalog && $('source-file').value.startsWith('model:')) loadCatalog();
  else readSelectedSource();
});
$('run').addEventListener('click', run);
$('run-from-editor').addEventListener('click', run);
$('result-model').addEventListener('change', selectResultModel);
$('changed-models').addEventListener('click', () => filterResultModels($('changed-models').getAttribute('aria-pressed') !== 'true'));
$('all-result-models').addEventListener('click', () => filterResultModels(false));
$('changed-outputs').addEventListener('change', () => {
  if (state.lastRun?.detail?.id === $('result-model').value) renderDetail(state.lastRun.detail);
});
for (const button of reportButtons) {
  button.addEventListener('click', () => downloadReport(button.dataset.format));
}
$('download-retry').addEventListener('click', event => downloadReport(event.currentTarget.dataset.format));
$('retry').addEventListener('click', loadCatalog);
window.addEventListener('reference-find-parameter', event => {
  if (!state.catalog || !state.parameters.some(p => p.key === event.detail)) return;
  selectScope('all');
  $('parameter-search').value = event.detail;
  state.query = normalizeSearch(event.detail);
  renderParameters();
  const control = $('number-' + event.detail);
  control?.focus({preventScroll: true});
  $('editor').scrollIntoView({block: 'start'});
});
const entrance = new URLSearchParams(window.location.search);
if (entrance.get('tab') === 'source') {
  const kind = entrance.has('model') ? 'model' : 'file';
  const file = entrance.get(kind);
  if (file) {
    const select = $('source-file');
    const value = kind + ':' + file;
    if (![...select.options].some(option => option.value === value)) {
      // Keep a linked file selected while the disorder catalog is loading.
      const pending = new Option(file, value);
      pending.disabled = true;
      $('model-files').append(pending);
    }
    select.value = value;
  }
  selectTab('source-tab');
} else if (entrance.get('tab') === 'molecular') {
  molecularModel = entrance.get('model') || '';
  selectTab('molecular-tab');
} else if (entrance.get('tab') === 'methods') {
  selectTab('method-tab');
}
loadCatalog();
