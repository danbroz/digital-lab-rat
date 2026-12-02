// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const $ = (id) => document.getElementById(id);
const state = { models: [], token: '', selected: null, inputs: new Map(), results: new Map(), chapters: new Map(), chapterController: null, sources: new Map(), sourceController: null, running: null, activeTab: 'simulation', libraryQuery: '' };
const literatureState = { model: null, controller: null, query: '', page: 1, totalPages: 1 };
const svgNS = 'http://www.w3.org/2000/svg';

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function announce(message) { $('announcement').textContent = message; }
function showError(id, message) { const box = $(id); box.textContent = message || ''; box.hidden = !message; }
function setText(id, text) { $(id).textContent = text || ''; }
function glyph() {
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 20 20'); svg.setAttribute('fill', 'none'); svg.setAttribute('aria-hidden', 'true'); svg.classList.add('model-glyph');
  const path = document.createElementNS(svgNS, 'path');
  path.setAttribute('d', 'M5 13C2 16 1 13 2 11M5 13c-2-4 1-7 5-6l2 1m-1 5c-1 2-4 2-6 0m6 0h3l4-2-3-2h-1m-3 4-1 2h3M6 14l-1 1h3M17 11l2-1m-2 2 2 1M14 8a2.4 2.4 0 1 0-4-2 2.4 2.4 0 0 0 4 2');
  path.setAttribute('stroke', 'currentColor'); path.setAttribute('stroke-width', '1.2'); path.setAttribute('stroke-linecap', 'round'); path.setAttribute('stroke-linejoin', 'round'); svg.append(path); return svg;
}

async function request(url, options = {}) {
  const response = await fetch(url, { credentials: 'same-origin', cache: 'no-store', ...options });
  let data;
  try { data = await response.json(); } catch (_) { throw new Error('The server returned an unreadable response. Please try again.'); }
  if (!response.ok || data.error) throw new Error(data.error || `The request could not be completed (${response.status}).`);
  return data;
}

const modelCountsByInput = new Map();
const modelInputSearch = new WeakMap();
let showAdditionalModels = false;

function indexModelInputs(models) {
  modelCountsByInput.clear();
  for (const model of models) {
    if (!model.available || model.duplicate_of) continue;
    for (const key of new Set(model.parameters.map(p => p.key))) {
      modelCountsByInput.set(key, (modelCountsByInput.get(key) || 0) + 1);
    }
  }
}

function modelInputDefinition(parameter, model) {
  const parts = [parameter.definition];
  if (parameter.source_definition && parameter.source_definition !== parameter.definition) {
    parts.push(model.name + '\n' + parameter.source_definition);
  }
  const circuit = circuitInputGlossary.get(parameter.key);
  if (circuit) parts.push('In the reference brain’s illustrative circuit, ' + circuit.effect);
  return parts.filter(Boolean).join('\n\n');
}

function modelInputMatch(p, model, search) {
  // A reopened report can supply historical definitions outside the current catalog.
  let entries = modelInputSearch.get(p);
  if (!entries) {
    entries = [searchEntry('Parameter name', p.name), searchEntry('Source key', p.key),
      searchEntry('Parameter definition', p.name + '\n' + (p.definition || ''))];
    if (p.source_definition) entries.push(searchEntry(model.name, p.name + '\n' + model.name + '\n' + p.source_definition));
    const circuit = circuitInputGlossary.get(p.key);
    if (circuit) {
      entries.push(searchEntry('Reference brain pulse definition', p.name + '\nIn the reference brain’s illustrative circuit, ' + circuit.effect));
    }
    entries.push(searchEntry(model.name, p.name + '\n' + modelInputDefinition(p, model)));
    modelInputSearch.set(p, entries);
  }
  return entries.find(entry => search.matches(entry.normalized));
}

function renderLibrary() {
  const search = parameterQuery($('model-search').value.replace(/\bhording\b/gi, 'hoarding'));
  const query = search.query;
  const list = $('model-list');
  const queryChanged = query !== state.libraryQuery; state.libraryQuery = query;
  const previousScrollTop = queryChanged ? 0 : list.scrollTop; const previousScrollLeft = queryChanged ? 0 : list.scrollLeft;
  const focusedModel = list.contains(document.activeElement) ? document.activeElement.closest('.model-button')?.dataset.model : null;
  list.replaceChildren();
  if (queryChanged) showAdditionalModels = false;
  const named = [];
  const inputMatches = new Map();
  for (const model of state.models) {
    const names = [model.name, model.id, model.category?.name || ''];
    if (!query || names.some(name => search.matches(' ' + normalizeSearch(name)))) {
      named.push(model);
      continue;
    }
    const displayedModel = disorderHistory.opened.get(model.id)?.model || model;
    for (const p of displayedModel.parameters) {
      const entry = modelInputMatch(p, displayedModel, search);
      if (entry) {
        inputMatches.set(model, {parameter: p, entry});
        break;
      }
    }
  }
  const models = named.length && !showAdditionalModels ? named : named.concat([...inputMatches.keys()]);
  if (named.length && inputMatches.size) {
    const more = element('button', 'definition-matches-toggle',
      (showAdditionalModels ? 'Hide ' : 'Include ') + inputMatches.size + ' more ' +
      (inputMatches.size === 1 ? 'model' : 'models') + ' matching input text');
    more.type = 'button';
    more.setAttribute('aria-expanded', String(showAdditionalModels));
    more.addEventListener('click', () => {
      showAdditionalModels = !showAdditionalModels;
      renderLibrary();
      list.querySelector('.definition-matches-toggle').focus({preventScroll: true});
    });
    list.append(more);
  }
  const groups = new Map();
  models.forEach((model) => {
    const category = model.category || { id: 'uncategorized', name: 'Uncategorized models', order: Number.MAX_SAFE_INTEGER };
    if (!groups.has(category.id)) groups.set(category.id, { category, models: [] });
    groups.get(category.id).models.push(model);
  });
  Array.from(groups.values()).sort((a, b) => (a.category.order - b.category.order) || a.category.name.localeCompare(b.category.name)).forEach(({ category, models: categoryModels }, index) => {
    const section = element('section', 'model-category'); section.dataset.category = category.id;
    const header = element('div', 'model-category-header');
    const heading = element('h3', 'model-category-heading', category.name); heading.id = `model-category-heading-${index}`;
    section.setAttribute('aria-labelledby', heading.id);
    const count = element('span', 'model-category-count', categoryModels.length.toLocaleString()); count.append(element('span', 'sr-only', query ? ' matching models' : ' models'));
    header.append(heading, count); section.append(header);
    const buttons = element('div', 'model-category-models');
    categoryModels.sort((a, b) => a.name.localeCompare(b.name)).forEach((model) => {
      const button = element('button', `model-button${model.id === state.selected?.id ? ' active' : ''}`);
      button.type = 'button'; button.dataset.model = model.id; button.setAttribute('aria-pressed', String(model.id === state.selected?.id));
      const label = element('span', 'model-label', model.name);
      const match = inputMatches.get(model);
      if (match) {
        label.append(parameterExcerpt({...match.entry, label: match.parameter.name + ' · ' + match.entry.label}, search));
      }
      button.append(glyph(), label);
      if (!model.available) button.append(element('span', 'model-unavailable', 'Atlas only'));
      else if (model.duplicate_of) button.append(element('span', 'model-unavailable', 'Source copy'));
      button.append(element('span', 'model-chevron', '›'));
      button.addEventListener('click', () => {
        const closeBrowser = compactDisorderLibrary.matches;
        if (closeBrowser) setDisorderBrowse(false);
        if (match && state.activeTab === 'comparison') activateTab('simulation');
        selectModel(model);
        if (match) {
          $('input-search').value = $('model-search').value;
          renderParameters();
          activateTab('simulation');
          $('input-search').focus();
        } else if (closeBrowser) {
          $('model-title').focus();
        }
      });
      buttons.append(button);
    });
    section.append(buttons); list.append(section);
  });
  if (!models.length) list.append(element('p', 'no-models', 'No matching disorders or input definitions.'));
  setText('model-count', state.models.length.toLocaleString());
  list.scrollTop = previousScrollTop; list.scrollLeft = previousScrollLeft;
  if (focusedModel) Array.from(list.querySelectorAll('.model-button')).find((button) => button.dataset.model === focusedModel)?.focus({ preventScroll: true });
}

function scrollLibraryButtonIntoView(button) {
  const list = $('model-list'); const viewport = list.getBoundingClientRect(); const item = button.getBoundingClientRect();
  if (item.top < viewport.top) list.scrollTop -= viewport.top - item.top;
  else if (item.bottom > viewport.bottom) list.scrollTop += item.bottom - viewport.bottom;
}

function modelInputs(model) {
  if (!state.inputs.has(model.id)) state.inputs.set(model.id, Object.fromEntries(model.parameters.map((p) => [p.key, p.default])));
  return state.inputs.get(model.id);
}

function showHomeTime() {
  if (state.activeTab !== 'simulation') return;
  const opened = disorderHistory.opened.get(state.selected?.id);
  const model = opened ? opened.live : state.selected;
  homeTime.show({model:model?.available ? model : null, token:state.token,
    editorUnavailable:Boolean(opened && !opened.compatible),
    inputs() {
      if (!$('parameter-form').checkValidity()) throw new Error('Check the simulation editor values before running this target.');
      const values = modelInputs(model);
      const parameters = {};
      for (const p of model.parameters) {
        const value = values[p.key];
        if (!Number.isFinite(value) || value < (p.min ?? 0) || value > (p.max ?? 1)) throw new Error('Check the input for ' + p.name + '.');
        parameters[p.key] = value;
      }
      return parameters;
    }});
}

function selectModel(model, refresh = false) {
  if (!refresh && state.selected?.id === model.id) { modelComparison.reselect(); return; }
  disorderHistory.fileVersion++;
  const opened = disorderHistory.opened.get(model.id);
  if (opened) model = opened.model;
  hideTermHelp();
  state.selected = model;
  modelComparison.selectionChanged();
  $('input-search').value = '';
  showError('run-error', '');
  const referenceLink = $('compare-reference-model');
  referenceLink.hidden = !(opened ? opened.live?.available : model.available);
  referenceLink.href = '/reference-brain?' + new URLSearchParams({model: model.id});
  $('open-editor-time').hidden = !(opened ? opened.compatible && opened.live?.available : model.available);
  if (!opened) setText('disorder-import-status', '');
  setText('model-title', model.name);
  setText('model-subtitle', model.available ? 'Explore the model’s mathematical relationships, adjust its inputs, and connect the output with the companion chapter.' : 'Explore this disorder’s companion chapter and its atlas model source.');
  renderLibrary(); renderParameters(); renderResult(); resetSource(model);
  if (opened) {
    setText('model-subtitle', 'Viewing the original results and inputs from your saved JSON report.');
    state.chapterController?.abort();
    const chapter = opened.data.chapter;
    renderChapter({title: chapter?.title || model.name, content: chapter?.content || 'This file contains no saved companion chapter.',
      references: chapter?.references || [], matched: Boolean(chapter?.content)});
  } else fetchChapter(model);
  queueMicrotask(showHomeTime);
  if (state.activeTab === 'molecular') showMolecular();
  announce(model.name + (opened ? ' saved run opened.' : ' selected.'));
}

function rangeValue(range, value) {
  range.value = value;
  const fill = 100 * (Number(range.value) - Number(range.min)) / (Number(range.max) - Number(range.min));
  range.style.setProperty('--range-fill', `${Math.max(0, Math.min(100, fill))}%`);
}

function renderParameters() {
  hideTermHelp();
  const model = state.selected; const controls = $('parameter-controls'); controls.replaceChildren();
  const values = modelInputs(model);
  const search = parameterQuery($('input-search').value);
  $('input-search').disabled = !model.available || !model.parameters.length;
  let visible = 0;
  if (!model.available) {
    const box = element('div', 'unavailable-model');
    box.append(element('h3', '', 'Atlas source available'), element('p', '', model.error || 'This source does not expose a supported numerical simulate() method.'));
    controls.append(box);
  } else if (!model.parameters.length) {
    controls.append(element('p', 'panel-description', 'This model runs with fixed inputs. Run the simulation to view its output.'));
  }
  if (model.source_note) controls.append(element('p', 'source-execution-note', model.source_note));
  if (!model.metadata?.calibration_status && /\bheuristic (?:research )?extension\b/i.test(model.description || '')) {
    controls.append(element('p', 'source-execution-note', 'New illustrative numerical extension. Its equations are uncalibrated research assumptions; see the model interpretation in the results.'));
  }
  model.parameters.forEach((parameter, index) => {
    const match = search.query ? modelInputMatch(parameter, model, search) : null;
    if (search.query && !match) return;
    visible++;
    const key = `parameter-${index}`; const group = element('div', 'parameter-control'); const top = element('div', 'parameter-top');
    const labelGroup = element('span', 'parameter-label-group');
    const label = element('label', '', parameter.name); label.htmlFor = key;
    labelGroup.append(label);
    appendTermHelp(labelGroup, parameter.name, modelInputDefinition(parameter, model));
    const impact = parameterImpact(parameter, modelCountsByInput.get(parameter.key) || 0, false);
    impact.id = key + '-impact';
    const number = element('input', 'parameter-number'); number.id = key; number.type = 'number'; number.min = parameter.min ?? 0; number.max = parameter.max ?? 1; number.step = 'any'; number.required = true; number.value = values[parameter.key]; number.setAttribute('aria-describedby', `${key}-origin ${impact.id}`);
    const range = element('input', 'parameter-range'); range.type = 'range'; range.min = parameter.min ?? 0; range.max = parameter.max ?? 1; range.step = parameter.step ?? 'any'; range.setAttribute('aria-label', `${parameter.name} slider`); rangeValue(range, values[parameter.key]);
    range.setAttribute('aria-describedby', impact.id);
    range.addEventListener('input', () => { hideTermHelp(); number.value = range.value; values[parameter.key] = Number(range.value); renderResultStatus(); });
    number.addEventListener('input', () => { hideTermHelp(); if (number.validity.valid && number.value !== '') { values[parameter.key] = Number(number.value); rangeValue(range, number.value); } renderResultStatus(); });
    number.addEventListener('change', () => { if (number.validity.valid && number.value !== '') number.value = Number(number.value); });
    const scale = element('div', 'parameter-scale');
    const origin = element('span', '', `${parameter.origin || 'Model default'} · ${parameter.default}`); origin.id = `${key}-origin`;
    scale.append(element('span', '', range.min), origin, element('span', '', range.max));
    top.append(labelGroup, number);
    group.append(top, impact);
    if (match && match.label !== 'Parameter name') group.append(parameterExcerpt(match, search));
    group.append(range, scale);
    controls.append(group);
  });
  $('input-search-status').textContent = search.query ?
    (visible ? visible + ' of ' + model.parameters.length + ' inputs match' : 'No matching inputs in this model.') : '';
  $('reset-button').disabled = !model.available || !model.parameters.length;
  updateRunButton();
}

function updateRunButton() {
  const ownRun = state.running === state.selected?.id;
  const opened = disorderHistory.opened.get(state.selected?.id);
  $('run-button').disabled = !state.selected?.available || Boolean(state.running) || Boolean(opened && !opened.compatible);
  setText('run-button-label', ownRun ? 'Running simulation…' : state.running ? 'Another model is running…' : opened ? 'Run again with current code' : 'Run simulation');
  $('run-spinner').hidden = !ownRun; $('run-arrow').hidden = ownRun;
  setText('run-help', !state.selected?.available ? 'This atlas source has no runnable numerical model.' : ownRun ? 'Executing the source model. Your result will appear shortly.' : state.running ? 'You can browse chapters while the current simulation finishes.' : 'Executes the selected numerical model.');
  if (opened && !state.running) {
    setText('run-help', !opened.compatible ? 'The current library has no model with this input set. The original results are available below.' :
      opened.live.source_sha256 !== opened.data.source_sha256 ? 'The model source has changed since this file was saved. Run again to calculate a new result.' :
      'The saved results are displayed below. Run again to calculate a new result using the editor values.');
  }
}

function sameParameters(a, b) { return Object.keys(a).length === Object.keys(b).length && Object.keys(a).every((key) => a[key] === b[key]); }
function renderResultStatus() {
  homeTime.edited();
  if (!state.selected) return;
  const status = $('result-status'); status.className = 'result-status';
  const result = state.results.get(state.selected.id);
  if (state.running === state.selected.id) { status.textContent = 'Computing'; status.classList.add('running'); }
  else if (result && !sameParameters(result.parameters, modelInputs(state.selected))) { status.textContent = 'Inputs changed'; status.classList.add('stale'); }
  else if (result) { status.textContent = disorderHistory.opened.has(state.selected.id) ? 'Saved run' : 'Run complete'; status.classList.add('complete'); }
  else status.textContent = state.selected.available ? 'Ready to run' : 'Atlas only';
}

function exactNumber(value) { return typeof value === 'number' ? String(value) : String(value ?? ''); }

function renderResult() {
  hideTermHelp();
  const result = state.results.get(state.selected.id); renderResultStatus();
  const content = $('results-content'); content.replaceChildren();
  $('results-empty').hidden = Boolean(result); content.hidden = !result; $('result-downloads').hidden = !result;
  const empty = $('results-empty');
  empty.querySelector('h3').textContent = state.selected.available ? 'A model, ready to explore.' : 'Explore the companion chapter.';
  empty.querySelector('p').textContent = state.selected.available ? 'Set your inputs and run the simulation. The numerical output will appear here.' : 'This source has no numerical simulation method. Read its chapter and references in Chapter & sources.';
  empty.querySelector('.empty-steps').hidden = !state.selected.available;
  if (!result) return;
  const meta = element('div', 'result-meta');
  const stamp = element('span');
  if (result.generated) { const time = element('time'); time.dateTime = result.generated; const date = new Date(result.generated); time.textContent = Number.isNaN(date.getTime()) ? result.generated : date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }); stamp.append(time); }
  else stamp.textContent = 'Latest simulation';
  meta.append(stamp, element('span', '', `${result.sections.reduce((count, section) => count + (section.key === 'inputs' ? 0 : section.rows.length), 0)} numerical outputs`)); content.append(meta);
  content.append(element('p', 'mode-description', result.mode || 'Numerical model execution.'));
  const filter = disorderChangeFilter(result);
  if (filter) content.append(filter);
  const changedOnly = Boolean(filter && disorderHistory.changedOnly.has(state.selected.id));
  result.sections.forEach((section) => {
    const rows = changedOnly ? section.rows.filter(row => row.delta_from_default !== undefined && row.delta_from_default !== 0) : section.rows;
    if (changedOnly && !rows.length) return;
    const block = element('section', 'result-section'); const sectionHeading = element('h3', '', section.name); appendTermHelp(sectionHeading, section.name, section.definition); block.append(sectionHeading);
    const table = element('table', 'result-table'); const head = element('thead'); const headingRow = element('tr');
    const first = element('th', '', 'Model output'); first.scope = 'col'; appendTermHelp(first, 'Model output', 'A named quantity calculated by this model from the inputs used in this run. Its definition explains what that quantity represents in the model; it is not a clinical measurement or diagnosis.');
    const visual = element('th', 'result-bar-cell', 'Relative scale'); visual.scope = 'col'; appendTermHelp(visual, 'Relative scale', 'The bar length compares the absolute size of this output with the largest absolute output in the same section. A full bar marks that largest value. Bars do not show percentages, probabilities, or whether a value is clinically normal.');
    const last = element('th', '', 'Exact value'); last.scope = 'col'; appendTermHelp(last, 'Exact value', 'The numerical value returned by the model for this run, without rounding for display. Interpret its units and range using the term definition. An uncalibrated model score is not an established clinical risk or probability.'); headingRow.append(first, visual, last); head.append(headingRow); table.append(head);
    const body = element('tbody'); const max = Math.max(...section.rows.map((row) => Math.abs(Number(row.value))), 0);
    if (filter && section.key !== 'inputs') {
      const deltaHeader = element('th', 'delta-column', 'Change');
      deltaHeader.scope = 'col';
      appendTermHelp(deltaHeader, 'Change from source defaults', 'The saved output minus the output at this model’s original default input settings.');
      headingRow.append(deltaHeader);
    }
    rows.forEach((row) => {
      const tr = element('tr'); const label = element('td', '', row.name);
      appendTermHelp(label, row.name, row.definition);
      const barCell = element('td', 'result-bar-cell'); const track = element('div', 'result-bar-track'); track.setAttribute('aria-hidden', 'true');
      const bar = element('span', 'result-bar'); bar.style.width = `${max ? 100 * Math.abs(Number(row.value)) / max : 0}%`; track.append(bar); barCell.append(track);
      tr.append(label, barCell, element('td', 'value-cell', exactNumber(row.value)));
      if (filter && section.key !== 'inputs') {
        const delta = row.delta_from_default;
        const cell = element('td', 'delta-column', (delta > 0 ? '+' : '') + Number(delta.toPrecision(5)));
        cell.title = 'Default output ' + exactNumber(row.default_value) + ' · Exact change ' + exactNumber(delta);
        tr.append(cell);
      }
      body.append(tr);
    }); table.append(body); block.append(table);
    if (section.rows.length) block.append(element('p', 'chart-caption', 'Bars compare absolute values within this section. They do not indicate percentages or probabilities.'));
    content.append(block);
  });
  const interpretation = element('section', 'result-interpretation');
  interpretation.append(element('h3', '', 'Reading this output'), element('p', '', 'These values are the direct outputs of the source model’s mathematical rules for the inputs used in this run. Explore the companion chapter for the biological context.'));
  if (result.description) interpretation.append(element('p', 'model-description', result.description));
  content.append(interpretation);
  const provenance = element('details', 'provenance'); const summary = element('summary', '', 'Run inputs & source provenance'); const details = element('dl');
  details.append(element('dt', '', 'Source'), element('dd', '', result.source), element('dt', '', 'SHA-256'), element('dd', '', result.source_sha256 || 'Not supplied'), element('dt', '', 'Run ID'), element('dd', '', result.id));
  if (result.source_note) details.append(element('dt', '', 'Execution note'), element('dd', '', result.source_note));
  if (result.metadata) {
    [['version', 'Version'], ['calibration_status', 'Tuning'], ['coefficient_basis', 'Coefficients'], ['evidence_scope', 'Evidence']].forEach(([key, name]) => { if (result.metadata[key]) details.append(element('dt', '', name), element('dd', '', String(result.metadata[key]))); });
  }
  Object.entries(result.parameters).forEach(([key, value]) => { const parameter = state.selected.parameters.find((p) => p.key === key); const term = parameter?.name || key; const label = element('dt', '', term); appendTermHelp(label, term, parameter?.definition); details.append(label, element('dd', '', exactNumber(value))); });
  provenance.append(summary, details); content.append(provenance);
  renderDisorderDownloads(result);
}

async function runSimulation(event) {
  event.preventDefault();
  hideTermHelp();
  if (!state.selected?.available || state.running || !$('parameter-form').reportValidity()) return;
  const model = state.selected; const parameters = { ...modelInputs(model) };
  const opened = disorderHistory.opened.get(model.id);
  if (opened && !opened.compatible) return;
  const version = ++disorderHistory.runVersion;
  disorderHistory.fileVersion++;
  state.running = model.id; showError('run-error', ''); updateRunButton(); renderResultStatus(); announce(`Running the ${model.name} model.`);
  try {
    const result = await request('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Run-Token': state.token }, body: JSON.stringify({ model: model.id, parameters }) });
    if (version !== disorderHistory.runVersion) return;
    state.results.set(model.id, result);
    disorderHistory.changedOnly.delete(model.id);
    if (opened) {
      URL.revokeObjectURL(opened.url);
      disorderHistory.opened.delete(model.id);
    }
    if (state.selected.id === model.id) {
      if (opened) selectModel(opened.live, true);
      else renderResult();
    }
    announce(`${model.name} simulation complete. Results and downloads are available.`);
  } catch (error) {
    if (version !== disorderHistory.runVersion) return;
    if (state.selected.id === model.id) showError('run-error', error.message);
    announce(`${model.name} simulation failed. ${error.message}`);
  } finally {
    if (version === disorderHistory.runVersion) { state.running = null; updateRunButton(); renderResultStatus(); }
  }
}

$('library-jumps').addEventListener('click', event => {
  const link = event.target.closest('a[data-tab]');
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  activateTab(link.dataset.tab);
});

const disorderTabs = ['simulation', 'comparison', 'molecular', 'chapter', 'source'];

function showMolecular() {
  if (!state.selected) return;
  const live = state.models.find(model => model.id === state.selected.id);
  const url = new URL(location.href);
  url.searchParams.set('model', state.selected.id);
  url.searchParams.set('tab', 'molecular');
  history.replaceState(history.state, '', url);
  molecularTargets.show({model: live || state.selected, token: state.token,
    onModel(id) {
      const next = state.models.find(m => m.id === id);
      if (next) selectModel(next);
    }
  });
}

function activateTab(name, focus = false) {
  hideTermHelp();
  const previous = state.activeTab;
  state.activeTab = name;
  if (previous === 'molecular' && name !== 'molecular') {
    const url = new URL(location.href);
    url.searchParams.set('tab', name);
    for (const key of ['pair','compound','target','study','coupling','input_key','input_value','mview']) url.searchParams.delete(key);
    history.replaceState(history.state, '', url);
  }
  disorderTabs.forEach((tabName) => {
    const selected = name === tabName; const button = $(`${tabName}-tab`);
    button.classList.toggle('active', selected); button.setAttribute('aria-selected', String(selected)); button.tabIndex = selected ? 0 : -1; $(`${tabName}-panel`).hidden = !selected;
  });
  if (focus) $(`${name}-tab`).focus();
  if (name === 'source' && state.selected) fetchSource(state.selected);
  modelComparison.tabChanged();
  if (name === 'molecular') $('library-jumps').hidden = true;
  if (name === 'simulation') showHomeTime();
  if (name === 'molecular') showMolecular();
}

function resetSource(model) {
  state.sourceController?.abort(); state.sourceController = null;
  $('source-code').textContent = ''; $('source-code-scroll').hidden = true;
  $('source-loading').hidden = true; showError('source-error', '');
  setText('source-title', `${model.name} · Source Code`);
  setText('source-status', 'Read the complete Python model source.');
  if (state.activeTab === 'source') fetchSource(model);
}

function renderSource(source) {
  $('source-loading').hidden = true; showError('source-error', '');
  setText('source-title', `${source.title || state.selected.name} · Source Code`);
  // Source is displayed literally. It is never interpreted as HTML or run.
  $('source-code').textContent = source.content; $('source-code-scroll').hidden = false;
  setText('source-status', `Complete Python source · ${source.content.split('\n').length.toLocaleString()} lines`);
}

async function fetchSource(model) {
  const opened = disorderHistory.opened.get(model.id);
  if (opened) {
    const source = opened.data.source_code;
    if (typeof source?.content === 'string') {
      renderSource(source); setText('source-status', 'Python source from the saved report.');
    } else setText('source-status', 'This file contains no saved source code.');
    return;
  }
  const saved = state.sources.get(model.id);
  if (saved && (!model.source_sha256 || saved.source_sha256 === model.source_sha256)) { renderSource(saved); return; }
  state.sourceController?.abort(); const controller = new AbortController(); state.sourceController = controller;
  $('source-loading').hidden = false; showError('source-error', ''); setText('source-status', '');
  try {
    const source = await request(`/api/source?model=${encodeURIComponent(model.id)}`, { signal: controller.signal });
    if (source.model_id !== model.id || typeof source.content !== 'string') throw new Error('The source response does not match the selected model.');
    state.sources.set(model.id, source); if (state.selected.id === model.id) renderSource(source);
  } catch (error) {
    if (error.name === 'AbortError' || state.selected.id !== model.id) return;
    $('source-loading').hidden = true; setText('source-status', ''); showError('source-error', error.message);
  }
}

function safeHref(href) {
  if (/^#[\w.-]+$/.test(href)) return href;
  try { const url = new URL(href); return ['http:', 'https:'].includes(url.protocol) ? url.href : null; } catch (_) { return null; }
}

function appendLink(parent, label, url) {
  const href = safeHref(url);
  if (!href) { parent.append(document.createTextNode(label)); return; }
  const link = element('a'); link.href = href;
  if (!href.startsWith('#')) { link.target = '_blank'; link.rel = 'noopener noreferrer'; }
  inline(link, label, 1); parent.append(link);
}

// Build semantic Markdown with DOM nodes; chapter text never becomes raw HTML.
function inline(parent, text, depth = 0) {
  if (depth > 6) { parent.append(document.createTextNode(text)); return; }
  const pattern = /(`+)([\s\S]*?)\1|!?\[([^\]\n]+)\]\(([^\s]+?)(?:\s+["'][^"']*["'])?\)|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*\n]+)\*|_([^_\n]+)_|<((?:https?:\/\/)[^>]+)>|(https?:\/\/[^\s<>]+)/g;
  let match; let previous = 0;
  while ((match = pattern.exec(text))) {
    if (match.index > previous) parent.append(document.createTextNode(text.slice(previous, match.index)));
    if (match[1]) parent.append(element('code', '', match[2]));
    else if (match[3]) { if (match[0].startsWith('!')) parent.append(document.createTextNode(match[3])); else appendLink(parent, match[3], match[4]); }
    else if (match[5] || match[6]) { const node = element('strong'); inline(node, match[5] || match[6], depth + 1); parent.append(node); }
    else if (match[7] || match[8]) { const node = element('em'); inline(node, match[7] || match[8], depth + 1); parent.append(node); }
    else { const original = match[9] || match[10]; const url = original.replace(/[.,;:!?]+$/, ''); const link = element('a', '', url); link.href = safeHref(url) || '#'; link.target = '_blank'; link.rel = 'noopener noreferrer'; parent.append(link); if (url.length < original.length) parent.append(document.createTextNode(original.slice(url.length))); }
    previous = pattern.lastIndex;
  }
  if (previous < text.length) parent.append(document.createTextNode(text.slice(previous)));
}

function tableCells(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, '|'));
}
function tableSeparator(line) { return /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line || ''); }
function listMatch(line) { return /^(\s*)([-+*]|\d+[.)])\s+(.+)$/.exec(line); }

function renderList(lines, start, baseIndent) {
  const first = listMatch(lines[start]); const ordered = /^\d/.test(first[2]); const node = element(ordered ? 'ol' : 'ul');
  if (ordered && parseInt(first[2], 10) !== 1) node.start = parseInt(first[2], 10);
  let index = start;
  while (index < lines.length) {
    const match = listMatch(lines[index]);
    if (!match || match[1].length !== baseIndent || /^\d/.test(match[2]) !== ordered) break;
    const li = element('li'); inline(li, match[3]); node.append(li); index++;
    while (index < lines.length) {
      if (!lines[index].trim()) { const next = listMatch(lines[index + 1] || ''); if (next && next[1].length >= baseIndent) { index++; continue; } break; }
      const child = listMatch(lines[index]);
      if (child && child[1].length > baseIndent) { const nested = renderList(lines, index, child[1].length); li.append(nested.node); index = nested.index; }
      else if (child) break;
      else if (/^\s+\S/.test(lines[index]) && (lines[index].match(/^\s*/)[0].length > baseIndent)) { li.append(document.createTextNode(' ')); inline(li, lines[index].trim()); index++; }
      else break;
    }
    if (!lines[index]?.trim()) break;
  }
  return { node, index };
}

function markdown(text, collectHeadings = true) {
  const fragment = document.createDocumentFragment(); const headings = []; const used = new Map(); const lines = String(text || '').replace(/\r\n?/g, '\n').replace(/^\uFEFF/, '').split('\n'); let i = 0;
  const special = (index) => !lines[index]?.trim() || /^(?:#{1,6}\s|\s*```|\s*~~~|\s*>|\s*(?:[-*_]\s*){3,}$)/.test(lines[index]) || Boolean(listMatch(lines[index])) || (lines[index].includes('|') && tableSeparator(lines[index + 1]));
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const fence = /^\s*(`{3,}|~{3,})(.*)$/.exec(line);
    if (fence) { const code = []; i++; while (i < lines.length && !new RegExp(`^\\s*${fence[1][0]}{${fence[1].length},}\\s*$`).test(lines[i])) code.push(lines[i++]); if (i < lines.length) i++; const pre = element('pre'); pre.append(element('code', '', code.join('\n'))); fragment.append(pre); continue; }
    const heading = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
    if (heading) { const level = heading[1].length; const title = heading[2]; const node = element(`h${level}`); inline(node, title); const base = `chapter-${node.textContent.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'section'}`; const suffix = used.get(base) || 0; used.set(base, suffix + 1); node.id = suffix ? `${base}-${suffix + 1}` : base; if (collectHeadings && level <= 3) headings.push({ level, title: node.textContent, id: node.id }); fragment.append(node); i++; continue; }
    if (/^\s*(?:[-*_]\s*){3,}$/.test(line)) { fragment.append(element('hr')); i++; continue; }
    if (/^\s*>/.test(line)) { const quoted = []; while (i < lines.length && /^\s*>/.test(lines[i])) quoted.push(lines[i++].replace(/^\s*>\s?/, '')); const quote = element('blockquote'); quote.append(markdown(quoted.join('\n'), false).fragment); fragment.append(quote); continue; }
    if (line.includes('|') && tableSeparator(lines[i + 1])) {
      const wrapper = element('div', 'markdown-table-wrapper'); const table = element('table'); const head = element('thead'); const header = element('tr'); const cells = tableCells(line); const alignment = tableCells(lines[i + 1]);
      cells.forEach((cell, n) => { const th = element('th'); th.scope = 'col'; inline(th, cell); if (/^:.*:$/.test(alignment[n])) th.style.textAlign = 'center'; else if (/:$/.test(alignment[n])) th.style.textAlign = 'right'; header.append(th); }); head.append(header); table.append(head); i += 2; const body = element('tbody');
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) { const row = element('tr'); tableCells(lines[i++]).forEach((cell, n) => { const td = element('td'); inline(td, cell); if (/^:.*:$/.test(alignment[n])) td.style.textAlign = 'center'; else if (/:$/.test(alignment[n])) td.style.textAlign = 'right'; row.append(td); }); body.append(row); }
      table.append(body); wrapper.append(table); fragment.append(wrapper); continue;
    }
    const list = listMatch(line);
    if (list) { const rendered = renderList(lines, i, list[1].length); fragment.append(rendered.node); i = rendered.index; continue; }
    if (i + 1 < lines.length && /^\s*(?:={3,}|-{3,})\s*$/.test(lines[i + 1])) { const level = lines[i + 1].trim().startsWith('=') ? 1 : 2; const node = element(`h${level}`); inline(node, line); node.id = `chapter-section-${i}`; headings.push({ level, title: node.textContent, id: node.id }); fragment.append(node); i += 2; continue; }
    const paragraph = [line]; i++; while (i < lines.length && !special(i)) paragraph.push(lines[i++]); const p = element('p'); inline(p, paragraph.join('\n')); fragment.append(p);
  }
  return { fragment, headings };
}

function chapterPreview(chapter, body) {
  setText('chapter-preview-title', chapter.title || 'Companion chapter & source references');
  const paragraphs = Array.from(body.querySelectorAll('p')).map((node) => node.textContent.trim()).filter((text) => text.length > 50 && !/^(?:chapter\s+\d|sources?:|references?:)/i.test(text));
  const excerpt = paragraphs[0] || 'Read the companion chapter and its original source references.';
  const shortened = excerpt.length > 235 ? `${excerpt.slice(0, 235).replace(/\s+\S*$/, '')}…` : excerpt;
  setText('chapter-preview-description', shortened);
}

// Retrieved search results have their own browser; chapter citations retain
// their original numbering and are the references included in report exports.
function createLiteraturePanel() {
  const panel = element('section', 'panel literature-panel'); panel.id = 'retrieved-literature'; panel.hidden = true;
  panel.setAttribute('aria-labelledby', 'literature-heading');
  const header = element('div', 'literature-header'); const titles = element('div');
  titles.append(element('span', 'section-index', 'EXPLORE THE LITERATURE'));
  const heading = element('h2', '', 'Retrieved sources'); heading.id = 'literature-heading'; titles.append(heading);
  const download = element('a', 'secondary-button', 'Download source list (JSON)'); download.id = 'literature-download'; download.setAttribute('download', '');
  header.append(titles, download);
  const summary = element('p', 'literature-summary'); summary.id = 'literature-summary';
  const method = element('p', 'source-note'); method.id = 'literature-method';
  const limits = element('p', 'source-note'); limits.id = 'literature-limits';
  const provenance = element('details', 'literature-provenance'); provenance.append(element('summary', '', 'Retrieval provenance'));
  const hash = element('p'); hash.id = 'literature-hash'; provenance.append(hash);
  const form = element('form', 'literature-search'); const labelNode = element('label', '', 'Search the retrieved sources'); labelNode.htmlFor = 'literature-query';
  const controls = element('div', 'literature-search-controls'); const input = element('input'); input.id = 'literature-query'; input.type = 'search'; input.maxLength = 200; input.placeholder = 'Title, author, year, journal or DOI';
  const submit = element('button', 'secondary-button', 'Search'); submit.type = 'submit'; controls.append(input, submit); form.append(labelNode, controls);
  form.addEventListener('submit', (event) => { event.preventDefault(); loadLiterature(input.value.trim(), 1); });
  const status = element('p', 'source-note'); status.id = 'literature-status'; status.setAttribute('role', 'status');
  const error = element('p', 'error-message'); error.id = 'literature-error'; error.hidden = true; error.setAttribute('role', 'alert');
  const list = element('ol', 'literature-results'); list.id = 'literature-results';
  const paging = element('div', 'literature-pagination'); const previous = element('button', 'secondary-button', 'Previous'); previous.id = 'literature-previous'; previous.type = 'button';
  const page = element('span', 'source-note'); page.id = 'literature-page';
  const next = element('button', 'secondary-button', 'Next'); next.id = 'literature-next'; next.type = 'button';
  previous.addEventListener('click', () => loadLiterature(literatureState.query, literatureState.page - 1)); next.addEventListener('click', () => loadLiterature(literatureState.query, literatureState.page + 1));
  paging.append(previous, page, next); panel.append(header, summary, method, limits, provenance, form, error, status, list, paging); $('chapter-panel').append(panel);
}

createLiteraturePanel();
document.querySelector('.sources-panel h2').textContent = 'Chapter references';
document.querySelector('.sources-panel .source-note').textContent = 'References cited in the companion chapter.';

function configureLiterature(summary, model) {
  literatureState.controller?.abort(); literatureState.model = summary ? model : null;
  $('retrieved-literature').hidden = !summary; $('literature-results').replaceChildren(); $('literature-query').value = ''; showError('literature-error', '');
  if (!summary) return;
  const counts = summary.tier_counts || {}; const date = new Date(summary.generated_at);
  const retrieved = Number.isNaN(date.getTime()) ? summary.generated_at : date.toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' });
  setText('literature-summary', `${Number(summary.paper_count).toLocaleString()} ranked source records · Retrieved ${retrieved}. ${Number(counts.condition_specific || 0).toLocaleString()} condition-specific; ${Number(counts.mechanistic_context || 0).toLocaleString()} mechanistic context. ${Number(summary.abstract_available_count || 0).toLocaleString()} have usable local abstracts; ${Number(summary.missing_abstract_count || 0).toLocaleString()} have bibliographic metadata only.`);
  setText('literature-method', summary.method);
  setText('literature-limits', `These retrieved results are separate from the chapter's cited references. ${summary.limitations}`);
  setText('literature-hash', `Original source JSON SHA256: ${summary.source_file_sha256}`);
  $('literature-download').href = summary.download_url;
  loadLiterature('', 1);
}

async function loadLiterature(query, page) {
  if (!literatureState.model) return;
  literatureState.controller?.abort(); const controller = new AbortController(); literatureState.controller = controller;
  const model = literatureState.model; literatureState.query = query;
  setText('literature-status', 'Loading retrieved sources…'); showError('literature-error', '');
  $('literature-previous').disabled = true; $('literature-next').disabled = true;
  try {
    const result = await request(`/api/literature?${new URLSearchParams({ model, q: query, page, page_size: 25 })}`, { signal: controller.signal });
    if (literatureState.model !== model) return;
    literatureState.page = result.page; literatureState.totalPages = result.total_pages;
    const list = $('literature-results'); list.replaceChildren();
    result.papers.forEach((paper) => {
      const item = element('li', 'literature-paper'); item.value = paper.rank;
      const heading = element('h3'); const url = paper.doi || paper.source_url || paper.openalex_id;
      if (url && safeHref(url)) appendLink(heading, paper.title, url); else heading.textContent = paper.title;
      const citation = [paper.authors.slice(0, 5).join(', ') + (paper.authors.length > 5 ? ', et al.' : ''), paper.year, paper.venue].filter(Boolean).join(' · ');
      const details = element('p', 'literature-citation', citation || 'Bibliographic details unavailable.');
      const relevance = element('span', 'literature-tier', paper.evidence_tier === 'condition_specific' ? 'Condition-specific' : 'Mechanistic context');
      appendTermHelp(relevance, 'Relevance group', paper.evidence_tier === 'condition_specific' ? 'This record focuses on the named condition under the retrieval screen. The collection includes articles, reviews, books and chapters. Inclusion does not establish study quality, full-text review, or verification of a chapter claim.' : 'This record was selected as broader background on related mechanisms, exposures, conditions, or a related scientific subfield. It may not directly study this disorder. Semantic similarity needs individual review and does not establish that its findings apply to this model.');
      const availability = element('span', 'literature-availability', paper.abstract_available ? 'Usable local abstract' : 'Metadata only');
      item.append(heading, details, relevance, availability); list.append(item);
    });
    const first = (result.page - 1) * result.page_size + 1; const last = first + result.papers.length - 1;
    setText('literature-status', result.total_matches ? `Showing ${first.toLocaleString()}–${last.toLocaleString()} of ${result.total_matches.toLocaleString()} matching sources. Original relevance ranks are retained.` : 'No sources match this search. Try another title, author or year.');
    setText('literature-page', `Page ${result.page} of ${result.total_pages}`);
    $('literature-previous').disabled = result.page <= 1; $('literature-next').disabled = result.page >= result.total_pages;
    announce(`${result.total_matches.toLocaleString()} retrieved sources match the search.`);
  } catch (error) {
    if (error.name === 'AbortError' || literatureState.model !== model) return;
    setText('literature-status', ''); showError('literature-error', error.message);
  }
}

function renderChapter(chapter) {
  $('chapter-loading').hidden = true; showError('chapter-error', '');
  const references = Array.isArray(chapter.references) ? chapter.references : [];
  setText('chapter-title', chapter.title || state.selected.name);
  const jump = document.querySelector('.chapter-sources-jump');
  if (jump) { jump.textContent = `View ${references.length} chapter sources ↓`; jump.hidden = !references.length; }
  setText('chapter-count', references.length ? references.length.toLocaleString() : chapter.matched ? 'Linked' : '—');
  const rendered = markdown(chapter.body_content || chapter.content || 'No companion chapter is available for this disorder.');
  const body = $('chapter-body'); body.replaceChildren(rendered.fragment);
  const outline = $('chapter-outline'); outline.replaceChildren();
  rendered.headings.slice(0, 28).forEach((heading) => { const link = element('a', heading.level > 2 ? 'subheading' : '', heading.title); link.href = `#${heading.id}`; outline.append(link); });
  if (!rendered.headings.length) outline.append(element('span', 'source-note', 'This chapter has no section headings.'));
  const list = $('chapter-references'); list.replaceChildren();
  references.forEach((reference, index) => {
    const item = element('li'); item.id = `chapter-reference-${index + 1}`; inline(item, String(reference).replace(/^\s*(?:\[\d+\]|\d+[.)])\s*/, ''));
    const links = (chapter.source_links || []).filter((link) => Number(link.reference_index) === index);
    links.forEach((link) => { if (!String(reference).includes(link.url) && safeHref(link.url)) { const extra = element('span', 'reference-source-link'); extra.append(document.createTextNode(' ')); appendLink(extra, link.title || 'View source ↗', link.url); item.append(extra); } });
    list.append(item);
  });
  setText('sources-count', references.length.toLocaleString()); $('no-references').hidden = Boolean(references.length);
  chapterPreview(chapter, body);
  configureLiterature(chapter.literature, chapter.model_id || state.selected.id);
  announce(`${state.selected.name} companion chapter loaded with ${references.length} source references.`);
}

async function fetchChapter(model) {
  state.chapterController?.abort();
  configureLiterature(null, null);
  $('chapter-body').replaceChildren(); $('chapter-outline').replaceChildren(); $('chapter-references').replaceChildren(); showError('chapter-error', '');
  setText('chapter-title', `${model.name} · companion chapter`); setText('chapter-count', '…'); setText('sources-count', '—'); setText('chapter-preview-title', 'Loading companion chapter…'); setText('chapter-preview-description', 'Connecting this disorder with its chapter and original references.'); $('no-references').hidden = true;
  if (state.chapters.has(model.id)) { renderChapter(state.chapters.get(model.id)); return; }
  $('chapter-loading').hidden = false;
  const controller = new AbortController(); state.chapterController = controller;
  try {
    const chapter = await request(`/api/chapter?model=${encodeURIComponent(model.id)}`, { signal: controller.signal });
    state.chapters.set(model.id, chapter); if (state.selected.id === model.id) renderChapter(chapter);
  } catch (error) {
    if (error.name === 'AbortError' || state.selected.id !== model.id) return;
    $('chapter-loading').hidden = true; showError('chapter-error', error.message); setText('chapter-count', '!'); setText('chapter-preview-title', 'Companion chapter unavailable'); setText('chapter-preview-description', error.message);
  }
}

$('model-search').addEventListener('input', renderLibrary);
$('input-search').addEventListener('input', renderParameters);
$('model-list').addEventListener('keydown', (event) => {
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey) return;
  const button = event.target.closest('.model-button'); if (!button) return;
  const buttons = Array.from($('model-list').querySelectorAll('.model-button')); const index = buttons.indexOf(button);
  const nextIndex = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : Math.max(0, Math.min(buttons.length - 1, index + (event.key === 'ArrowDown' ? 1 : -1)));
  event.preventDefault(); buttons[nextIndex]?.focus({ preventScroll: true }); if (buttons[nextIndex]) scrollLibraryButtonIntoView(buttons[nextIndex]);
});
$('parameter-form').addEventListener('submit', runSimulation);
$('reset-button').addEventListener('click', () => { if (!state.selected) return; state.inputs.delete(state.selected.id); renderParameters(); renderResultStatus(); showError('run-error', ''); announce('Parameters reset to their source starting values.'); });
$('simulation-tab').addEventListener('click', () => activateTab('simulation'));
$('comparison-tab').addEventListener('click', () => activateTab('comparison'));
$('molecular-tab').addEventListener('click', () => activateTab('molecular'));
$('chapter-tab').addEventListener('click', () => activateTab('chapter'));
$('source-tab').addEventListener('click', () => activateTab('source'));
$('open-chapter').addEventListener('click', () => { activateTab('chapter', true); $('chapter-panel').scrollIntoView({ block: 'start', behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); });
document.querySelector('.tabs').addEventListener('keydown', (event) => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key) || !event.target.closest('[role="tab"]')) return;
  event.preventDefault(); const tabs = disorderTabs; const index = tabs.indexOf(state.activeTab);
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
  activateTab(tabs[next], true);
});
const compactDisorderLibrary = window.matchMedia('(max-width: 720px)');
const browseDisorders = $('browse-disorders');
function setDisorderBrowse(open) {
  browseDisorders.setAttribute('aria-expanded', String(open));
}

browseDisorders.addEventListener('click', event => {
  const opening = browseDisorders.getAttribute('aria-expanded') === 'false';
  setDisorderBrowse(opening);
  if (opening && event.detail === 0) $('model-search').focus();
});
compactDisorderLibrary.addEventListener('change', () => setDisorderBrowse(false));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && compactDisorderLibrary.matches && browseDisorders.getAttribute('aria-expanded') === 'true') {
    setDisorderBrowse(false);
    browseDisorders.focus();
  }
  if (event.key === '/' && !event.ctrlKey && !event.metaKey && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) {
    event.preventDefault();
    if (compactDisorderLibrary.matches) setDisorderBrowse(true);
    $('model-search').focus();
  }
});

async function initialize() {
  try {
    const catalog = await request('/api/models'); state.models = (catalog.models || []).filter((model) => !model.duplicate_of).sort((a, b) => a.name.localeCompare(b.name)); state.token = catalog.token;
    indexModelInputs(state.models);
    $('open-disorder-report').disabled = false;
    if (!state.models.length) throw new Error('No model files were found in Comp-Neuro-code.');
    const first = state.models.find((model) => /^bipolar\s+i(?:\s+disorder)?$/i.test(model.name)) || state.models.find((model) => /bipolar.?i(?:_|\b)/i.test(model.id) && !/bipolar.?ii/i.test(model.id)) || state.models.find((model) => model.available) || state.models[0];
    const query = new URLSearchParams(window.location.search);
    const linkedModel = state.models.find((model) => model.id === query.get('model'));
    const molecularDefault = query.get('tab') === 'molecular' && !query.has('model') &&
      state.models.find(model => model.id === 'major_depressive_disorder_model.py');
    selectModel(linkedModel || molecularDefault || first);
    if (linkedModel) {
      const selectedButton = $('model-list').querySelector('.model-button.active');
      if (selectedButton) scrollLibraryButtonIntoView(selectedButton);
      const tab = query.get('tab');
      if (disorderTabs.includes(tab)) activateTab(tab);
    } else if (molecularDefault) {
      activateTab('molecular');
    } else if (query.get('tab') === 'comparison') {
      if (query.has('model')) modelComparison.unknownLink();
      activateTab('comparison');
    }
  } catch (error) { showError('load-error', error.message); $('model-list').replaceChildren(element('p', 'no-models', 'Model library unavailable. Refresh to try again.')); setText('model-count', '—'); $('parameter-controls').replaceChildren(element('p', 'panel-description', 'The model library must load before a simulation can run.')); $('chapter-loading').hidden = true; }
}
initialize();
