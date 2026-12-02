// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

// Keep an opened file local. A report's ID and links belong to its original server.
const disorderHistory = {opened: new Map(), changedOnly: new Set(), fileVersion: 0, runVersion: 0};

function readDisorderSnapshot(data) {
  const isRecord = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  if (data?.report_type === 'reference-brain-v1' || Array.isArray(data?.models)) {
    throw new Error('This file belongs to the neurotypical reference simulator.');
  }
  if (!isRecord(data) || typeof data.model_id !== 'string' || !data.model_id ||
      typeof data.model !== 'string' || !data.model || !isRecord(data.parameters) ||
      !Array.isArray(data.sections) || !data.sections.length) {
    throw new Error('Choose a disorder simulation report downloaded as JSON.');
  }
  const validValue = n => Number.isFinite(n) && n >= 0 && n <= 1;
  const optionalText = value => value == null || typeof value === 'string';
  if (![data.generated, data.description, data.mode, data.source, data.source_sha256, data.id, data.source_note].every(optionalText) ||
      (data.chapter != null && (!isRecord(data.chapter) || !optionalText(data.chapter.content) ||
        !optionalText(data.chapter.title) || (data.chapter.references != null &&
          (!Array.isArray(data.chapter.references) || !data.chapter.references.every(r => typeof r === 'string'))))) ||
      (data.source_code != null && (!isRecord(data.source_code) || typeof data.source_code.content !== 'string' ||
        !optionalText(data.source_code.title)))) {
    throw new Error('The saved report contains unreadable provenance or chapter data.');
  }
  const reserved = new Set(['__proto__', 'prototype', 'constructor']);
  const keys = Object.keys(data.parameters);
  if (keys.some(key => !key || reserved.has(key) || !validValue(data.parameters[key]))) {
    throw new Error('The saved report contains an invalid input.');
  }
  for (const section of data.sections) {
    if (!isRecord(section) || typeof section.key !== 'string' || typeof section.name !== 'string' || !optionalText(section.definition) ||
        !Array.isArray(section.rows) || section.rows.some(row => !isRecord(row) ||
          typeof row.key !== 'string' || typeof row.name !== 'string' || !optionalText(row.definition) || !Number.isFinite(row.value))) {
      throw new Error('The saved report contains unreadable model outputs.');
    }
  }
  if (data.comparison) {
    const rows = data.sections.filter(s => s.key !== 'inputs').flatMap(s => s.rows);
    if (data.comparison.basis !== 'source_defaults' || rows.some(row =>
      !Number.isFinite(row.default_value) || row.delta_from_default !== row.value - row.default_value) ||
      data.comparison.total_outputs !== rows.length ||
      data.comparison.changed_outputs !== rows.filter(row => row.delta_from_default !== 0).length) {
      throw new Error('The stored comparison is inconsistent with its output values.');
    }
  }
  const live = state.models.find(model => model.id === data.model_id ||
    (model.source_sha256 && model.source_sha256 === data.source_sha256));
  const metadata = Array.isArray(data.input_metadata) ? data.input_metadata : [];
  const parameters = keys.map(key => {
    const saved = metadata.find(p => p?.key === key);
    const fallback = live?.parameters.find(p => p.key === key);
    return {key, name: typeof saved?.name === 'string' ? saved.name : fallback?.name || key,
      definition: typeof saved?.definition === 'string' ? saved.definition : fallback?.definition || '',
      source_definition: typeof saved?.source_definition === 'string' ? saved.source_definition : '',
      default: validValue(saved?.default) ? saved.default : data.parameters[key],
      origin: typeof saved?.origin === 'string' ? saved.origin : 'Saved input',
      min: 0, max: 1, step: 0.01};
  });
  const model = {id: live?.id ?? data.model_id, name: data.model, available: true, parameters,
    category: live?.category, description: typeof data.description === 'string' ? data.description : '',
    source_sha256: data.source_sha256};
  const compatible = Boolean(live?.available && keys.length === live.parameters.length &&
    live.parameters.every(p => Object.hasOwn(data.parameters, p.key)));
  return {model, compatible, live, data};
}

async function openDisorderSnapshot(file) {
  if (!file) return;
  const version = ++disorderHistory.fileVersion;
  try {
    const contents = JSON.parse(await file.text());
    if (version !== disorderHistory.fileVersion) return;
    if (contents?.report_type === 'model-default-reference-v1') {
      modelComparison.openSaved(contents, file);
      showError('disorder-import-error', '');
      setText('disorder-import-status', 'Opened ' + file.name);
      return;
    }
    const snapshot = readDisorderSnapshot(contents);
    const {model, data} = snapshot;
    const previous = disorderHistory.opened.get(model.id);
    if (previous) URL.revokeObjectURL(previous.url);
    snapshot.url = URL.createObjectURL(file);
    disorderHistory.runVersion++;
    state.running = null;
    state.inputs.set(model.id, {...data.parameters});
    state.results.set(model.id, data);
    disorderHistory.changedOnly.delete(model.id);
    disorderHistory.opened.set(model.id, snapshot);
    selectModel(model, true);
    activateTab('simulation');
    showError('disorder-import-error', '');
    setText('disorder-import-status', 'Opened ' + file.name);
    $('results-heading').focus({preventScroll: true});
    $('results-heading').scrollIntoView({block:'start'});
    announce('Opened saved results for ' + model.name + '.');
  } catch (error) {
    if (version !== disorderHistory.fileVersion) return;
    showError('disorder-import-error', error instanceof SyntaxError ? 'The file could not be read as JSON.' : error.message);
    if (error.message.includes('reference simulator')) {
      const link = element('a', '', 'Open the reference simulator');
      link.href = '/reference-brain';
      $('disorder-import-error').append(' ', link);
    }
  }
}

function renderDisorderDownloads(result) {
  const opened = disorderHistory.opened.get(state.selected.id);
  for (const format of ['txt', 'md', 'pdf', 'json']) {
    const link = $('download-' + format);
    link.hidden = Boolean(opened) && format !== 'json';
    link.removeAttribute('href');
    if (link.hidden) continue;
    link.href = opened ? opened.url : '/api/download/' + encodeURIComponent(result.id) + '?format=' + format;
    link.download = opened ? 'disorder-simulation.json' : '';
    link.setAttribute('aria-label', 'Download ' + result.model + ' results as ' + format.toUpperCase());
  }
  $('result-downloads').querySelector('.download-description').textContent = opened ?
    'Original saved JSON · run again for new report formats' : 'Results, full chapter, and Python source';
}

function disorderChangeFilter(result) {
  const summary = result.comparison;
  if (summary?.basis !== 'source_defaults') return null;
  const onlyChanged = disorderHistory.changedOnly.has(state.selected.id);
  const group = element('div', 'disorder-change-filter');
  const button = element('button', 'secondary-button', onlyChanged ? 'Show all outputs' :
    'Show ' + summary.changed_outputs + ' changed ' + (summary.changed_outputs === 1 ? 'output' : 'outputs'));
  button.type = 'button';
  button.id = 'disorder-changed-filter';
  button.disabled = summary.changed_outputs === 0;
  button.setAttribute('aria-pressed', String(onlyChanged));
  button.addEventListener('click', () => {
    if (onlyChanged) disorderHistory.changedOnly.delete(state.selected.id);
    else disorderHistory.changedOnly.add(state.selected.id);
    renderResult();
    $('disorder-changed-filter')?.focus({preventScroll:true});
  });
  group.append(element('p', '', summary.changed_outputs + ' of ' + summary.total_outputs +
    ' outputs changed from this model’s source defaults.'), button);
  return group;
}

document.getElementById('open-disorder-report').addEventListener('click', () =>
  document.getElementById('disorder-report-file').click());
document.getElementById('disorder-report-file').addEventListener('change', event => {
  const file = event.target.files[0];
  event.target.value = '';
  openDisorderSnapshot(file);
});
