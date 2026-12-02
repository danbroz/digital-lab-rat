// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

// Reopen a local comparison as data. Only projected result fields reach the
// workbench; links, source code, and the rest of the original file stay local.
const savedRunImport = (() => {
  let readSequence = 0;
  const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  const label = value => typeof value === 'string' && value.trim().length > 0;
  const count = value => Number.isSafeInteger(value) && value >= 0;
  const normalized = value => Number.isFinite(value) && value >= 0 && value <= 1;

  function requireField(condition, message) {
    if (!condition) throw new Error(message);
  }

  function readComparison(report) {
    if (report?.report_type === 'disorder-simulation-v1' || (report?.model_id && Array.isArray(report.sections))) {
      const kind = report.report_type === 'model-default-reference-v1' ?
        report.study_course ? 'a published study comparison' : report.time_course ? 'a disorder time course' : 'a disorder default comparison' :
        'an individual disorder run';
      const error = new Error('This file contains ' + kind + '. Use Open saved run in the disorder library to view its original results.');
      error.disorderReport = true;
      throw error;
    }
    requireField(record(report) && (!Object.hasOwn(report, 'report_type') || report.report_type === 'reference-brain-v1'),
      'Choose a reference-brain comparison exported as JSON.');
    const {reference_parameters: baseline, scenario_overrides: overrides, counts, models, detail, circuit, changed_inputs} = report;
    requireField(record(baseline) && Object.keys(baseline).length && record(overrides) &&
      Object.entries(baseline).every(([key, value]) => label(key) && normalized(value)) &&
      Object.entries(overrides).every(([key, value]) => Object.hasOwn(baseline, key) && normalized(value)),
      'The report needs a saved reference profile and numeric scenario inputs from 0 to 1.');
    requireField(record(counts) && ['models', 'outputs', 'changed_models', 'changed_outputs'].every(key => count(counts[key])) &&
      count(changed_inputs) && Array.isArray(models) && models.length > 0 && counts.models === models.length &&
      counts.changed_models <= counts.models && counts.changed_outputs <= counts.outputs,
      'The saved comparison totals are missing or invalid.');
    const ids = new Set();
    for (const model of models) {
      requireField(record(model) && label(model.id) && !ids.has(model.id) && label(model.name) &&
        count(model.total_outputs) && count(model.changed_outputs) && model.changed_outputs <= model.total_outputs &&
        Number.isFinite(model.max_abs_delta) && model.max_abs_delta >= 0, 'A model summary is missing or invalid.');
      ids.add(model.id);
    }
    if (detail !== null) {
      requireField(record(detail) && ids.has(detail.id) && label(detail.name) && Array.isArray(detail.sections) &&
        detail.sections.every(section => record(section) && label(section.name) && Array.isArray(section.rows) &&
          section.rows.every(row => record(row) && label(row.name) &&
            [row.reference, row.value, row.delta].every(Number.isFinite))),
        'The inspected model or its saved output rows are invalid.');
    }
    requireField(validReferenceCircuit(circuit), 'The report needs valid saved cortical pulse traces.');
    // No downloads or executable strings are read from the imported envelope.
    const timestamp = typeof report.generated === 'string' ? Date.parse(report.generated) : NaN;
    const savedAt = Number.isFinite(timestamp) ? new Date(timestamp).toLocaleString(undefined, {
      dateStyle: 'medium', timeStyle: 'short', timeZone: 'UTC',
    }) + ' UTC' : '';
    return {baseline, overrides, savedAt, data: {counts, changed_inputs, models, detail, circuit}};
  }

  function reconcileInputs() {
    const saved = state.restoredRun;
    const pending = new Set(Object.keys(saved.baseline));
    const edits = new Map();
    let newInputs = 0;
    let changedBaselines = 0;
    for (const parameter of state.parameters) {
      const key = parameter.key;
      if (!pending.delete(key)) {
        newInputs++;
        continue;
      }
      if (saved.baseline[key] !== parameter.reference) changedBaselines++;
      const value = Object.hasOwn(saved.overrides, key) ? saved.overrides[key] : saved.baseline[key];
      if (value !== parameter.reference) edits.set(key, value);
    }
    state.edits = edits;
    state.lastInputs = Object.fromEntries(edits);
    const differences = [];
    if (!state.catalog) {
      differences.push(node('p', '', 'Load the current library to edit or recalculate. Your saved results are available here.'));
    } else {
      if (changedBaselines) differences.push(node('p', '', plural(changedBaselines, 'reference setting') +
        ' changed since this report. The editor keeps the saved scenario values. A new run compares them with the current reference.'));
      if (newInputs) differences.push(node('p', '', plural(newInputs, 'new control') +
        ' in the current library will use current reference settings.'));
      if (saved.data.detail && !state.models.has(saved.data.detail.id)) {
        differences.push(node('p', '', 'The saved model is outside the current library. A new run will inspect an available model.'));
      }
    }
    if (pending.size) {
      differences.push(node('p', '', state.catalog
        ? plural(pending.size, 'saved input') + ' outside the current library. A new run uses the available inputs.'
        : 'Saved scenario inputs'));
      const list = node('ul');
      for (const key of pending) {
        const value = Object.hasOwn(saved.overrides, key) ? saved.overrides[key] : saved.baseline[key];
        list.append(node('li', '', key + ' · ' + value));
      }
      differences.push(list);
    }
    const details = $('reopened-compatibility');
    details.querySelector('div').replaceChildren(...differences);
    details.hidden = !differences.length;
    details.open = differences.length > 0;
  }

  function openComparison(saved) {
    // A late response from a previous run/model selection cannot replace this file.
    ++state.requestVersion;
    state.busy = false;
    state.restoredRun = saved;
    $('reopened-source-note').hidden = false;
    state.lastRun = saved.data;
    $('run-error').hidden = true;
    reconcileInputs();
    state.scope = state.edits.size ? 'edited' : 'all';
    state.query = state.source = '';
    state.page = 0;
    $('parameter-search').value = '';
    selectTab('sim-tab');
    setBrowse(false);
    renderSources();
    renderParameters();
    $('reopened-heading').textContent = 'Opened saved run';
    $('reopened-description').textContent = [saved.file.name, saved.savedAt, 'Showing the original results and pulse traces.']
      .filter(Boolean).join(' · ');
    $('reopened-notice').hidden = false;
    renderResults(saved.data);
    bindReportDownloads(saved.data);
    window.dispatchEvent(new CustomEvent('reference-circuit', {detail: saved.data.circuit}));
    renderActivity();
    $('announcement').textContent = 'Opened saved results from ' + saved.file.name + '.';
    $('results-title').focus({preventScroll: true});
    $('results-title').scrollIntoView({block: 'nearest'});
  }

  function finishLiveRun() {
    const saved = state.restoredRun;
    state.restoredRun = null;
    $('reopened-source-note').hidden = true;
    $('reopened-notice').hidden = !saved;
    $('reopened-compatibility').hidden = true;
    if (saved) {
      $('reopened-heading').textContent = 'Recalculated with current code';
      $('reopened-description').textContent = 'Starting profile from ' + saved.file.name + '.';
    }
  }

  const picker = document.getElementById('saved-run-file');
  document.getElementById('open-saved-run').addEventListener('click', () => picker.click());
  picker.addEventListener('change', async () => {
    const file = picker.files[0];
    picker.value = '';
    if (!file) return;
    const sequence = ++readSequence;
    const requestVersion = state.requestVersion;
    $('saved-run-error').hidden = true;
    $('saved-run-progress').textContent = 'Reading ' + file.name + '…';
    $('saved-run-progress').hidden = false;
    try {
      const contents = await file.text();
      if (sequence !== readSequence || requestVersion !== state.requestVersion) return;
      const comparison = readComparison(JSON.parse(contents));
      openComparison({...comparison, file});
    } catch (error) {
      if (sequence !== readSequence) return;
      const message = error instanceof SyntaxError ? 'Choose a valid JSON comparison file.' : error.message;
      $('saved-run-error').textContent = 'Could not open the saved run. ' + message;
      if (error.disorderReport) {
        const link = node('a', '', 'Open the disorder library');
        link.href = '/';
        $('saved-run-error').append(' ', link);
      }
      $('saved-run-error').hidden = false;
    } finally {
      if (sequence === readSequence) $('saved-run-progress').hidden = true;
    }
  });

  return {reconcileInputs, finishLiveRun};
})();
