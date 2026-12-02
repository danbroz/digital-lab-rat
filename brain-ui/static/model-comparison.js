// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const modelComparison = (() => {
  const panel = document.getElementById('comparison-panel');
  const completed = new Map();
  const pending = new Set();
  const failures = new Map();
  let visibleKey = '';
  let archived = null;
  let allowedSnapshot = null;
  let missingLink = false;
  let rendered = null;
  let timeView = new URLSearchParams(location.search).get('view') === 'time';

  let studyView = new URLSearchParams(location.search).get('mode') === 'study';

  const numeric = new Intl.NumberFormat('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 8});
  const pretty = n => n !== 0 && Math.abs(n) < 0.00000001 ? n.toExponential(3) : numeric.format(n);
  const signed = n => n > 0 ? '+' + pretty(n) : pretty(n);
  const nonempty = value => typeof value === 'string' && Boolean(value.trim());
  const textOrNull = value => value == null || typeof value === 'string';
  const selectedLive = () => {
    const opened = disorderHistory.opened.get(state.selected?.id);
    return opened ? opened.live : state.selected;
  };

  function checkReport(data) {
    const bad = () => { throw new Error('The comparison JSON has incomplete or inconsistent values.'); };
    if (data?.report_type !== 'model-default-reference-v1' ||
        ![data.model, data.model_id, data.source, data.source_sha256, data.method].every(nonempty) ||
        ![data.generated, data.notice, data.description].every(textOrNull) ||
        !Array.isArray(data.inputs) || !Array.isArray(data.sections)) bad();
    function validRow(row, field) {
      return row && nonempty(row.name) && nonempty(row.key) && textOrNull(row.definition) &&
        Number.isFinite(row.reference) && Number.isFinite(row[field]) && Number.isFinite(row.delta) &&
        row.delta === row[field] - row.reference;
    }
    if (!data.inputs.every(row => validRow(row, 'default_value') && nonempty(row.origin) &&
      textOrNull(row.source_definition) && textOrNull(row.reference_basis))) bad();
    let total = 0, changed = 0, largest = 0;
    for (const section of data.sections) {
      if (!section || !nonempty(section.name) || !nonempty(section.key) || !textOrNull(section.definition) ||
          !Array.isArray(section.rows)) bad();
      for (const row of section.rows) {
        if (!validRow(row, 'value')) bad();
        total++;
        if (row.delta) changed++;
        largest = Math.max(largest, Math.abs(row.delta));
      }
    }
    if (data.summary?.total_outputs !== total || data.summary.changed_outputs !== changed ||
        data.summary.max_abs_delta !== largest) bad();
    if ((data.study_course !== undefined && data.time_course !== undefined) ||
        (data.study_projection !== undefined && data.study_course === undefined)) bad();
    if (data.time_course !== undefined) comparisonTime.validate(data);
    if (data.study_course !== undefined) comparisonStudy.validateReport(data);
  }

  function address() {
    const url = new URL(location.href);
    if (state.activeTab !== 'comparison' && url.searchParams.get('tab') !== 'comparison') return;
    if (missingLink) return;
    if (archived && state.activeTab === 'comparison') {
      url.searchParams.delete('tab');
      url.searchParams.delete('model');
    } else if (state.selected) {
      url.searchParams.set('model', state.selected.id);
      url.searchParams.set('tab', state.activeTab);
    }
    if (state.activeTab === 'comparison' && timeView && !archived) url.searchParams.set('view', 'time');
    else url.searchParams.delete('view');
    if (state.activeTab === 'comparison' && timeView && studyView && !archived) url.searchParams.set('mode', 'study');
    else url.searchParams.delete('mode');
    history.replaceState(history.state, '', url);
  }

  function clearReport() {
    hideTermHelp();
    rendered = null;
    $('comparison-summary').replaceChildren();
    $('comparison-summary').hidden = true;
    $('comparison-data').hidden = true;
    $('comparison-jumps').hidden = true;
    $('comparison-inputs').replaceChildren();
    $('comparison-outputs').replaceChildren();
    $('comparison-error').hidden = true;
    $('comparison-changed').checked = false;
  }

  function message(text, caption, action) {
    const notice = $('comparison-notice');
    notice.replaceChildren();
    notice.hidden = !text;
    if (!text) return;
    notice.append(element('p', '', text));
    if (caption) {
      const button = element('button', 'secondary-button', caption);
      button.type = 'button';
      button.addEventListener('click', action);
      notice.append(button);
    }
  }

  function tableFor(rows, isInput, caption, profileLabel = 'Model default') {
    const tbl = element('table', 'comparison-table');
    tbl.append(element('caption', 'sr-only', caption));
    const header = tbl.createTHead().insertRow();
    const columns = [
      [isInput ? 'Input' : 'Measure', isInput ? 'A named input passed to the model equations.' : 'A named output calculated by the selected disorder model.'],
      ['Reference', 'The hypothetical neurotypical profile uses the selected model’s equations with fixed low-challenge settings.'],
      [profileLabel, profileLabel === 'Model default' ? 'The model runs with its effective library starting values. The input profiles list the source of each value.' :
        profileLabel === 'Scheduled' ? 'The model output at this sample of the scheduled input transition.' : 'The input or output at the full editor target.'],
      ['Change', profileLabel + ' minus neurotypical reference. Higher and lower describe numerical direction on this model’s scale.']
    ];
    for (const [label, definition] of columns) {
      const th = element('th');
      th.scope = 'col';
      th.append(element('span', '', label));
      appendTermHelp(th, label, definition);
      header.append(th);
    }
    const body = tbl.createTBody();
    for (const item of rows) {
      const tr = body.insertRow();
      const rowTitle = element('th');
      rowTitle.scope = 'row';
      rowTitle.append(element('span', '', item.name));
      let definition = item.definition;
      if (isInput && item.source_definition && item.source_definition !== item.definition) {
        definition = [definition, item.source_definition].filter(Boolean).join('\n\n');
      }
      appendTermHelp(rowTitle, item.name, definition);
      tr.append(rowTitle);
      const reference = tr.insertCell();
      reference.append(number(item.reference));
      if (isInput && item.reference_basis) {
        appendTermHelp(reference, item.name + ' reference setting', item.reference_basis);
      }
      const model = tr.insertCell();
      model.append(number(isInput ? item.default_value : item.value));
      if (isInput) model.append(element('small', 'comparison-origin', item.origin));
      if (isInput && Number.isFinite(item.library_default_value) && item.origin === 'Editor input') {
        model.append(element('small', 'comparison-origin', 'Library ' + pretty(item.library_default_value) + ' · ' + item.library_default_origin));
      }
      const delta = tr.insertCell();
      delta.className = 'comparison-change';
      delta.append(number(item.delta, true));
      delta.append(element('small', '', item.delta > 0 ? 'Higher' : item.delta < 0 ? 'Lower' : 'Unchanged'));
      tr.className = item.delta > 0 ? 'change-higher' : item.delta < 0 ? 'change-lower' : 'change-same';
    }
    return tbl;
  }

  function number(value, sign = false) {
    const span = element('span', 'comparison-value', sign ? signed(value) : pretty(value));
    span.title = String(value);
    return span;
  }

  function outputs() {
    hideTermHelp();
    if (!rendered) return;
    const container = $('comparison-outputs');
    const parts = [];
    for (const section of rendered.sections) {
      const rows = $('comparison-changed').checked ? section.rows.filter(row => row.delta !== 0) : section.rows;
      if (!rows.length) continue;
      const title = element('h4', '', section.name);
      appendTermHelp(title, section.name, section.definition);
      const label = rendered.time_course?.target === 'editor_inputs' ? 'Editor target' : 'Model default';
      parts.push(title, tableFor(rows, false, section.name + ' by profile', label));
    }
    if (!parts.length) parts.push(element('p', 'comparison-empty', $('comparison-changed').checked ?
      'No outputs changed. Clear the filter to inspect all output values.' : 'This model has no output measures.'));
    container.replaceChildren(...parts);
  }

  function downloads(data, id = 'comparison-report-downloads') {
    const nav = element('div', 'comparison-downloads');
    nav.id = id;
    nav.tabIndex = -1;
    nav.setAttribute('role', 'group');
    nav.setAttribute('aria-label', 'Download model comparison');
    nav.append(element('span', '', archived ? 'Original file' : 'Download report'));
    for (const format of archived ? ['json'] : ['pdf', 'txt', 'md', 'json']) {
      const link = element('a', 'download-button', format.toUpperCase() + ' ↓');
      link.href = archived ? archived.url : '/api/download/' + encodeURIComponent(data.id) + '?format=' + format;
      link.download = archived ? 'model-default-comparison.json' : '';
      link.setAttribute('aria-label', 'Download ' + data.model + ' comparison as ' + (format === 'md' ? 'Markdown' : format.toUpperCase()));
      nav.append(link);
    }
    return nav;
  }

  function display(data) {
    if (rendered === data) return;
    clearReport();
    rendered = data;
    const changedInputs = data.inputs.filter(input => input.delta !== 0).length;
    const stats = element('div', 'comparison-stats');
    for (const [label, value] of [
      ['Outputs changed', data.summary.changed_outputs + ' of ' + data.summary.total_outputs],
      ['Inputs changed', changedInputs + ' of ' + data.inputs.length],
      ['Largest absolute output change', pretty(data.summary.max_abs_delta)]
    ]) {
      const stat = element('div');
      stat.append(element('strong', '', value), element('span', '', label));
      stats.append(stat);
    }
    const inputLink = element('a', '', 'View input profiles ↓');
    inputLink.href = '#comparison-inputs-title';
    const actions = element('div', 'comparison-actions');
    actions.append(inputLink, downloads(data));
    const metadata = element('details', 'comparison-metadata');
    metadata.append(element('summary', '', 'Method and source'), element('p', '', data.method));
    const provenance = element('p');
    provenance.append(element('code', '', data.source), ' · SHA-256 ', element('code', '', data.source_sha256));
    metadata.append(provenance);
    if (data.notice) metadata.append(element('p', '', data.notice));
    if (data.generated) metadata.append(element('p', '', 'Report generated ' + data.generated));
    $('comparison-summary').replaceChildren(stats, actions, metadata);
    $('comparison-summary').hidden = false;
    $('comparison-data').hidden = false;
    $('comparison-jumps').hidden = false;
    if (data.inputs.length) {
      const label = data.time_course?.target === 'editor_inputs' ? 'Editor target' : 'Model default';
      $('comparison-inputs').append(tableFor(data.inputs, true, 'Effective input values and origins', label));
    } else {
      $('comparison-inputs').append(element('p', 'comparison-empty', 'This model has no adjustable inputs.'));
    }
    outputs();
    $('comparison-status').textContent = archived ? 'Saved comparison · ' + archived.file.name : 'Current library comparison · ' + data.model;
  }

  function active() { return state.activeTab === 'comparison'; }

  function show() {
    if (!active()) return;
    const title = $('comparison-title');
    const opened = disorderHistory.opened.get(state.selected?.id);
    const live = selectedLive();
    const editorTarget = archived?.data.time_course?.target === 'editor_inputs';
    $('comparison-fixed-view').textContent = editorTarget ? 'Target snapshot' : 'Default snapshot';
    $('comparison-time-view').disabled = Boolean(archived && !archived.data.time_course && !archived.data.study_course);
    $('comparison-fixed-view').setAttribute('aria-pressed', String(!timeView));
    $('comparison-time-view').setAttribute('aria-pressed', String(timeView));
    $('comparison-snapshot').hidden = timeView;
    $('comparison-time').hidden = !timeView;
    if (timeView) {
      visibleKey = '';
      $('time-mode-schedule').checked = !studyView;
      $('time-mode-study').checked = studyView;
      $('time-mode-schedule').disabled = Boolean(archived && !archived.data.time_course);
      $('time-mode-study').disabled = Boolean(archived && !archived.data.study_course);
      $('schedule-panel').hidden = studyView;
      $('study-panel').hidden = !studyView;
      const context = {live, opened, archived, missingLink};
      if (studyView) {
        comparisonTime.leave();
        comparisonStudy.show(context);
      } else {
        comparisonStudy.leave();
        comparisonTime.show(context);
      }
      return;
    }
    comparisonTime.leave();
    comparisonStudy.leave();
    document.querySelector('#comparison-snapshot .comparison-description').hidden = Boolean(editorTarget);
    if (archived) {
      visibleKey = '';
      title.textContent = archived.data.model + ' · saved comparison';
      const latest = state.models.find(m => m.id === archived.data.model_id);
      const modified = latest && latest.source_sha256 !== archived.data.source_sha256;
      message(modified ? 'The current source has changed since this file was saved. These values come from the opened file.' :
        'These values and definitions come from the opened file.', latest?.available ? 'Compare current model defaults' : null, () => {
        closeSaved();
        if (state.selected?.id !== latest.id) selectModel(latest);
        allowedSnapshot = disorderHistory.opened.get(latest.id);
        tabChanged();
      });
      display(archived.data);
      return;
    }
    title.textContent = 'Model defaults vs. neurotypical reference';
    if (missingLink || !live?.available || (opened && allowedSnapshot !== opened)) {
      visibleKey = '';
      clearReport();
      $('comparison-status').textContent = '';
      if (missingLink) message('The model in this link is outside the current library. Select a disorder to compare its defaults.');
      else if (!live?.available) message('A current numerical source model is required for a default comparison.');
      else message('The open file contains a saved disorder simulation. You can calculate a separate default comparison using the current library equations.',
        'Compare current model defaults', () => { allowedSnapshot = opened; show(); });
      return;
    }
    message(opened ? 'This comparison uses the current library source. The original saved run is available in Simulation.' : '');
    const key = live.id + '/' + live.source_sha256;
    visibleKey = key;
    if (completed.has(key)) { display(completed.get(key)); return; }
    clearReport();
    if (failures.has(key)) {
      $('comparison-status').textContent = '';
      $('comparison-error-text').textContent = failures.get(key);
      $('comparison-error').hidden = false;
      return;
    }
    $('comparison-status').textContent = 'Comparing ' + live.name + ' defaults with the reference…';
    if (pending.has(key)) return;
    // Let a comparison finish when readers switch tabs; returning reuses its saved report.
    pending.add(key);
    request('/api/model-comparison', {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-Run-Token': state.token},
      body: JSON.stringify({model: live.id})
    }).then(data => {
      checkReport(data);
      if (data.model_id !== live.id || data.source_sha256 !== live.source_sha256 || !nonempty(data.id)) {
        throw new Error('The source has changed since the library loaded. Refresh the page to load the current model.');
      }
      completed.set(key, data);
    }).catch(error => failures.set(key, error.message)).finally(() => {
      pending.delete(key);
      if (active() && !archived && visibleKey === key) show();
    });
  }

  function closeSaved() {
    if (archived) URL.revokeObjectURL(archived.url);
    archived = null;
  }

  function selectionChanged() {
    const hadSaved = Boolean(archived);
    closeSaved();
    if (hadSaved) $('disorder-import-status').textContent = '';
    missingLink = false;
    allowedSnapshot = null;
    tabChanged();
  }

  function tabChanged() {
    $('library-jumps').hidden = active();
    document.querySelector('.model-intro').hidden = active() && Boolean(archived || missingLink);
    address();
    if (active()) show();
    else { comparisonTime.leave(); comparisonStudy.leave(); }
  }

  function openSaved(data, file) {
    checkReport(data);
    closeSaved();
    missingLink = false;
    archived = {data, file, url: URL.createObjectURL(file)};
    studyView = Boolean(data.study_course);
    timeView = Boolean(data.time_course || data.study_course);
    activateTab('comparison');
    $(studyView ? 'study-title' : timeView ? 'time-title' : 'comparison-title').focus();
    announce('Opened saved comparison for ' + data.model + '.');
  }

  panel.querySelector('#comparison-changed').addEventListener('change', outputs);
  panel.querySelector('#comparison-fixed-view').addEventListener('click', () => { timeView = false; tabChanged(); });
  panel.querySelector('#comparison-time-view').addEventListener('click', () => { timeView = true; tabChanged(); });
  panel.querySelector('.time-source-mode').addEventListener('change', () => {
    studyView = $('time-mode-study').checked;
    tabChanged();
  });
  document.getElementById('open-editor-time').addEventListener('click', () => {
    const live = selectedLive();
    if (!live?.available || !$('parameter-form').reportValidity()) return;
    closeSaved();
    studyView = false;
    comparisonTime.useEditor(live);
    timeView = true;
    activateTab('comparison', true);
    $('time-title').focus();
  });
  panel.querySelector('#comparison-retry').addEventListener('click', () => {
    failures.delete(visibleKey);
    show();
  });
  return {selectionChanged, tabChanged, openSaved, tableFor, downloads, checkReport, unknownLink() { missingLink = true; },
    reselect() { if (archived || missingLink) selectionChanged(); }};
})();
