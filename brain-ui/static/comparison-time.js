// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const comparisonTime = (() => {
  const get = id => document.getElementById(id);
  const entries = new Map();
  const archives = new WeakMap();
  let context = null;
  let activeEntry = null;
  let shown = null;
  let chartWidth = 0;

  const traceKey = (section, key) => JSON.stringify([section, key]);
  const validDays = value => Number.isInteger(value) && value >= 1 && value <= 365;
  const valueText = value => value !== 0 && Math.abs(value) < 0.0001 ? value.toExponential(3) :
    String(Number(value.toFixed(6)));
  const difference = value => (value > 0 ? '+' : '') + valueText(value);
  const targetName = target => target === 'editor_inputs' ? 'Editor inputs' : 'Model defaults';

  function validate(data) {
    const t = data.time_course;
    const fail = () => { throw new Error('The time-course report has incomplete or inconsistent samples.'); };
    if (!t || !validDays(t.duration_days) || !validDays(t.ramp_days) ||
        !['model_defaults', 'editor_inputs'].includes(t.target) || typeof t.method !== 'string' ||
        !Array.isArray(t.days) || t.days.length !== t.duration_days + 1 || !t.days.every((day, i) => day === i) ||
        !Array.isArray(t.series)) fail();
    const expected = new Map();
    for (const section of data.sections) {
      for (const row of section.rows) {
        const key = traceKey(section.key, row.key);
        if (expected.has(key)) fail();
        expected.set(key, row);
      }
    }
    for (const trace of t.series) {
      if (!trace) fail();
      const key = traceKey(trace.section_key, trace.key);
      const row = expected.get(key);
      if (!row || trace.reference !== row.reference || !Array.isArray(trace.values) ||
          trace.values.length !== t.days.length || trace.values[0] !== row.reference ||
          !trace.values.every((n, i) => Number.isFinite(n) && (t.days[i] < t.ramp_days || n === row.value))) fail();
      expected.delete(key);
    }
    if (expected.size) fail();
  }

  function blank() {
    return {duration:'30', ramp:'14', target:'model_defaults', report:null, signature:null,
      pending:false, error:'', output:null, day:null};
  }

  function liveEntry(model) {
    const key = traceKey(model.id, model.source_sha256);
    if (!entries.has(key)) entries.set(key, blank());
    return entries.get(key);
  }

  function optionsFor(entry, live, editorCompatible) {
    const duration = Number(entry.duration), ramp = Number(entry.ramp);
    if (!validDays(duration) || !validDays(ramp)) throw new Error('Use whole numbers from 1 to 365 for both day settings.');
    const options = {model: live.id, duration_days:duration, ramp_days:ramp};
    if (entry.target === 'editor_inputs') {
      if (!editorCompatible || !get('parameter-form').checkValidity()) throw new Error('Check the input values in Simulation before using them as the target.');
      const values = modelInputs(live);
      if (Object.keys(values).length !== live.parameters.length) throw new Error('The editor and current source have different input sets.');
      options.parameters = {};
      for (const p of live.parameters) {
        const v = values[p.key];
        if (!Number.isFinite(v) || v < (p.min ?? 0) || v > (p.max ?? 1)) throw new Error('Check ' + p.name + ' in the simulation editor.');
        options.parameters[p.key] = v;
      }
    }
    return options;
  }

  function show(next) {
    context = next;
    const saved = next.archived;
    const live = next.live;
    const allowed = !next.missingLink && Boolean(live?.available);
    get('time-form').hidden = Boolean(saved) || !allowed;
    get('time-title').textContent = saved ? saved.data.model + ' · saved time course' : 'Time course';
    if (!saved && !allowed) {
      activeEntry = null;
      shown = null;
      get('time-error').hidden = true;
      get('time-result').hidden = true;
      get('time-jumps').hidden = true;
      get('time-status').textContent = '';
      get('time-context').textContent = next.missingLink ? 'Select a current disorder from the library.' : 'A current numerical source model is required for this experiment.';
      return;
    }
    if (saved) {
      if (!archives.has(saved)) archives.set(saved, {...blank(), report:saved.data});
      activeEntry = archives.get(saved);
    } else {
      activeEntry = liveEntry(live);
    }
    const entry = activeEntry;
    get('time-duration').value = entry.duration;
    get('time-ramp').value = entry.ramp;
    get('time-target').value = entry.target;
    get('time-target').options[1].disabled = Boolean(next.opened && !next.opened.compatible);
    get('time-context').textContent = saved ? 'Opened locally from ' + saved.file.name :
      'Current model · ' + live.name + (next.opened ? '. A new time course uses the current library equations.' : '');
    status();
    if (shown !== entry.report) renderResult(entry);
    else {
      get('time-result').hidden = !entry.report;
      get('time-jumps').hidden = !entry.report;
    }
  }

  function status() {
    const entry = activeEntry;
    if (!entry || !context) return;
    const error = get('time-error');
    error.textContent = entry.error;
    error.hidden = !entry.error;
    get('time-run').disabled = entry.pending;
    get('time-run').textContent = entry.pending ? 'Running…' : 'Run time course';
    let text = '';
    if (context.archived) text = 'Showing the samples and settings stored in this file.';
    else if (entry.pending) text = 'Evaluating the submitted input schedule…';
    else if (entry.report) {
      let draft;
      try { draft = optionsFor(entry, context.live, !context.opened || context.opened.compatible); }
      catch { draft = null; }
      text = JSON.stringify(draft) === entry.signature ? 'Showing the completed time course.' :
        'Settings changed. The chart, tables and downloads show the previous run. Run the time course to update them.';
    } else text = 'Choose a target and day settings, then run the experiment.';
    get('time-status').textContent = text;
  }

  async function run(event) {
    event.preventDefault();
    if (!context || context.archived || !activeEntry || activeEntry.pending) return;
    const entry = activeEntry, model = context.live;
    entry.error = '';
    let options;
    try { options = optionsFor(entry, model, !context.opened || context.opened.compatible); }
    catch (error) { entry.error = error.message; status(); return; }
    const signature = JSON.stringify(options);
    if (signature === entry.signature && entry.report) { status(); return; }
    entry.pending = true;
    status();
    try {
      const data = await request('/api/model-comparison', {method:'POST',
        headers:{'Content-Type':'application/json','X-Run-Token':state.token}, body:JSON.stringify(options)});
      modelComparison.checkReport(data);
      const t = data.time_course;
      if (!t || data.model_id !== model.id || data.source_sha256 !== model.source_sha256 ||
          typeof data.id !== 'string' || !data.id || t.duration_days !== options.duration_days ||
          t.ramp_days !== options.ramp_days || t.target !== (options.parameters ? 'editor_inputs' : 'model_defaults')) {
        throw new Error('The returned report does not match this model and schedule. Reload the current model if its source has changed.');
      }
      entry.report = data;
      entry.signature = signature;
    } catch (error) {
      entry.error = error.message;
    } finally {
      entry.pending = false;
      if (activeEntry === entry && context) {
        status();
        if (shown !== entry.report) renderResult(entry);
      }
    }
  }

  function renderResult(entry) {
    shown = entry.report;
    get('time-result').hidden = !shown;
    get('time-jumps').hidden = !shown;
    if (!shown) return;
    const t = shown.time_course;
    const footer = t.duration_days < t.ramp_days ? 'Observation ends before the inputs reach their targets.' :
      t.duration_days === t.ramp_days ? 'The final sample reaches the target.' : 'The inputs hold at their targets after the transition.';
    get('time-result-profile').textContent = targetName(t.target) + ' · ' + t.duration_days + ' days observed · ' +
      'target on day ' + t.ramp_days + ' · ' + t.days.length + ' samples. ' + footer;
    const daySelect = get('time-day'), outputSelect = get('time-output');
    const series = new Map(t.series.map(trace => [traceKey(trace.section_key, trace.key), trace]));
    entry.series = series;
    entry.rows = new Map();
    outputSelect.replaceChildren();
    for (const section of shown.sections) {
      const group = element('optgroup');
      group.label = section.name;
      for (const row of section.rows) {
        const key = traceKey(section.key, row.key);
        entry.rows.set(key, row);
        group.append(new Option(row.name, key));
      }
      if (group.children.length) outputSelect.append(group);
    }
    if (!entry.rows.has(entry.output)) {
      const changed = t.series.find(trace => trace.values.some(value => value !== trace.reference)) || t.series[0];
      entry.output = changed ? traceKey(changed.section_key, changed.key) : null;
    }
    if (entry.output !== null) outputSelect.value = entry.output;
    daySelect.replaceChildren(...t.days.map(day => new Option('Day ' + day, String(day))));
    if (!t.days.includes(entry.day)) entry.day = t.days.at(-1);
    daySelect.value = String(entry.day);
    get('time-downloads').replaceChildren(modelComparison.downloads(shown, 'time-report-files'));
    const inputTitle = t.target === 'editor_inputs' ? 'Editor target' : 'Model default';
    get('time-inputs').replaceChildren(shown.inputs.length ?
      modelComparison.tableFor(shown.inputs, true, 'Reference and full target inputs', inputTitle) :
      element('p', 'comparison-empty', 'This model has no adjustable inputs.'));
    renderMeasure();
    renderDay();
  }

  function samplesTable(entry, series, row) {
    const table = element('table', 'time-sample-table');
    table.append(element('caption','sr-only',row.name + ' by simulated day'));
    const heading = table.createTHead().insertRow();
    for (const name of ['Day','Reference','Scheduled','Change']) {
      const th = element('th','',name); th.scope = 'col'; heading.append(th);
    }
    const body = table.createTBody();
    entry.report.time_course.days.forEach((day, i) => {
      const tr = body.insertRow();
      const dayName = element('th','',String(day)); dayName.scope = 'row'; tr.append(dayName);
      [series.reference, series.values[i], series.values[i] - series.reference].forEach((n, k) => {
        const cell = tr.insertCell();
        cell.textContent = k === 2 ? difference(n) : valueText(n);
        cell.title = String(n);
      });
    });
    return table;
  }

  function renderMeasure() {
    const entry = activeEntry;
    const trace = entry.series.get(entry.output);
    const row = entry.rows.get(entry.output);
    get('time-chart').toggleAttribute('hidden', !trace);
    if (!trace) get('time-chart').replaceChildren();
    get('time-chart-legend').hidden = !trace;
    get('time-samples').replaceChildren(trace ? samplesTable(entry,trace,row) :
      element('p', 'comparison-empty', 'This source returned no output series.'));
    const label = get('time-output-name');
    label.replaceChildren(element('label','','Model output'));
    label.firstChild.htmlFor = 'time-output';
    if (row) appendTermHelp(label,row.name,row.definition);
    draw();
    readout();
  }

  function readout() {
    const entry = activeEntry;
    const trace = entry.series.get(entry.output);
    const index = entry.report.time_course.days.indexOf(entry.day);
    get('time-readout').textContent = trace ? 'Reference ' + valueText(trace.reference) + ' · scheduled ' +
      valueText(trace.values[index]) + ' · change ' + difference(trace.values[index] - trace.reference) : '';
  }

  function renderDay() {
    const entry = activeEntry, report = entry.report;
    const i = report.time_course.days.indexOf(entry.day);
    get('time-all-heading').textContent = 'Model outputs on day ' + entry.day;
    const tables = [];
    for (const section of report.sections) {
      const header = element('h4','',section.name);
      appendTermHelp(header,section.name,section.definition);
      const rows = section.rows.map(row => {
        const series = entry.series.get(traceKey(section.key,row.key));
        return {...row, value:series.values[i], delta:series.values[i] - series.reference};
      });
      if (rows.length) tables.push(header,modelComparison.tableFor(rows,false,section.name + ' on day ' + entry.day,'Scheduled'));
    }
    get('time-all-outputs').replaceChildren(...tables);
    readout();
    draw();
  }

  function draw() {
    const entry = activeEntry;
    if (!context || !entry?.report || !entry.series) return;
    const trace = entry.series.get(entry.output);
    if (!trace) return;
    const chart = get('time-chart');
    chartWidth = Math.round(chart.getBoundingClientRect().width);
    courseFigures.schedule(chart,entry.report.time_course,trace,entry.day,entry.rows.get(entry.output).name);
  }

  get('time-form').addEventListener('submit',run);
  for (const [id,key] of [['time-duration','duration'],['time-ramp','ramp'],['time-target','target']]) {
    const input = get(id);
    input.addEventListener(id === 'time-target' ? 'change' : 'input', () => {
      if (!activeEntry || !context || context.archived) return;
      activeEntry[key] = input.value;
      activeEntry.error = '';
      status();
    });
  }
  get('time-output').addEventListener('change', event => {
    if (!activeEntry?.report) return;
    activeEntry.output = event.target.value;
    renderMeasure();
  });
  get('time-day').addEventListener('change', event => {
    if (!activeEntry?.report) return;
    activeEntry.day = Number(event.target.value);
    renderDay();
  });
  new ResizeObserver(() => {
    if (Math.round(get('time-chart').getBoundingClientRect().width) !== chartWidth) draw();
  }).observe(get('time-chart'));
  return {validate, show, useEditor(model) { liveEntry(model).target = 'editor_inputs'; },
    leave() { activeEntry = null; context = null; }};
})();
