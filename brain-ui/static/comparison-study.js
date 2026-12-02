// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const comparisonStudy = (() => {
  const get = id => document.getElementById(id);
  const models = new Map();
  const text = value => typeof value === 'string' && Boolean(value.trim());
  const pairs = (section, key) => JSON.stringify([section, key]);
  let context = null;
  let current = null;
  let shown = null;
  let preview = null;
  let plotWidth = 0;

  const {validateStudy,citation,describe,countText} = courseFigures;

  function validateReport(data) {
    validateStudy(data.study_course, data.model_id);
    if (data.study_projection === undefined) return;
    const p = data.study_projection, size = data.study_course.points.length;
    const fail = () => { throw new Error('The saved study-weighted model comparison has invalid visit data.'); };
    if (!size || !p || !text(p.method) || !Array.isArray(p.weights) || p.weights.length !== size ||
        !p.weights.every(w => Number.isFinite(w) && w >= 0 && w <= 1) || !Array.isArray(p.series)) fail();
    const expected = new Map();
    for (const s of data.sections) for (const row of s.rows) {
      const key = pairs(s.key,row.key);
      if (expected.has(key)) fail();
      expected.set(key,row);
    }
    for (const line of p.series) {
      if (!line) fail();
      const key = pairs(line.section_key,line.key), row = expected.get(key);
      if (!row || row.reference !== line.reference || !Array.isArray(line.values) ||
          line.values.length !== size || !line.values.every(Number.isFinite)) fail();
      expected.delete(key);
    }
    if (expected.size) fail();
  }

  function show(next) {
    context = next;
    const {live, archived, missingLink} = context;
    current = null;
    get('study-controls').hidden = true;
    get('study-error').hidden = true;
    get('study-title').textContent = archived ? archived.data.model + ' · saved published study' : 'Published study';
    get('study-context').textContent = archived ? 'Opened locally from ' + archived.file.name :
      live?.available && !missingLink ? 'Current model · ' + live.name : '';
    if (archived) {
      get('study-status').textContent = 'Showing the publication and model results stored in the opened file.';
      result(archived.data);
      return;
    }
    if (!live?.available || missingLink) {
      get('study-status').textContent = 'Select a current disorder from the library to see its published studies.';
      result(null);
      return;
    }
    const key = pairs(live.id, live.source_sha256);
    if (!models.has(key)) models.set(key, {model:live, studies:null, selected:'', loading:false, loadError:'', runs:new Map()});
    current = models.get(key);
    refresh(current);
  }

  function failure(message) {
    get('study-error-text').textContent = message;
    get('study-error').hidden = !message;
  }

  function refresh(entry) {
    if (entry !== current) return;
    const studies = entry.studies;
    get('study-controls').hidden = !studies?.length;
    if (!studies?.length) {
      preview = null;
      result(null);
      failure(entry.loadError);
      get('study-status').textContent = entry.loadError ? '' : studies ?
        'No published cohorts are curated for ' + entry.model.name + ' in this library. Choose Illustrative schedule to explore its model equations.' :
        'Looking up published cohorts for ' + entry.model.name + '…';
      if (!studies && !entry.loadError && !entry.loading) loadCatalog(entry);
      return;
    }
    const picker = get('study-select');
    const study = studies.find(row => row.id === entry.selected);
    if (preview !== study) {
      picker.replaceChildren(...studies.map(item => new Option(item.title,item.id)));
      picker.value = entry.selected;
      get('study-citation').replaceChildren(citation(study));
      get('study-preview').replaceChildren(describe([['Phase', study.phase],['Population',study.population],['Outcome',study.outcome]]));
      preview = study;
    }
    const run = entry.runs.get(study.id);
    failure(run?.error || '');
    get('study-run').disabled = Boolean(run?.pending || run?.report);
    get('study-run').textContent = run?.report ? 'Study comparison open' : run?.pending ? 'Opening study…' : 'Open study comparison';
    get('study-status').textContent = run?.report ? 'Showing ' + countText(study) + ' from the publication.' :
      run?.pending ? 'Preparing the study observations and model comparison…' : countText(study) + ' · time measured in ' + study.time_unit + '.';
    result(run?.report || null);
  }

  async function loadCatalog(entry) {
    entry.loading = true;
    try {
      const id = entry.model.id;
      const response = await request('/api/model-studies?model=' + encodeURIComponent(id));
      if (response.model_id !== id || !Array.isArray(response.studies)) throw new Error('The study list does not match the selected model.');
      const seen = new Set();
      for (const study of response.studies) {
        validateStudy(study,id);
        if (seen.has(study.id)) throw new Error('The study list contains a duplicate record.');
        seen.add(study.id);
      }
      entry.studies = response.studies;
      entry.selected = response.studies[0]?.id || '';
    } catch (error) { entry.loadError = error.message; }
    finally { entry.loading = false; refresh(entry); }
  }

  async function openReport() {
    const entry = current;
    if (!entry || !entry.selected) return;
    const id = entry.selected;
    if (entry.runs.get(id)?.pending || entry.runs.get(id)?.report) return;
    const run = {pending:true,error:'',report:null};
    entry.runs.set(id,run);
    refresh(entry);
    try {
      const data = await request('/api/model-comparison', {method:'POST',
        headers:{'Content-Type':'application/json','X-Run-Token':state.token},
        body:JSON.stringify({model:entry.model.id,study_id:id})});
      modelComparison.checkReport(data);
      if (data.model_id !== entry.model.id || data.source_sha256 !== entry.model.source_sha256 ||
          data.study_course?.id !== id || !text(data.id)) throw new Error('The returned study and model do not match this selection. Reload the library if the source has changed.');
      run.report = data;
    } catch (error) { run.error = error.message; }
    finally { run.pending = false; refresh(entry); }
  }

  function plot(study) {
    const chart = get('study-chart');
    plotWidth = chart.clientWidth;
    courseFigures.studyPlot(study,chart,get('study-x-label'),get('study-y-label'));
  }

  function orientation(data) {
    const el = get('study-orientation');
    el.replaceChildren(element('p','comparison-description',data.summary.changed_outputs + ' of ' +
      data.summary.total_outputs + ' model outputs differ between the two fixed profiles.'));
    for (const section of data.sections) {
      const details = element('details','study-output-group');
      details.append(element('summary','',section.name + ' (' + section.rows.length + ')'),
        modelComparison.tableFor(section.rows,false,section.name + ' · fixed profiles'));
      el.append(details);
    }
    const inputs = element('details','study-output-group');
    inputs.append(element('summary','','Fixed input profiles (' + data.inputs.length + ')'),
      modelComparison.tableFor(data.inputs,true,'Effective model settings and reference inputs'));
    el.append(inputs);
  }

  function result(data) {
    get('study-result').hidden = !data;
    get('study-jumps').hidden = !data;
    if (shown === data) return;
    shown = data;
    hideTermHelp();
    if (!data) return;
    const s = data.study_course;
    get('study-result-name').textContent = s.title;
    get('study-result-citation').replaceChildren(citation(s));
    get('study-metadata').replaceChildren(describe([['Phase',s.phase],['Population',s.population],['Outcome',s.outcome],
      ['Time origin',s.time_origin],['Time unit',s.time_unit],['Outcome unit',s.value_unit]]));
    get('study-limitations').replaceChildren(element('strong','','Interpretation. '),document.createTextNode(s.limitations));
    get('study-downloads').replaceChildren(modelComparison.downloads(data,'study-report-files'));
    courseFigures.observations(s,get('study-points'));
    plot(s);
    courseFigures.projection(data,'study-projection');
    orientation(data);
  }

  get('study-select').addEventListener('change', event => {
    if (!current) return;
    current.selected = event.target.value;
    refresh(current);
  });
  get('study-run').addEventListener('click',openReport);
  get('study-retry').addEventListener('click',() => {
    if (!current) return;
    if (current.loadError) { current.loadError = ''; refresh(current); }
    else openReport();
  });
  new ResizeObserver(() => {
    const chart = get('study-chart');
    if (shown?.study_course && chart.getBoundingClientRect().width > 0 &&
        chart.clientWidth !== plotWidth) plot(shown.study_course);
  }).observe(get('study-chart'));
  return {show,validateReport,leave() { context = null; current = null; }};
})();
