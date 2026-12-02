// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

// One inline instrument is shared by the disorder and reference workspaces.
const homeTime = (() => {
  const panel = document.getElementById('home-time');
  const id = key => document.getElementById('home-time-' + key);
  const el = (name, text) => { const n = document.createElement(name); if (text !== undefined) n.textContent = text; return n; };
  const models = new Map();
  let config = null, current = null, lastResult = null;
  panel.innerHTML = `
    <header class="home-time-heading"><h2 id="home-time-title" tabindex="-1">Time course</h2><p id="home-time-context"></p></header>
    <div id="home-time-workspace" hidden>
      <div class="home-time-chooser">
        <label id="home-time-model-label" hidden>Disorder model<select id="home-time-model"></select></label>
        <label>Time-course source<select id="home-time-mode"><option value="schedule">Illustrative schedule</option><option value="study">Published study</option></select></label>
      </div>
      <div class="home-time-body">
        <form id="home-time-form">
          <div id="home-time-schedule-controls">
            <label>Target inputs<select id="home-time-target"><option value="model_defaults">Model defaults</option><option value="editor_inputs">Current editor inputs</option></select></label>
            <div class="home-time-days"><label>Observation period (days)<input id="home-time-duration" type="number" min="1" max="365" step="1" value="30" required></label>
              <label>Days to reach target<input id="home-time-ramp" type="number" min="1" max="365" step="1" value="14" required></label></div>
            <p class="home-time-note">Inputs move from the fixed neurotypical reference toward the target, then hold. Simulated days describe an illustrative input schedule.</p>
          </div>
          <div id="home-time-study-controls" hidden>
            <div class="study-citation-host"><label for="home-time-study">Study or cohort</label><span id="home-time-picker-citation"></span></div>
            <select id="home-time-study"></select><div id="home-time-study-preview"></div>
          </div>
          <button id="home-time-run" class="primary-button" type="submit">Run time course</button>
          <p id="home-time-status" role="status"></p>
          <div id="home-time-error" class="error-message" role="alert" hidden><span></span> <button id="home-time-retry" type="button">Retry</button></div>
        </form>
        <section id="home-time-result" aria-label="Time-course results" hidden>
          <div class="study-citation-host"><h3 id="home-time-result-name"></h3><span id="home-time-citation"></span></div>
          <label id="home-time-output-label">Model output<select id="home-time-output"></select></label>
          <div id="home-time-legend"><span class="time-line-key">Scheduled profile</span> <span class="time-line-key time-reference-key">Fixed reference</span></div>
          <div id="home-time-y" class="study-native-scale" hidden></div><svg id="home-time-chart" role="img"></svg>
          <div id="home-time-x" class="study-native-scale" hidden></div>
          <div id="home-time-study-details"></div>
          <details id="home-time-samples"><summary>Sampled values</summary><div id="home-time-table"></div></details>
          <details id="home-time-projection" hidden><summary>Model comparison at study visits</summary>
            <div class="study-citation-host"><strong>Study-weighted model illustration</strong><span id="home-time-projection-citation"></span></div>
            <p id="home-time-projection-method"></p><label for="home-time-projection-output">Model output</label>
            <select id="home-time-projection-output"></select><div id="home-time-projection-values"></div>
          </details>
          <div id="home-time-downloads" class="home-time-downloads" aria-label="Download time-course report"></div>
        </section>
      </div>
    </div>
    <p id="home-time-unavailable" role="status">Loading the model trajectory…</p>`;

  function show(next) {
    config = next;
    const m = next?.model;
    id('workspace').hidden = !m;
    id('unavailable').hidden = Boolean(m);
    if (!m) {
      current = null;
      lastResult = null;
      id('unavailable').textContent = next?.unavailable || 'A current numerical disorder model is required for a time course.';
      return;
    }
    const key = JSON.stringify([m.id,m.source_sha256]);
    if (!models.has(key)) models.set(key,{model:m, mode:'schedule', duration:'30', ramp:'14', target:'model_defaults',
      preview:null, previewBusy:false, previewError:'', pending:false, runError:'', report:null, signature:'',
      catalog:null,catalogBusy:false,catalogError:'',studyId:'',studies:new Map(),output:''});
    current = models.get(key);
    id('model-label').hidden = !next.choices;
    if (next.choices) {
      if (id('model').options.length !== next.choices.length) {
        id('model').replaceChildren(...next.choices.map(item => new Option(item.name,item.id)));
      }
      id('model').value = m.id;
    }
    id('context').textContent = m.name;
    id('mode').value = current.mode;
    id('duration').value = current.duration;
    id('ramp').value = current.ramp;
    id('target').options[1].textContent = next.editorLabel || 'Current editor inputs';
    id('target').options[1].disabled = Boolean(next.editorUnavailable);
    if (next.editorUnavailable && current.target === 'editor_inputs') current.target = 'model_defaults';
    id('target').value = current.target;
    refresh();
  }

  function body() {
    const e = current, duration = Number(e.duration), ramp = Number(e.ramp);
    if (![duration,ramp].every(n => Number.isInteger(n) && n >= 1 && n <= 365)) throw new Error('Use whole numbers from 1 to 365 for both day settings.');
    const args = {model:e.model.id,duration_days:duration,ramp_days:ramp};
    if (e.target === 'editor_inputs') args.parameters = config.inputs();
    return args;
  }

  function record() { return current?.studies.get(current.studyId); }
  function selectedStudy() { return current.catalog?.find(s=>s.id===current.studyId); }
  function errorMessage() {
    return current.mode === 'study' ? current.catalogError || record()?.error :
      current.runError || (!current.report && current.previewError);
  }

  function status() {
    if (!current) return;
    const e = current, study = e.mode === 'study';
    let message;
    if (study) {
      if (e.catalogError) message = '';
      else if (!e.catalog) message = 'Looking up published cohorts…';
      else if (!e.catalog.length) message = 'No published cohorts are curated for ' + e.model.name + ' in this library.';
      else if (record()?.pending) message = 'Preparing the study comparison…';
      else if (record()?.report) message = 'Showing the saved study comparison.';
      else message = 'Open the study to inspect its reported follow-up times and outcomes.';
    } else if (e.pending) message = 'Calculating the selected schedule…';
    else if (e.report) {
      let same = false;
      try { same = e.signature === JSON.stringify(body()); } catch {}
      message = same ? 'Showing the saved time course.' : 'Settings changed. Results and downloads still show the last completed run.';
    } else if (e.preview) message = 'Preview uses model defaults over 30 days, reaching the target on day 14. Run the selected settings to save a report.';
    else message = e.previewBusy ? 'Calculating the default preview…' : '';
    id('status').textContent = message;
    id('run').disabled = study ? !e.studyId || Boolean(record()?.pending || record()?.report) : e.pending;
    id('run').textContent = study ? record()?.report ? 'Study comparison open' : 'Open study comparison' : e.pending ? 'Running…' : 'Run time course';
    const error = errorMessage();
    id('error').hidden = !error;
    id('error').firstElementChild.textContent = error || '';
  }

  function refresh() {
    const e = current;
    if (!e) return;
    const study = e.mode === 'study';
    panel.classList.toggle('home-study',study);
    id('schedule-controls').hidden = study;
    id('duration').disabled = study; id('ramp').disabled = study;
    id('study-controls').hidden = !study || !e.catalog?.length;
    if (study && e.catalog?.length) {
      id('study').replaceChildren(...e.catalog.map(s=>new Option(s.title,s.id)));
      id('study').value = e.studyId;
      const meta = selectedStudy();
      id('picker-citation').replaceChildren(courseFigures.citation(meta));
      id('study-preview').replaceChildren(courseFigures.describe([['Phase',meta.phase],['Population',meta.population],['Outcome',meta.outcome]]));
    }
    if (study && !e.catalog && !e.catalogBusy && !e.catalogError) fetchFor(e,'catalog');
    if (!study && !e.preview && !e.report && !e.previewBusy && !e.previewError) fetchFor(e,'preview');
    status();
    display(study ? record()?.report : e.report || e.preview);
  }

  async function fetchFor(e,kind) {
    const studies = kind === 'catalog';
    e[kind+'Busy'] = true;
    try {
      const url = studies ? '/api/model-studies' : '/api/model-time-preview';
      const d = await request(url+'?model='+encodeURIComponent(e.model.id));
      if (d.model_id !== e.model.id || (!studies && d.source_sha256 !== e.model.source_sha256)) throw new Error('The time-course data does not match the selected model.');
      if (studies) {
        if (!Array.isArray(d.studies)) throw new Error('The study catalog could not be read.');
        for (const s of d.studies) courseFigures.validateStudy(s,e.model.id);
        e.catalog = d.studies; e.studyId = e.catalog[0]?.id || '';
      } else {
        if (d.time_course?.target !== 'model_defaults' || d.time_course.duration_days !== 30 ||
            d.time_course.ramp_days !== 14 || d.time_course.days?.length !== 31) throw new Error('The default time-course preview is incomplete.');
        e.preview = d;
      }
    } catch (err) { e[kind+'Error'] = err.message; }
    finally { e[kind+'Busy'] = false; if (current === e) refresh(); }
  }

  async function run(event) {
    event?.preventDefault();
    const e = current;
    if (!e) return;
    const study = e.mode === 'study', selected = e.studyId;
    let args, run;
    if (study) {
      if (!selected || record()?.pending || record()?.report) return;
      args = {model:e.model.id,study_id:selected};
      run = {pending:true,error:'',report:null}; e.studies.set(selected,run);
    } else {
      if (e.pending) return;
      e.runError = '';
      try { args = body(); }
      catch (err) { e.runError = err.message; status(); return; }
      if (e.signature === JSON.stringify(args) && e.report) { status(); return; }
      e.pending = true;
    }
    status();
    try {
      const d = await request('/api/model-comparison',{method:'POST', headers:{'Content-Type':'application/json','X-Run-Token':config.token},body:JSON.stringify(args)});
      if (d.model_id !== e.model.id || d.source_sha256 !== e.model.source_sha256 || typeof d.id !== 'string' || !d.id) throw new Error('The returned report does not match this source revision.');
      if (study) {
        if (d.study_course?.id !== selected) throw new Error('The returned study does not match the selected cohort.');
        courseFigures.validateStudy(d.study_course,e.model.id);
        run.report = d;
      } else {
        if (d.time_course?.duration_days !== args.duration_days || d.time_course.ramp_days !== args.ramp_days ||
            d.time_course.target !== (args.parameters ? 'editor_inputs' : 'model_defaults')) throw new Error('The returned schedule does not match your settings.');
        e.report = d; e.signature = JSON.stringify(args);
      }
    } catch (err) { if (study) run.error = err.message; else e.runError = err.message; }
    finally { if (study) run.pending = false; else e.pending = false; if (current===e) refresh(); }
  }

  function downloads(d) {
    const bar = id('downloads');
    bar.replaceChildren();
    bar.hidden = !d.id;
    if (!d.id) return;
    bar.append(el('span','Download report'));
    for (const f of ['pdf','txt','md','json']) {
      const a = el('a',f.toUpperCase() + ' ↓'); a.className='download-button'; a.download='';
      a.href='/api/download/'+encodeURIComponent(d.id)+'?format='+f;
      a.setAttribute('aria-label','Download '+d.model+' time course as '+f.toUpperCase());
      bar.append(a);
    }
  }

  function display(d) {
    id('result').hidden = !d;
    if (lastResult === d) return;
    lastResult = d;
    if (!d) return;
    const s = d.study_course;
    id('output-label').hidden=Boolean(s); id('legend').hidden=Boolean(s);
    id('x').hidden=!s; id('y').hidden=!s;
    id('chart').removeAttribute('hidden'); id('chart').classList.toggle('study-chart',Boolean(s));
    id('citation').replaceChildren(); id('study-details').replaceChildren();
    id('samples').open=false;
    if (s) {
      id('result-name').textContent=s.title;
      id('citation').append(courseFigures.citation(s));
      id('study-details').append(courseFigures.describe([['Outcome',s.outcome],['Population',s.population],['Time origin',s.time_origin],['Interpretation',s.limitations]]));
      courseFigures.observations(s,id('table')); id('samples').firstElementChild.textContent='Published observations and intervals';
      id('samples').open=true;
    } else {
      const t=d.time_course;
      id('result-name').textContent=(d.id ? t.target==='editor_inputs' ? config.editorLabel || 'Editor inputs' : 'Model defaults' : 'Default preview')+' · '+t.duration_days+' simulated days';
      const labels=new Map(d.sections.flatMap(s=>s.rows.map(r=>[JSON.stringify([s.key,r.key]),r.name])));
      const picker=id('output');
      picker.replaceChildren(...t.series.map((trace,i)=>new Option(labels.get(JSON.stringify([trace.section_key,trace.key])) || trace.key,String(i))));
      const previous=t.series.findIndex(trace=>JSON.stringify([trace.section_key,trace.key])===current.output);
      const changed=t.series.findIndex(trace=>trace.values.some(v=>v!==trace.reference));
      picker.value=String(previous>=0?previous:Math.max(changed,0));
      id('samples').firstElementChild.textContent='Sampled values';
      samples();
    }
    courseFigures.projection(d,'home-time-projection');
    draw();
    downloads(d);
  }

  function samples() {
    const t=lastResult?.time_course;
    if (!t) return;
    const trace=t.series[Number(id('output').value)];
    if (!trace) { id('table').replaceChildren(); return; }
    current.output=JSON.stringify([trace.section_key,trace.key]);
    const compact=n=>String(Number(n.toPrecision(6)));
    const rows=t.days.map((day,i)=>{const delta=trace.values[i]-trace.reference;
      return [day,compact(trace.reference),compact(trace.values[i]),(delta>0?'+':'')+compact(delta)];});
    id('table').replaceChildren(courseFigures.table(id('output').selectedOptions[0].textContent,['Day','Reference','Scheduled','Change'],rows));
  }

  function draw() {
    if (!lastResult || !id('result').getClientRects().length) return;
    const chart=id('chart'),t=lastResult.time_course,s=lastResult.study_course;
    if (s) courseFigures.studyPlot(s,chart,id('x'),id('y'));
    else {
      const trace=t.series[Number(id('output').value)];
      if (trace) courseFigures.schedule(chart,t,trace,t.days.at(-1),id('output').selectedOptions[0].textContent);
    }
  }

  id('model').addEventListener('change',()=>config?.select(id('model').value));
  id('mode').addEventListener('change',()=>{if(current){current.mode=id('mode').value;refresh();}});
  id('study').addEventListener('change',()=>{if(current){current.studyId=id('study').value;refresh();}});
  for (const [field,prop] of [['duration','duration'],['ramp','ramp'],['target','target']]) {
    id(field).addEventListener(field==='target'?'change':'input',()=>{if(current){current[prop]=id(field).value;current.runError='';status();}});
  }
  id('form').addEventListener('submit',run);
  id('output').addEventListener('change',()=>{samples();draw();});
  id('retry').addEventListener('click',()=>{
    if (!current) return;
    if (current.mode==='study' && current.catalogError) {current.catalogError='';refresh();}
    else if (current.mode==='schedule' && current.previewError && !current.runError) {current.previewError='';refresh();}
    else run();
  });
  new ResizeObserver(draw).observe(id('result'));
  return {show,edited() { if (current?.target==='editor_inputs') status(); }};
})();
