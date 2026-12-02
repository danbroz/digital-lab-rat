// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const molecularTargets = (() => {
  const panel = document.getElementById('molecular-panel');
  const get = part => document.getElementById('mol-' + part);
  const ns = 'http://www.w3.org/2000/svg';
  const views = ['binding', 'time', 'sensitivity'];
  const el = (tag, value) => {
    const n = document.createElement(tag);
    if (value !== undefined) n.textContent = value;
    return n;
  };
  const svg = (tag, attrs, content) => {
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (content !== undefined) n.textContent = content;
    return n;
  };
  const number = value => Number.isFinite(value) ? String(Number(value.toPrecision(5))) : '—';
  const text = (id, value) => { get(id).textContent = value; };
  const replace = (id, ...nodes) => get(id).replaceChildren(...nodes);
  const initialQuery = new URLSearchParams(location.search);
  let active = null, config = null, listing = null, experiment = null;
  let studyId = '', pairId = '', compoundId = '', targetId = '', coupling = 0, outputKey = '', shownView = 'binding';
  let manual = null;
  let previewRequest = null, listRequest = null, timer = 0, saving = false, retry = null;
  let entranceAvailable = initialQuery.get('tab') === 'molecular';
  let reportEpoch = 0, lastBinding = null, catalogRequest = null;

  panel.innerHTML = `
    <header class="mol-heading"><div><h2>Molecular targets</h2><p id="mol-context"></p></div></header>
    <div id="mol-catalog" hidden>
      <label for="mol-search" class="mol-search-label">Search the molecular catalog</label>
      <input id="mol-search" class="mol-search" type="search" placeholder="Find a disorder, compound, target or gene" autocomplete="off" aria-controls="mol-matches">
      <div id="mol-matches" class="mol-matches" hidden></div>
      <p id="mol-search-count" class="sr-only" role="status"></p>
      <div class="mol-selectors">
        <label id="mol-model-field">Disorder model<select id="mol-model"></select></label>
        <label>Compound<select id="mol-compound"></select></label>
        <label>Target<select id="mol-target"></select></label>
      </div>
      <p id="mol-coverage" class="mol-muted"></p>
    </div>
    <p id="mol-state" class="mol-state" role="status"></p>
    <div id="mol-error" class="error-message" role="alert" hidden><span></span> <button type="button" id="mol-retry" class="inline-action">Retry</button></div>
    <div id="mol-work" hidden>
      <details id="mol-taxonomy" class="mol-extra" hidden>
        <summary id="mol-taxonomy-label">Target identity and taxonomy</summary>
        <div>
          <div class="study-citation-host"><h4>Source taxonomy</h4><span id="mol-taxonomy-sources"></span></div>
          <div id="mol-taxonomy-data"></div>
        </div>
      </details>
      <div class="mol-views" role="tablist" aria-label="Molecular evidence views">
        <button id="mol-binding-tab" role="tab" type="button" aria-controls="mol-binding-view" aria-selected="true">Binding</button>
        <button id="mol-time-tab" role="tab" type="button" aria-controls="mol-time-view" aria-selected="false" tabindex="-1">Time course</button>
        <button id="mol-sensitivity-tab" role="tab" type="button" aria-controls="mol-sensitivity-view" aria-selected="false" tabindex="-1">Model sensitivity</button>
      </div>
      <section id="mol-binding-view" class="mol-view" role="tabpanel" aria-labelledby="mol-binding-tab">
        <div class="study-citation-host"><h3 id="mol-binding-title">Binding</h3><span id="mol-binding-sources"></span></div>
        <div id="mol-affinity" class="mol-evidence">
          <div class="study-citation-host"><h4 id="mol-affinity-status"></h4><span id="mol-affinity-sources"></span></div>
          <p id="mol-affinity-note" class="mol-muted"></p>
          <div id="mol-affinity-values"></div>
        </div>
        <p id="mol-no-pose" class="mol-muted" hidden></p>
        <div id="mol-docking">
        <p id="mol-method" class="mol-muted"></p>
        <div class="mol-binding-grid">
          <div class="mol-structure">
            <div class="mol-pose-tools"><label>Ligand pose<select id="mol-pose-mode">
              <option value="both">Overlay both poses</option><option value="observed">Experimental pose</option><option value="predicted">Docking pose</option>
            </select></label><label class="mol-check"><input type="checkbox" id="mol-pocket" checked>Pocket residues</label></div>
            <svg id="mol-pose" viewBox="0 0 450 275" role="img" aria-label="Experimental and docked ligand in the binding pocket" tabindex="0"></svg>
            <div class="mol-figure-foot"><div class="mol-legend"><span class="mol-observed">Experimental</span><span class="mol-predicted">Docked</span></div>
              <div class="mol-rotate"><button type="button" id="mol-left" aria-label="Rotate left">↶</button><button type="button" id="mol-right" aria-label="Rotate right">↷</button><button type="button" id="mol-reset">Reset view</button></div></div>
          </div>
          <div class="mol-facts"><h4>Structure and docking</h4><dl id="mol-structure-facts"></dl><p id="mol-dock-note" class="mol-muted"></p></div>
        </div>
        <p id="mol-binding-limit" class="mol-muted"></p>
        <details class="mol-extra"><summary>Docking settings, replay and pocket residues</summary><div class="mol-replay"><a id="mol-replay" class="download-button" download>Download docking replay (.zip)</a><p id="mol-replay-note" class="mol-muted"></p><code id="mol-replay-command"></code></div><div id="mol-settings"></div><div id="mol-residues"></div></details></div>
      </section>
      <div id="mol-study-control" class="mol-pickers" hidden>
        <label>Occupancy study<select id="mol-study"></select></label>
      </div>
      <section id="mol-time-view" class="mol-view" role="tabpanel" aria-labelledby="mol-time-tab" hidden>
        <div class="study-citation-host"><h3 id="mol-study-title">Measured target occupancy</h3><span id="mol-time-sources"></span></div>
        <p id="mol-time-empty" class="mol-muted" hidden></p>
        <div id="mol-observations"><p id="mol-population" class="mol-muted"></p>
        <div class="mol-chart-grid">
          <figure class="mol-plot"><figcaption>Measured target occupancy</figcaption><span class="mol-axis" id="mol-observed-unit"></span>
            <svg id="mol-occupancy-chart" role="img"></svg><p id="mol-time-origin" class="mol-axis"></p></figure>
          <figure id="mol-time-projection" class="mol-plot"><figcaption class="study-citation-host">Model outputs at the same visits <span id="mol-time-model-sources"></span></figcaption>
            <span class="mol-axis">Dimensionless model score</span><svg id="mol-time-model-chart" role="img"></svg>
            <p class="mol-legend"><span class="mol-observed">Disorder scenario</span><span class="mol-predicted">Fixed reference</span></p></figure>
        </div>
        <label id="mol-time-output-field" class="mol-select-label">Model output<select id="mol-time-output"></select></label>
        <p id="mol-time-assumption" class="mol-muted"></p>
        <p id="mol-study-limit" class="mol-muted"></p>
        <details class="mol-extra"><summary id="mol-time-table-label">Measurements and paired model values</summary><div id="mol-time-values"></div></details></div>
      </section>
      <section id="mol-sensitivity-view" class="mol-view" role="tabpanel" aria-labelledby="mol-sensitivity-tab" hidden>
        <div class="study-citation-host"><h3>Model sensitivity</h3><span id="mol-sensitivity-sources"></span></div>
        <p id="mol-mapping"></p><a id="mol-equations" target="_blank" rel="noopener noreferrer">Open model equations ↗</a>
        <div id="mol-mapped"><div class="mol-sensitivity-grid"><div class="mol-controls">
          <label for="mol-coupling">Assumed coupling <output id="mol-coupling-value" for="mol-coupling">0</output></label>
          <input type="range" id="mol-coupling" min="-1" max="1" step="0.05" value="0" aria-describedby="mol-coupling-help">
          <div class="mol-scale" aria-hidden="true"><span>−1</span><span>0</span><span>+1</span></div>
          <p class="mol-muted" id="mol-coupling-help"></p>
          <label for="mol-output">Model output</label><select id="mol-output"></select>
          <button id="mol-zero" type="button" class="inline-action">Reset coupling to zero</button>
        </div><figure class="mol-plot"><figcaption id="mol-sensitivity-name"></figcaption><span class="mol-axis">Dimensionless model score</span>
          <svg id="mol-sensitivity-chart" role="img"></svg>
          <p class="mol-legend"><span class="mol-observed">Disorder scenario</span><span class="mol-baseline">Unperturbed disorder</span><span class="mol-predicted">Fixed reference</span></p></figure></div>
        <details class="mol-extra"><summary>Model values by visit</summary><div id="mol-sensitivity-values"></div></details></div>
        <div id="mol-unmapped" hidden>
          <h4>Try a model input</h4>
          <p class="mol-muted">Set an input yourself to see how the original equations respond. The chosen value is your assumption about this model.</p>
          <div class="mol-manual-fields">
            <label>Model input<select id="mol-input"></select></label>
            <label>Assumed value (0–1)<input id="mol-input-value" type="number" min="0" max="1" step="any" inputmode="decimal" disabled></label>
            <button id="mol-apply" type="button" class="primary-button" disabled>Run what-if</button>
            <button id="mol-clear-input" type="button" class="inline-action" hidden>Restore defaults</button>
          </div>
          <p id="mol-manual-status" class="mol-muted" role="status"></p>
          <div id="mol-baselines" class="mol-data-table"></div>
        </div>
      </section>
      <footer class="mol-reports">
        <div><h3>Experiment report</h3><p class="mol-muted">Includes all three views, source citations and simulation code.</p></div>
        <button id="mol-save" type="button" class="primary-button">Prepare report</button>
        <div id="mol-downloads" aria-label="Download molecular experiment report"></div>
        <p id="mol-save-status" role="status"></p>
      </footer>
    </div>`;

  function clearError() {
    get('error').hidden = true;
    retry = null;
  }

  function showError(error, action) {
    get('error').firstElementChild.textContent = error.message;
    get('error').hidden = false;
    retry = action;
  }

  function clearReport() {
    reportEpoch++;
    saving = false;
    get('save').hidden = false;
    get('save').disabled = true;
    replace('downloads');
    text('save-status', '');
  }

  function sourceURL(raw) {
    if (typeof raw !== 'string' || !raw.trim()) return '';
    try {
      const url = new URL(raw,location.origin);
      if (!['https:','http:'].includes(url.protocol) || url.username || url.password) return '';
      if (url.origin === location.origin && !raw.startsWith('/') && !/^https?:/i.test(raw)) return '';
      return url.href;
    } catch { return ''; }
  }

  function sources(container, title, entries) {
    const valid = (entries || []).filter(s => s && (s.title || s.url));
    const unique = new Map(valid.map(s => [[s.url,s.title,s.locator].join('|'),s]));
    const items = [...unique.values()];
    if (!items.length) { replace(container); return; }
    const first = items[0];
    const bubble = courseFigures.citation({title,citation:first.title,url:sourceURL(first.url),locator:first.locator || ''});
    bubble.firstElementChild.setAttribute('aria-label','Sources for '+title);
    const body = bubble.querySelector('.study-bubble');
    body.replaceChildren();
    for (const [i,entry] of items.entries()) {
      const url = sourceURL(entry.url);
      const label = el(url ? 'a' : 'strong',entry.title || url);
      if (url) { label.href=url; label.target='_blank'; label.rel='noopener noreferrer'; }
      const group = el('div');
      if (i) group.className = 'mol-source-entry';
      group.append(label);
      if (entry.locator) group.append(el('p',entry.locator));
      body.append(group);
    }
    replace(container,bubble);
  }

  function selectOptions(control, values, chosen) {
    if (![...control.options].every((o,i) => o.value === values[i]?.[0] && o.text === values[i]?.[1]) ||
        control.options.length !== values.length) {
      control.replaceChildren(...values.map(([value,label]) => new Option(label, value)));
    }
    control.value = chosen;
  }

  function updateAddress() {
    if (panel.hidden || !active || !experiment) return;
    const url = new URL(location.href);
    url.searchParams.set('tab','molecular');
    url.searchParams.set('model',active);
    for (const key of ['pair','compound','target','study','input_key','input_value']) url.searchParams.delete(key);
    if (pairId) url.searchParams.set('pair',pairId);
    else {
      url.searchParams.set('compound',compoundId);
      url.searchParams.set('target',targetId);
    }
    if (studyId) url.searchParams.set('study',studyId);
    if (manual) {
      url.searchParams.set('input_key',manual.input_key);
      url.searchParams.set('input_value',String(manual.input_value));
    }
    if (coupling) url.searchParams.set('coupling',String(coupling));
    else url.searchParams.delete('coupling');
    if (shownView === 'binding') url.searchParams.delete('mview');
    else url.searchParams.set('mview',shownView);
    history.replaceState(history.state,'',url);
  }

  function view(name, focus = false) {
    shownView = name;
    for (const v of views) {
      const button = get(v + '-tab');
      const on = name === v;
      button.setAttribute('aria-selected', String(on));
      button.tabIndex = on ? 0 : -1;
      get(v + '-view').hidden = !on;
      if (on && focus) button.focus();
    }
    get('study-control').hidden = name === 'binding' || !experiment?.study;
    if (experiment?.binding && name === 'binding') drawPose();
    updateAddress();
  }

  const sorted = items => [...items].sort((a,b) => a.name.localeCompare(b.name));
  const nameOf = item => item.symbol && !item.name.toLowerCase().includes(item.symbol.toLowerCase())
    ? item.name + ' (' + item.symbol + ')' : item.name;

  function targetPicker() {
    const known = new Set(listing.known_targets[compoundId] || []);
    const groups = [
      ['Targets with catalog records', listing.targets.filter(t => known.has(t.id))],
      ['Other targets', listing.targets.filter(t => !known.has(t.id))]
    ];
    const nodes = [];
    for (const [label,items] of groups) {
      if (!items.length) continue;
      const group = el('optgroup');
      group.label = label;
      group.append(...items.map(t => new Option(nameOf(t),t.id)));
      nodes.push(group);
    }
    get('target').replaceChildren(...nodes);
    get('target').value = targetId;
  }

  function renderModelPicker() {
    const models = listing.models.some(m => m.id === active) ? listing.models : [config.model,...listing.models];
    selectOptions(get('model'),models.map(m => [m.id,m.name]),active);
    get('model-field').hidden = !config.onModel;
  }

  function renderPickers() {
    renderModelPicker();
    selectOptions(get('compound'),listing.compounds.map(c => [c.id,c.name]),compoundId);
    targetPicker();
    text('coverage', listing.models.length.toLocaleString() + ' disorders · ' +
      listing.compounds.length.toLocaleString() + ' compounds · ' + listing.targets.length.toLocaleString() + ' targets. Select any combination.');
    get('catalog').hidden = false;
  }

  function clearSearch() {
    get('search').value = '';
    replace('matches');
    get('matches').hidden = true;
    text('search-count','');
  }

  const greek = {'α':'alpha','β':'beta','γ':'gamma','δ':'delta','κ':'kappa','μ':'mu','ω':'omega'};
  function folded(value) {
    return String(value).normalize('NFKD').toLowerCase().replace(/[αβγδκμω]/g,c => greek[c]).replace(/[\u0300-\u036f]/g,'');
  }

  function indexCatalog(items, definitions = {}) {
    return items.map(item => {
      const termText = (item.terms || []).flatMap(term => {
        const entry = Object.hasOwn(definitions,term) ? definitions[term] : null;
        return entry ? [entry.axis,entry.definition] : [];
      });
      const words = [item.name,item.id,item.symbol,item.gene,item.genes,item.family,item.aliases,item.synonyms,
        item.target_class,item.terms,item.accessions,item.atc,item.atc_codes,item.species,item.gtop_id,item.chembl_id,item.pubchem_cid,
        termText].flat().filter(Boolean).join(' ');
      const haystack = folded(words);
      return {item,haystack:haystack+' '+haystack.replace(/[-_ ]/g,'')};
    });
  }

  function searchCatalog() {
    const query = folded(get('search').value.trim());
    if (!query || !listing) { clearSearch(); return; }
    const words = query.split(/\s+/);
    const results = [];
    let total = 0;
    for (const [field,label,items] of [
      ['model','Disorders',listing.index.models], ['compound','Compounds',listing.index.compounds],
      ['target','Targets',listing.index.targets]
    ]) {
      const hits = items.filter(({haystack}) => words.every(w => haystack.includes(w))).map(row => row.item);
      if (!hits.length) continue;
      hits.sort((a,b) => Number(!a.name.toLowerCase().startsWith(query)) - Number(!b.name.toLowerCase().startsWith(query)));
      total += hits.length;
      const group = el('div'), labelEl = el('h4',label + ' (' + hits.length + ')');
      group.append(labelEl);
      for (const match of hits.slice(0,10)) {
        const button = el('button',nameOf(match));
        button.type='button';
        button.addEventListener('click',() => {
          clearSearch();
          const control=get(field);
          control.focus();
          if (control.value === match.id) return;
          control.value=match.id;
          control.dispatchEvent(new Event('change'));
        });
        group.append(button);
      }
      if (hits.length > 10) group.append(el('small','Showing the first 10. Type more to narrow the results.'));
      results.push(group);
    }
    if (!total) results.push(el('p','No matching disorders, compounds or targets.'));
    replace('matches',...results);
    get('matches').hidden = false;
    text('search-count',total + ' matching catalog entries.');
  }

  function show(options) {
    if (!options.model) return;
    config = options;
    if (active === options.model.id) { updateAddress(); return; }
    active = options.model.id;
    clearTimeout(timer);
    listRequest?.abort();
    previewRequest?.abort();
    experiment = null;
    lastBinding = null;
    studyId = '';
    coupling = 0;
    manual = null;
    outputKey = '';
    clearSearch();
    clearError();
    clearReport();
    text('context', options.model.name);
    get('work').hidden = true;
    if (listing) renderModelPicker();
    else get('catalog').hidden = true;
    loadList();
  }

  function sharedCatalog() {
    if (catalogRequest) return catalogRequest;
    // Independent from the abortable model request so rapid disorder switches share one transfer.
    catalogRequest = request('/api/molecular-catalog').then(d => {
      if (!d.compounds?.length || !d.targets?.length || !d.known_targets) {
        throw new Error('The compound and target inventory could not be loaded.');
      }
      const compounds=sorted(d.compounds), targets=sorted(d.targets);
      return {...d,compounds,targets,index:{compounds:indexCatalog(compounds),
        targets:indexCatalog(targets,d.metadata?.taxonomy_definitions)}};
    }).catch(error => { catalogRequest=null; throw error; });
    return catalogRequest;
  }

  async function loadList() {
    clearError();
    const model = active;
    const ctl = new AbortController();
    listRequest = ctl;
    text('state', 'Loading the molecular catalog…');
    try {
      const [catalog,d] = await Promise.all([sharedCatalog(),
        request('/api/molecular-targets?' + new URLSearchParams({model,view:'model'}),{signal:ctl.signal})]);
      if (active !== model || ctl.signal.aborted) return;
      if (d.model_id !== model || !d.models?.length || !d.pairs?.length) {
        throw new Error('The molecular catalog could not be loaded for this disorder.');
      }
      const first = !listing;
      const models = sorted(d.models);
      listing = {...d,...catalog,models,index:{...catalog.index,models:indexCatalog(models)}};
      const fallback = d.pairs[0];
      if (!compoundId || !targetId) {
        compoundId = fallback.compound_id;
        targetId = fallback.target_id;
      }
      if (entranceAvailable && (!initialQuery.has('model') || initialQuery.get('model') === model)) {
        const linked = d.pairs.find(p => p.id === initialQuery.get('pair'));
        if (linked) {
          compoundId = linked.compound_id;
          targetId = linked.target_id;
        } else if (initialQuery.has('compound') && initialQuery.has('target')) {
          const c = initialQuery.get('compound'), t = initialQuery.get('target');
          if (listing.compounds.some(item => item.id === c) && listing.targets.some(item => item.id === t)) {
            compoundId = c;
            targetId = t;
          }
        }
        studyId = initialQuery.get('study') || '';
        const k = Number(initialQuery.get('coupling'));
        if (Number.isFinite(k) && k >= -1 && k <= 1) coupling = k;
        const v = initialQuery.get('mview');
        if (views.includes(v)) shownView = v;
        if (initialQuery.has('input_key') && initialQuery.get('input_value')?.trim()) {
          const value = Number(initialQuery.get('input_value'));
          if (Number.isFinite(value) && value >= 0 && value <= 1) {
            manual = {input_key:initialQuery.get('input_key'),input_value:value};
          }
        }
      }
      entranceAvailable = false;
      if (first) renderPickers();
      else renderModelPicker();
      await loadExperiment();
    } catch (e) {
      if (ctl.signal.aborted) return;
      text('state', '');
      showError(e, loadList);
    }
  }

  function settings() {
    pairId = listing.pairs.find(p => p.compound_id === compoundId && p.target_id === targetId)?.id || '';
    const selection = pairId ? {pair:pairId} : {compound:compoundId,target:targetId};
    const s = {model:active, ...selection, coupling, ...manual};
    if (studyId) s.study = studyId;
    return s;
  }

  async function loadExperiment() {
    clearError();
    clearTimeout(timer);
    previewRequest?.abort();
    const ctl = new AbortController();
    previewRequest = ctl;
    clearReport();
    text('state', 'Calculating molecular experiment…');
    try {
      const data = await request('/api/molecular-experiment?' + new URLSearchParams(settings()), {signal:ctl.signal});
      if (ctl.signal.aborted) return;
      if (data.model_id !== active || data.compound?.id !== compoundId || data.target?.id !== targetId ||
          !data.affinity || !Array.isArray(data.baseline_outputs)) {
        throw new Error('The molecular experiment did not match the selected model and target.');
      }
      experiment = data;
      studyId = data.study?.id || '';
      coupling = data.sensitivity?.coupling || 0;
      manual = data.manual ? {input_key:data.manual.input_key, input_value:data.manual.input_value} : null;
      renderExperiment();
      get('work').hidden = false;
      text('state', '');
      get('save').disabled = false;
    } catch (e) {
      if (ctl.signal.aborted) return;
      experiment = null;
      get('work').hidden = true;
      text('state', '');
      if (studyId && /choose a published occupancy study/i.test(e.message)) {
        studyId = '';
        showError(new Error('The linked study is unavailable for this compound. Retry to open its default study settings.'),loadExperiment);
      } else if (manual && /editable input|curated pathway sensitivity|input value/i.test(e.message)) {
        manual = null;
        showError(new Error('The linked input is unavailable for this selection. Retry to open the model at its defaults.'),loadExperiment);
      } else showError(e, loadExperiment);
    }
  }

  function facts(id, rows) {
    replace(id, ...rows.flatMap(([label,value]) => [el('dt',label), el('dd',String(value))]));
  }

  const seriesKey = trace => trace.section_key + '/' + trace.key;
  function renderTaxonomy(target) {
    const entries = target.taxonomy || [];
    get('taxonomy').hidden = !entries.length;
    if (!entries.length) return;
    text('taxonomy-label','Target identity and taxonomy · ' + nameOf(target));
    sources('taxonomy-sources','target identity and taxonomy',target.workbook_sources);
    const nodes = [];
    const fields = [['receptor','Receptor'],['target_class','Target class'],['family','Family'],['gene','Gene'],
      ['subunits','Subunit IDs'],['composition','Composition'],['uniprot','UniProt'],['target_id','Source target ID'],
      ['terms','Action terms across assays']];
    for (const entry of entries) {
      const dl=el('dl');
      for (const [key,label] of fields) {
        const val=entry[key];
        if (val === null || val === undefined || val === '' || (Array.isArray(val) && !val.length)) continue;
        dl.append(el('dt',label),el('dd',Array.isArray(val) ? val.join(', ') : String(val)));
      }
      if (entry.sheet) {
        dl.append(el('dt','Workbook location'),el('dd',entry.sheet + (entry.row ? ' · row ' + entry.row : '')));
      }
      nodes.push(dl);
    }
    if (target.taxonomy_definitions?.length) {
      const details = el('details'), list = el('dl');
      details.className = 'mol-extra';
      details.append(el('summary','Definitions of action terms'));
      for (const record of target.taxonomy_definitions) {
        const label = record.term + (record.axis ? ' · ' + record.axis : '');
        list.append(el('dt',label),el('dd',record.definition));
      }
      details.append(list);
      nodes.push(details);
    }
    replace('taxonomy-data',...nodes);
  }

  function renderAffinity(affinity) {
    get('affinity').dataset.status = affinity.status;
    text('affinity-status', affinity.label);
    text('affinity-note', affinity.description);
    sources('affinity-sources','compound–target evidence',affinity.sources);
    const observations = affinity.observations || [];
    if (!observations.length) { replace('affinity-values'); return; }
    const details = el('details'), summary = el('summary', observations.length === 1
      ? '1 reported observation' : observations.length.toLocaleString() + ' reported observations');
    details.className = 'mol-extra';
    const list = el('ol');
    for (const obs of observations) {
      const row = el('li',obs.display);
      const refs = (affinity.sources || []).filter(ref => obs.source_ids?.includes(ref.id) && sourceURL(ref.url));
      for (const [i,ref] of refs.entries()) {
        const link=el('a','Source '+(i+1));
        link.href=sourceURL(ref.url); link.target='_blank'; link.rel='noopener noreferrer';
        link.title=ref.title;
        row.append(' ',link);
      }
      list.append(row);
    }
    details.append(summary,list);
    replace('affinity-values',details);
  }

  function renderExperiment() {
    const {binding, study, studies, mapping, sensitivity, availability, affinity, compound, target} = experiment;
    const mapped = availability.sensitivity;
    renderTaxonomy(target);
    renderAffinity(affinity);
    text('binding-title', compound.name + ' · ' + nameOf(target));
    get('docking').hidden = !binding;
    get('no-pose').hidden = Boolean(binding);
    if (binding) {
      if (lastBinding !== binding.id) renderBinding(binding);
      lastBinding = binding.id;
    } else {
      geometry = null;
      lastBinding = null;
      sources('binding-sources','binding',[]);
      text('no-pose','The catalog contains no experimental pose and docking replay for this combination.');
    }

    get('observations').hidden = !study;
    get('time-empty').hidden = Boolean(study);
    get('time-projection').hidden = !mapped;
    get('time-output-field').hidden = !mapped;
    get('time-assumption').hidden = !study;
    get('equations').href = '/?' + new URLSearchParams({model:experiment.model_id,tab:'source'});
    get('mapped').hidden = !mapped;
    get('unmapped').hidden = mapped;

    sources('time-sources','measured target occupancy',study?.sources || affinity.sources);
    sources('time-model-sources','model mapping',mapping?.sources);
    sources('sensitivity-sources','model sensitivity',[...(mapping?.sources || []),...(study?.sources || []),
      ...(!mapping && !study ? affinity.sources || [] : [])]);
    if (study) {
      selectOptions(get('study'), studies.map(s => [s.id,s.title]), study.id);
      text('study-title', study.title);
      text('population', study.population + ' ' + study.outcome);
      text('observed-unit', study.value_unit);
      text('time-origin', 'Time (' + study.time_unit + ') · ' + study.time_origin);
      text('study-limit', study.limitations);
      const times = study.points.map(p => p.time);
      plot('occupancy-chart',times,[{values:study.points.map(p=>p.value),kind:'measured',name:'Measured occupancy'}],
        study.time_unit,study.value_unit);
      text('time-table-label', mapped ? 'Measurements and paired model values' : 'Study measurements');
      if (!mapped) {
        const visits = study.points.some(p => p.visit), spreads = study.points.some(p => Number.isFinite(p.sd));
        const columns = ['Time ('+study.time_unit+')',...(visits ? ['Visit window'] : []),study.value_unit,...(spreads ? ['Standard deviation'] : [])];
        const rows = study.points.map(p => [number(p.time),...(visits ? [p.visit || '—'] : []),number(p.value),...(spreads ? [number(p.sd)] : [])]);
        replace('time-values',courseFigures.table(study.outcome,columns,rows));
        text('time-assumption','These measurements come from the published study population. This disorder has no curated equation linking the selected pair to its outputs.');
      }
    } else {
      text('study-title','Target occupancy over time');
      text('time-empty','No human occupancy time course is available in this catalog for ' + compound.name + ' and ' + nameOf(target) + '.');
    }

    if (mapped) {
      const fallback = sensitivity.series.find(trace => trace.key === mapping.node) || sensitivity.series[0];
      if (!sensitivity.series.some(trace => seriesKey(trace) === outputKey)) outputKey = seriesKey(fallback);
      const options = sensitivity.series.map(trace => [seriesKey(trace),trace.name]);
      for (const id of ['output','time-output']) selectOptions(get(id),options,outputKey);
      text('mapping',mapping.rationale);
      text('coupling-help',sensitivity.method);
      setCouplingValue(coupling);
      renderOutput();
    } else {
      text('mapping','This model has no curated occupancy-to-output calculation for the selected pair. You can compare its defaults with the reference or choose an input for a what-if.');
      renderManual();
    }
    view(shownView);
  }

  function renderManual() {
    const inputs = experiment.inputs || [];
    const choices = [['','Choose a model input'],...inputs.map(p => [p.id,p.name])];
    selectOptions(get('input'),choices,manual?.input_key || '');
    get('input-value').value = manual ? manual.input_value : '';
    if (manual) get('input').title = inputs.find(p => p.id === manual.input_key)?.description || '';
    else get('input').removeAttribute('title');
    get('input-value').disabled = !get('input').value;
    get('apply').disabled = true;
    get('clear-input').hidden = !manual;
    text('manual-status',manual ? experiment.manual.input_name + ' = ' + number(manual.input_value) + '. ' + experiment.manual.method : '');
    const headers = ['Model output','Disorder default',...(manual ? ['Your what-if','Change from default'] : []),'Neurotypical reference'];
    const rows = experiment.baseline_outputs.map(r => [r.name,number(r.baseline),
      ...(manual ? [number(r.scenario),number(r.scenario-r.baseline)] : []),number(r.reference)]);
    replace('baselines',courseFigures.table(manual ? 'Outputs with your selected input' : 'Original model outputs',headers,rows));
  }

  function manualEdits(newInput = false) {
    if (!experiment) return;
    const id = get('input').value, field = get('input-value');
    const item = experiment.inputs.find(i => i.id === id);
    if (item?.description) get('input').title = item.description;
    else get('input').removeAttribute('title');
    field.disabled = !item;
    if (newInput) field.value = item ? (manual?.input_key === id ? manual.input_value : item.default) : '';
    const value = field.valueAsNumber;
    const valid = Boolean(item) && Number.isFinite(value) && value >= 0 && value <= 1;
    const dirty = item ? (!manual || id !== manual.input_key || value !== manual.input_value) : Boolean(manual);
    get('apply').disabled = !dirty || !valid;
    get('clear-input').hidden = !manual && !item;
    const note = item ? 'Disorder default ' + number(item.default) + ' · neurotypical reference ' + number(item.reference) + '.' : '';
    text('manual-status',dirty ? note + (item && !valid ? ' Enter a value from 0 to 1.' :
      item ? ' Run the what-if to update the results and report.' : ' Restore defaults to remove the applied assumption.') :
      experiment.manual?.method || note);
    if (dirty) clearReport();
    else get('save').disabled = false;
  }

  function setCouplingValue(value) {
    get('coupling').value = value;
    const formatted = value > 0 ? '+' + number(value) : number(value);
    get('coupling-value').value = formatted;
    get('coupling').setAttribute('aria-valuetext', formatted);
  }

  function renderOutput() {
    const {study, sensitivity, mapping} = experiment;
    const trace = sensitivity.series.find(s => seriesKey(s) === outputKey);
    if (!trace) return;
    const times = study.points.map(p => p.time);
    const reference = {kind:'reference',name:'Fixed reference',values:times.map(()=>trace.reference)};
    const baseline = {kind:'baseline',name:'Unperturbed disorder',values:times.map(()=>trace.baseline)};
    const scenario = {kind:'scenario',name:'Disorder scenario',values:trace.values};
    plot('time-model-chart', times, [reference,scenario], study.time_unit, trace.name);
    plot('sensitivity-chart', times, [reference,baseline,scenario], study.time_unit, trace.name);
    text('sensitivity-name',trace.name);
    text('time-assumption','Coupling ' + number(sensitivity.coupling) + ' to ' + mapping.node.replaceAll('_',' ') + '. Change this assumption in Model sensitivity.');
    const timeLabel = 'Time ('+study.time_unit+')';
    const hasVisit = study.points.some(p => p.visit);
    const hasSD = study.points.some(p => Number.isFinite(p.sd));
    const columns = [timeLabel,...(hasVisit ? ['Visit window'] : []),study.value_unit,
      ...(hasSD ? ['Standard deviation'] : []),'Disorder scenario','Fixed reference'];
    const rows = study.points.map((p,i) => [number(p.time),...(hasVisit ? [p.visit || '—'] : []),
      number(p.value),...(hasSD ? [number(p.sd)] : []),number(trace.values[i]),number(trace.reference)]);
    replace('time-values',courseFigures.table(study.outcome + ' and ' + trace.name,columns,rows));
    replace('sensitivity-values',courseFigures.table(trace.name,
      [timeLabel,...(hasVisit ? ['Visit window'] : []),'Disorder scenario','Unperturbed disorder','Fixed reference','Scenario change'],
      times.map((t,i)=>[number(t),...(hasVisit ? [study.points[i].visit || '—'] : []),number(trace.values[i]),
        number(trace.baseline),number(trace.reference),number(trace.values[i]-trace.baseline)])));
  }

  function plot(id, times, series, timeUnit, name) {
    const chart = get(id);
    const width = 460, height = 175, x0 = 46, x1 = width - 17, y0 = 17, y1 = height - 35;
    const end = Math.max(1,...times);
    const numbers = series.flatMap(s=>s.values);
    const high = Math.max(...numbers), low = Math.min(...numbers);
    const padding = Math.max((high-low)*.14, high===low ? Math.abs(high)*.06 || .05 : .0001);
    const min = Math.min(low, Math.max(0,low-padding));
    const max = high + padding;
    const x = v => x0 + v/end*(x1-x0);
    const y = v => y1 - (v-min)/(max-min)*(y1-y0);
    chart.setAttribute('viewBox','0 0 '+width+' '+height);
    const study = experiment.study;
    const windows = study.points.filter(p=>p.visit).map(p=>number(p.time)+' · '+p.visit);
    const visitNote = windows.length ? ' Visit windows: '+windows.join('. ')+'.' : '';
    chart.setAttribute('aria-label',name+' at '+times.length+' study visits. Time in '+timeUnit+'.'+visitNote+' Exact values are in the table.');
    const items = [];
    for (const f of [0,.5,1]) {
      const v = min+f*(max-min);
      items.push(svg('line',{x1:x0,x2:x1,y1:y(v),y2:y(v),class:'mol-gridline'}),
        svg('text',{x:x0-6,y:y(v)+3,'text-anchor':'end'},String(Number(v.toPrecision(3)))));
    }
    const shown = study.time_unit === 'study visit' ? [...new Set(times)] : [0,end/2,end];
    for (const tick of shown) items.push(svg('text',{x:x(tick),y:y1+16,'text-anchor':'middle'},String(Number(tick.toPrecision(4)))));
    items.push(svg('text',{x:(x0+x1)/2,y:height-3,'text-anchor':'middle'},'Time ('+timeUnit+')'));
    for (const s of series) {
      if (s.kind !== 'measured') {
        const coords = times.map((t,i)=>x(t)+','+y(s.values[i])).join(' ');
        items.push(svg('polyline',{points:coords,fill:'none',class:'mol-line mol-'+s.kind+'-line'}));
      }
      times.forEach((t,i) => {
        const radius = {reference:5.8,baseline:4.5,scenario:2.8,measured:4.7}[s.kind];
        const point=svg('circle',{cx:x(t),cy:y(s.values[i]),r:radius,class:'mol-dot mol-'+s.kind+'-dot'});
        const p = study.points[i];
        const note = s.kind === 'measured' && Number.isFinite(p.sd) ? ' · SD '+number(p.sd) : '';
        point.append(svg('title',{},s.name+' · '+number(t)+' '+timeUnit+(p.visit?' · '+p.visit:'')+' · '+number(s.values[i])+note));
        items.push(point);
      });
    }
    chart.replaceChildren(...items);
  }

  let geometry = null, yaw = 0, pitch = 0, drag = null;
  function renderBinding(binding) {
    const structure = binding.structure, docking = binding.docking;
    text('binding-title', binding.compound + ' · ' + binding.target);
    text('method', binding.method);
    text('binding-limit', binding.limitations);
    text('dock-note', docking.limitations);
    const replay = get('replay');
    replay.hidden = !experiment.replay_url;
    if (experiment.replay_url) replay.href = experiment.replay_url;
    text('replay-note', 'The viewer displays a saved local calculation. To repeat it after extracting the archive, use Python and '+docking.engine+' on your executable path.');
    text('replay-command',binding.replay_command || '');
    sources('binding-sources',binding.pdb_id + ' binding experiment',binding.sources);
    facts('structure-facts',[
      ['PDB entry',binding.pdb_id],['Protein chain',structure.chain],['Ligand',structure.ligand_id + ' · '+structure.residue],
      ['Resolution',number(structure.resolution_angstrom)+' Å'],['Docking engine',docking.engine],
      ['Docking score',number(docking.score_kcal_mol)+' kcal/mol'],['Pose RMSD',number(docking.rmsd_angstrom)+' Å']
    ]);
    const settings = el('dl');
    for (const [label,value] of Object.entries(docking.settings || {})) {
      settings.append(el('dt',label.replaceAll('_',' ')),el('dd',typeof value === 'object' ? JSON.stringify(value) : String(value)));
    }
    replace('settings',settings);
    const atoms = structure.atoms, observed = atoms.map(a=>a.xyz), predicted = docking.predicted_xyz;
    const pocket = (structure.pocket || []).map(p => ({
      ...p, distance:p.distance_angstrom ?? Math.min(...observed.map(x=>Math.hypot(...p.xyz.map((v,i)=>v-x[i]))))
    })).sort((a,b)=>a.distance-b.distance);
    // Orient the longest observed ligand axis across the viewport; both poses use this same frame.
    const vector = (a,b) => a.map((v,i)=>v-b[i]);
    const dot = (a,b) => a.reduce((total,v,i)=>total+v*b[i],0);
    const unit = v => v.map(x=>x/(Math.hypot(...v)||1));
    const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    const center = [0,1,2].map(i => observed.reduce((n,pos)=>n+pos[i],0)/observed.length);
    const offsets = observed.map(p=>vector(p,center));
    const longest = vectors => vectors.reduce((a,b)=>dot(a,a)>=dot(b,b) ? a : b);
    const axisX = unit(longest(offsets.flatMap((p,i)=>offsets.slice(i).map(q=>vector(p,q)))));
    const axisY = unit(longest(offsets.map(p=>vector(p,axisX.map(x=>x*dot(p,axisX))))));
    const axes = [axisX,axisY,cross(axisX,axisY)];
    const transform = p => axes.map(axis=>dot(vector(p,center),axis));
    geometry = {atoms,bonds:structure.bonds,observed:observed.map(transform),predicted:predicted.map(transform),
      pocket:pocket.map(res=>({...res,xyz:transform(res.xyz)}))};
    yaw = 0; pitch = 0;
    get('pose-mode').value = 'both';
    for (const [label,info] of [
      ['Docking score','The scoring function estimates binding favorability under the stated search conditions. The score has units of kcal/mol.'],
      ['Pose RMSD','Root-mean-square distance between corresponding ligand atoms in the docked and experimental poses, in ångströms. A smaller distance means closer agreement.']
    ]) {
      const term = [...get('structure-facts').querySelectorAll('dt')].find(dt => dt.textContent === label);
      if (term) appendTermHelp(term,label,info);
    }
    get('pocket').checked = true;
    replace('residues',courseFigures.table('Observed pocket · distance from each marker to the closest experimental ligand atom',
      ['Residue','Protein atom','Distance (Å)'],pocket.map(p=>[p.name,p.atom || '—',p.distance.toFixed(2)])));
    drawPose();
  }

  function drawPose() {
    if (!geometry) return;
    const chart = get('pose');
    const {atoms,bonds,observed,predicted,pocket} = geometry;
    const plotPocket = get('pocket').checked, mode = get('pose-mode').value;
    const all = [...observed,...predicted,...(plotPocket ? pocket.map(p=>p.xyz) : [])];
    const cosY=Math.cos(yaw), sinY=Math.sin(yaw), cosP=Math.cos(pitch), sinP=Math.sin(pitch);
    function rotate([x,y,z]) {
      const xr=x*cosY+z*sinY, zr=z*cosY-x*sinY;
      return [xr,y*cosP-zr*sinP,y*sinP+zr*cosP];
    }
    const extents = all.map(rotate);
    const bounds = [0,1].map(i=>[Math.min(...extents.map(p=>p[i])),Math.max(...extents.map(p=>p[i]))]);
    const [[left,right],[bottom,top]] = bounds;
    const scale = Math.min(390/Math.max(1,right-left),225/Math.max(1,top-bottom));
    function screen(p) {
      const [x,y,z]=rotate(p);
      return [225+scale*(x-(left+right)/2),137-scale*(y-(top+bottom)/2),z];
    }
    const nodes = [], labels = [];
    if (plotPocket) for (const [i,res] of pocket.entries()) {
      const [x,y,z] = screen(res.xyz);
      const mark = svg('circle',{cx:x,cy:y,r:3.8,class:'mol-pocket-dot'});
      mark.append(svg('title',{},res.name+' · '+res.distance.toFixed(2)+' Å from the experimental ligand'));
      nodes.push([z,mark]);
      if (i<3) labels.push(svg('text',{x:x+6,y:y-5,class:'mol-pocket-label'},res.name));
    }
    function addPose(positions, kind) {
      const screenAtoms = positions.map(screen);
      for (const [a,b] of bonds) {
        const p=screenAtoms[a], q=screenAtoms[b];
        nodes.push([(p[2]+q[2])/2,svg('line',{x1:p[0],y1:p[1],x2:q[0],y2:q[1],class:'mol-bond mol-'+kind+'-bond'})]);
      }
      for (const [i,p] of screenAtoms.entries()) {
        const atom=atoms[i];
        const mark=svg('circle',{cx:p[0],cy:p[1],r:atom.element==='C'?3.2:4.1,class:'mol-atom mol-'+kind+'-atom'});
        mark.append(svg('title',{},(kind==='observed'?'Experimental':'Docked')+' · '+atom.name+' ('+atom.element+')'));
        nodes.push([p[2]+.06,mark]);
      }
    }
    if (mode !== 'predicted') addPose(observed,'observed');
    if (mode !== 'observed') addPose(predicted,'predicted');
    const help = 'Use the arrow keys or drag to rotate. Pocket markers locate the nearest observed protein atom for each listed residue.';
    chart.setAttribute('aria-label',experiment?.binding?.compound+' · '+get('pose-mode').selectedOptions[0].text+'. '+help);
    nodes.sort((a,b)=>a[0]-b[0]);
    chart.replaceChildren(svg('desc',{},help),...nodes.map(item=>item[1]),...labels);
  }

  function queueCoupling(value) {
    if (!experiment || !Number.isFinite(value)) return;
    clearTimeout(timer);
    previewRequest?.abort();
    clearError();
    clearReport();
    coupling = value;
    setCouplingValue(value);
    text('state','Updating the model for the selected coupling…');
    timer = setTimeout(loadExperiment, 160);
  }

  async function saveReport() {
    if (!experiment || get('save').disabled || saving) return;
    saving = true;
    const epoch = reportEpoch;
    get('save').disabled = true;
    text('save-status','Preparing a source-inclusive report…');
    try {
      const data = await request('/api/molecular-report',{
        method:'POST',headers:{'Content-Type':'application/json','X-Run-Token':config.token},body:JSON.stringify(settings())
      });
      if (epoch !== reportEpoch) return;
      const links = [];
      for (const [format,label] of [['pdf','PDF'],['txt','TXT'],['md','Markdown'],['json','JSON']]) {
        const path = data.downloads?.[format];
        if (!path || !data.id) throw new Error('The report download links are incomplete.');
        const url = new URL(path,location.origin);
        if (url.origin !== location.origin || url.pathname !== '/api/download/'+data.id || url.searchParams.get('format') !== format) {
          throw new Error('The report source could not be verified.');
        }
        const link=el('a',label+' ↓');
        link.href=url.href;link.download='';link.className='download-button';
        link.setAttribute('aria-label','Download molecular report as '+label);
        links.push(link);
      }
      replace('downloads',...links);
      get('save').hidden = true;
      text('save-status','Report ready.');
    } catch (e) {
      if (epoch !== reportEpoch) return;
      text('save-status',e.message+' Prepare the report again to retry.');
    } finally {
      if (epoch === reportEpoch) {
        saving = false;
        get('save').disabled = false;
      }
    }
  }

  for (const [index,id] of views.entries()) {
    const tab = get(id+'-tab');
    tab.addEventListener('click',() => view(id));
    tab.addEventListener('keydown',event => {
      const next = {ArrowLeft:(index+2)%3,ArrowRight:(index+1)%3,Home:0,End:2}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      view(views[next],true);
    });
  }
  get('retry').addEventListener('click',() => retry?.());
  get('model').addEventListener('change',() => config.onModel?.(get('model').value));
  get('search').addEventListener('input',searchCatalog);
  get('search').addEventListener('keydown',e => {
    if (e.key === 'Escape') { clearSearch(); e.preventDefault(); }
    if (e.key === 'ArrowDown' && !get('matches').hidden) {
      get('matches').querySelector('button')?.focus();
      e.preventDefault();
    }
  });
  get('matches').addEventListener('keydown',e => {
    if (e.key === 'Escape') { clearSearch(); get('search').focus(); }
  });
  for (const field of ['compound','target']) get(field).addEventListener('change',() => {
    compoundId=get('compound').value;
    targetId=get('target').value;
    if (field === 'compound') targetPicker();
    studyId=''; coupling=0; outputKey=''; manual=null;
    experiment=null; get('work').hidden=true;
    loadExperiment();
  });
  get('input').addEventListener('change',() => manualEdits(true));
  get('input-value').addEventListener('input',() => manualEdits());
  get('apply').addEventListener('click',() => {
    if (get('apply').disabled) return;
    manual={input_key:get('input').value,input_value:get('input-value').valueAsNumber};
    get('apply').disabled=true;
    loadExperiment();
  });
  get('clear-input').addEventListener('click',() => {
    manual=null;
    loadExperiment();
  });
  get('study').addEventListener('change',() => {
    studyId=get('study').value;
    loadExperiment();
  });
  for (const field of ['output','time-output']) get(field).addEventListener('change',() => {
    outputKey = get(field).value;
    for (const id of ['output','time-output']) get(id).value=outputKey;
    renderOutput();
  });
  get('coupling').addEventListener('input',() => queueCoupling(Number(get('coupling').value)));
  get('zero').addEventListener('click',() => queueCoupling(0));
  get('save').addEventListener('click',saveReport);
  for (const id of ['pose-mode','pocket']) get(id).addEventListener('change',drawPose);
  get('left').addEventListener('click',()=>{yaw-=.25; drawPose();});
  get('right').addEventListener('click',()=>{yaw+=.25; drawPose();});
  get('reset').addEventListener('click',()=>{yaw=0; pitch=0; drawPose();});
  const pose = get('pose');
  pose.addEventListener('keydown',e => {
    const delta={ArrowLeft:[-.2,0],ArrowRight:[.2,0],ArrowUp:[0,.2],ArrowDown:[0,-.2]}[e.key];
    if (!delta) return;
    e.preventDefault(); yaw+=delta[0]; pitch+=delta[1]; drawPose();
  });
  pose.addEventListener('pointerdown',e => {
    if (!e.isPrimary || e.button!==0) return;
    drag={x:e.clientX,y:e.clientY,id:e.pointerId}; pose.setPointerCapture(e.pointerId);
  });
  pose.addEventListener('pointermove',e => {
    if (!drag || drag.id!==e.pointerId) return;
    yaw+=(e.clientX-drag.x)*.014; pitch-=(e.clientY-drag.y)*.014;
    drag.x=e.clientX;drag.y=e.clientY;drawPose();
  });
  pose.addEventListener('lostpointercapture',()=>{drag=null;});
  return {show};
})();
