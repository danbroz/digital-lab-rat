// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

// Shared by the landing-page and detailed time-course figures.
const courseFigures = (() => {
  const text = value => typeof value === 'string' && Boolean(value.trim());
  function element(tag,className,content) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (content !== undefined) el.textContent = content;
    return el;
  }
  function publicationURL(url) {
    if (!text(url)) return null;
    try {
      const link = new URL(url);
      return ['http:', 'https:'].includes(link.protocol) && !link.username && !link.password ? link.href : null;
    } catch { return null; }
  }

  function validateStudy(study, modelId) {
    const bad = () => { throw new Error('The published study has incomplete metadata or invalid observations.'); };
    const fields = ['id','title','phase','population','outcome','time_origin','time_unit','value_unit','citation','locator','limitations'];
    const canonical = modelId === 'HoardingDisorderModel.py.py' ? 'HoardingDisorderModel.py' : modelId;
    if (!study || !fields.every(field => text(study[field])) || !publicationURL(study.url) ||
        !Array.isArray(study.model_ids) || !study.model_ids.every(text) ||
        !study.model_ids.some(id => id === modelId || id === canonical) || !Array.isArray(study.points)) bad();
    if (study.windows !== undefined && (!Array.isArray(study.windows) || !study.windows.every(w =>
      w && text(w.label) && Number.isFinite(w.start) && w.start >= 0 && Number.isFinite(w.end) && w.end >= w.start))) bad();
    if (!study.points.length && !study.windows?.length) bad();
    if (!study.points.every((p,i) => p && Number.isFinite(p.time) && p.time >= 0 &&
        Number.isFinite(p.value) && (!i || study.points[i-1].time < p.time))) bad();
  }

  function citation(study) {
    const details = element('details','study-citation');
    const summary = element('summary','','?');
    summary.setAttribute('aria-label','Publication and source location for ' + study.title);
    const bubble = element('div', 'study-bubble');
    const link = element('a','',study.citation);
    link.href = publicationURL(study.url);
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    bubble.append(link,element('p','',study.locator));
    details.append(summary,bubble);
    details.addEventListener('keydown', event => {
      if (event.key === 'Escape' && details.open) {
        event.preventDefault();
        details.open = false;
        summary.focus();
      }
    });
    return details;
  }

  document.addEventListener('click', event => {
    for (const detail of document.querySelectorAll('.study-citation[open]')) {
      if (!detail.contains(event.target)) detail.open = false;
    }
  });

  function describe(items) {
    const dl = element('dl','study-description');
    for (const [label,value] of items) dl.append(element('dt','',label),element('dd','',value));
    return dl;
  }

  function countText(study) {
    const n = study.points.length, w = study.windows?.length || 0;
    return [n && n + (n === 1 ? ' observation' : ' observations'), w && w + (w === 1 ? ' reported interval' : ' reported intervals')].filter(Boolean).join(' · ');
  }

  function svg(tag, attributes, content) {
    const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [key,value] of Object.entries(attributes)) node.setAttribute(key,String(value));
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function intervalPlot(study, chart, xLabel, yLabel) {
    const windows = study.windows;
    const width = Math.max(200,Math.floor(chart.getBoundingClientRect().width));
    const left = 18, right = width-22, rowHeight = 34, bottom = windows.length*rowHeight+12;
    const latest = Math.max(...windows.map(w=>w.end));
    const x = value => latest ? left+(right-left)*value/latest : left;
    chart.setAttribute('viewBox','0 0 '+width+' '+(bottom+25));
    chart.setAttribute('aria-labelledby',chart.id+'-title '+chart.id+'-description');
    chart.replaceChildren(svg('title',{id:chart.id+'-title'},study.title+' · reported intervals'),
      svg('desc',{id:chart.id+'-description'},'Horizontal marks show the timing of each reported interval. Points show a single reported time. Exact start and end times are in the table.'));
    for (const [i,w] of windows.entries()) {
      const y = i*rowHeight + 25;
      const maxLabel = Math.floor((right-left)/6.3);
      const label = w.label.length > maxLabel ? w.label.slice(0,maxLabel-1)+'…' : w.label;
      const name = svg('text',{x:left,y:y-9},label);
      name.append(svg('title',{},w.label));
      chart.append(name,svg('line',{x1:left,x2:right,y1:y,y2:y,class:'time-grid'}));
      const mark = svg('g',{});
      mark.append(svg('title',{},w.label+' · '+w.start+'–'+w.end+' '+study.time_unit));
      if (w.start !== w.end) mark.append(svg('line',{x1:x(w.start),x2:x(w.end),y1:y,y2:y,stroke:'#236b53','stroke-width':3}));
      for (const time of new Set([w.start,w.end])) mark.append(svg('circle',{cx:x(time),cy:y,r:3.7,class:'study-point'}));
      chart.append(mark);
    }
    for (const tick of new Set([0,latest/2,latest])) chart.append(svg('text',{
      x:x(tick),y:bottom+12,'text-anchor':'middle'},String(Number(tick.toPrecision(5)))));
    xLabel.textContent = 'Time ('+study.time_unit+') · '+study.time_origin;
    yLabel.textContent = 'Reported time intervals';
  }

  function studyPlot(study, chart, xLabel, yLabel) {
    const points = study.points;
    chart.removeAttribute('hidden');
    xLabel.hidden = false;
    yLabel.hidden = false;
    if (!points.length) { intervalPlot(study,chart,xLabel,yLabel); return; }
    const width = Math.max(200,Math.floor(chart.getBoundingClientRect().width));
    const h = 178, left = 48, right = width - 20, top = 15, bottom = 147;
    const minX = points[0].time, maxX = points.at(-1).time;
    let minY = Infinity, maxY = -Infinity;
    for (const p of points) { minY = Math.min(minY,p.value); maxY = Math.max(maxY,p.value); }
    const pad = (maxY-minY)*.12 || Math.max(Math.abs(maxY)*.12,1);
    const percentage = study.value_unit.includes('%') && minY >= 0 && maxY <= 100;
    const low = percentage ? 0 : minY >= 0 ? Math.max(0,minY-pad) : minY-pad;
    const high = percentage ? 100 : maxY+pad;
    const x = t => minX === maxX ? (left+right)/2 : left+(t-minX)/(maxX-minX)*(right-left);
    const y = v => bottom-(v-low)/(high-low)*(bottom-top);
    chart.setAttribute('aria-labelledby',chart.id+'-title '+chart.id+'-description');
    chart.setAttribute('viewBox','0 0 ' + width + ' ' + h);
    chart.replaceChildren(svg('title',{id:chart.id+'-title'},study.outcome),svg('desc',{id:chart.id+'-description'},
      countText(study) + '. Time in ' + study.time_unit + '. Outcome in ' + study.value_unit + '. Exact values follow in the table.'));
    for (let i=0;i<4;i++) {
      const v = low+(high-low)*i/3;
      const label = Number(v.toPrecision(3)).toString();
      chart.append(svg('line',{x1:left,x2:right,y1:y(v),y2:y(v),class:'time-grid'}),
        svg('text',{x:left-6,y:y(v)+3,'text-anchor':'end'},label));
    }
    const ticks = width >= 490 ? 6 : 3;
    let lastLabel = -Infinity;
    for (const [i,p] of points.entries()) {
      const at = x(p.time);
      if (i===0 || i===points.length-1 || (at-lastLabel >= (right-left)/(ticks-1) && right-at >= 40)) {
        chart.append(svg('text',{x:at,y:bottom+18,'text-anchor':'middle'},String(p.time)));
        lastLabel = at;
      }
      const point = svg('circle',{cx:at,cy:y(p.value),r:4.5,class:'study-point'});
      point.append(svg('title',{},p.time + ' ' + study.time_unit + ' · ' + p.value + ' ' + study.value_unit));
      chart.append(point);
    }
    xLabel.textContent = 'Time (' + study.time_unit + ') · ' + study.time_origin;
    yLabel.textContent = 'Published outcome · ' + study.value_unit;
  }

  function table(caption,columns,rows) {
    const tbl = element('table','time-sample-table study-table');
    tbl.append(element('caption','',caption));
    const head = tbl.createTHead().insertRow();
    for (const name of columns) { const th = element('th','',name); th.scope='col'; head.append(th); }
    const body = tbl.createTBody();
    for (const values of rows) {
      const row = body.insertRow(), th = element('th','',String(values[0]));
      th.scope = 'row'; row.append(th);
      for (const val of values.slice(1)) row.insertCell().textContent = String(val);
    }
    return tbl;
  }

  function observations(study, container) {
    const tables = [];
    if (study.points.length) tables.push(table('Published observations',
      ['Time (' + study.time_unit + ')',study.outcome + ' (' + study.value_unit + ')'], study.points.map(p=>[p.time,p.value])));
    if (study.windows?.length) tables.push(table('Published time intervals',
      ['Interval','Start (' + study.time_unit + ')','End (' + study.time_unit + ')'],study.windows.map(w=>[w.label,w.start,w.end])));
    container.replaceChildren(...tables);
  }

  function projection(data, prefix) {
    const get = part => document.getElementById(prefix+part);
    const pairs = (section,key) => JSON.stringify([section,key]);
    const details = get(''), projection = data.study_projection;
    details.open = false;
    details.hidden = !projection?.series.length;
    if (details.hidden) return;
    get('-method').textContent = projection.method;
    get('-citation').replaceChildren(citation(data.study_course));
    const picker = get('-output');
    const indices = new Map(projection.series.map((s,i)=>[pairs(s.section_key,s.key),i]));
    picker.replaceChildren();
    for (const s of data.sections) {
      const group = element('optgroup');
      group.label = s.name;
      for (const row of s.rows) group.append(new Option(row.name, String(indices.get(pairs(s.key,row.key)))));
      if (group.children.length) picker.append(group);
    }
    const changed = projection.series.findIndex(s => s.values.some(v => v !== s.reference));
    picker.value = String(Math.max(0,changed));
    picker.onchange = renderProjection;
    renderProjection();

    function renderProjection() {
      const line = projection.series[Number(picker.value)];
      if (!line) return;
      const num = n => Number(n.toPrecision(6)).toString();
      const study = data.study_course;
      const rows = study.points.map((p,i) => {
        const value = line.values[i], delta = value-line.reference;
        return [p.time,num(line.reference),num(value),(delta > 0 ? '+' : '')+num(delta)];
      });
      get('-values').replaceChildren(table(picker.selectedOptions[0].textContent + ' · model units',
        ['Time (' + study.time_unit + ')','Fixed neurotypical reference','Study-weighted model','Difference'],rows));
    }
  }

  function schedule(chart, t, trace, day, name) {
    const width = Math.round(chart.getBoundingClientRect().width);
    if (width < 1) return;
    const inView = t.ramp_days < t.duration_days;
    const height = 216, left = 49, right = width - 15, top = inView ? 39 : 27, bottom = height - 36;
    const x = day => left + (right-left)*day/t.duration_days;
    let lo = Math.min(...trace.values,trace.reference), hi = Math.max(...trace.values,trace.reference);
    const nonnegative = lo >= 0;
    if (lo === hi) { const pad = Math.max(Math.abs(lo)*0.1,0.05); lo -= pad; hi += pad; }
    else { const pad = (hi-lo)*0.08; lo -= pad; hi += pad; }
    if (nonnegative) lo = Math.max(0,lo);
    const y = n => bottom - (n-lo)/(hi-lo)*(bottom-top);
    const index = t.days.indexOf(day);
    const parts = [
      svg('title',{id:chart.id+'-title'}, name + ' over ' + t.duration_days + ' simulated days'),
      svg('desc',{id:chart.id+'-desc'},'The solid curve joins scheduled model output samples. The dashed horizontal line is the fixed reference. The selected sample is day ' + day + '. ' +
        (inView ? 'The vertical transition marker shows inputs reaching the target on day ' + t.ramp_days + '. ' : '') + 'Full paired values follow in the sampled values table.'),
      svg('text',{x:left,y:13},'Model output')
    ];
    for (let i=0; i<=3; i++) {
      const n = lo + i*(hi-lo)/3;
      parts.push(svg('line',{x1:left,x2:right,y1:y(n),y2:y(n),class:'time-grid'}),
        svg('text',{x:left-5,y:y(n)+3,'text-anchor':'end'},String(Number(n.toPrecision(3)))));
    }
    for (const day of new Set([0,Math.round(t.duration_days/2),t.duration_days])) {
      parts.push(svg('text',{x:x(day),y:bottom+15,'text-anchor':'middle'},String(day)));
    }
    if (inView) {
      const targetX = x(t.ramp_days);
      const nearRight = targetX > right - 87;
      parts.push(svg('line',{x1:targetX,x2:targetX,y1:top-4,y2:bottom,class:'time-transition'}),
        svg('text',{x:targetX + (nearRight ? -3 : 3),y:top-6,'text-anchor':nearRight ? 'end' : 'start',
          class:'time-transition-label'}, 'Target day ' + t.ramp_days));
    }
    const points = t.days.map((day,i) => x(day) + ',' + y(trace.values[i])).join(' ');
    parts.push(svg('line',{x1:x(day),x2:x(day),y1:top,y2:bottom,class:'time-cursor'}),
      svg('polyline',{points,class:'time-scheduled'}),
      svg('line',{x1:left,x2:right,y1:y(trace.reference),y2:y(trace.reference),class:'time-reference'}),
      svg('circle',{cx:x(day),cy:y(trace.values[index]),r:4,class:'time-point'}),
      svg('text',{x:(left+right)/2,y:height-4,'text-anchor':'middle'},'Simulated day'));
    chart.setAttribute('aria-labelledby',chart.id+'-title '+chart.id+'-desc');
    chart.setAttribute('viewBox','0 0 ' + width + ' ' + height);
    chart.replaceChildren(...parts);
  }

  return {schedule,projection,studyPlot,validateStudy,citation,table,observations,describe,countText};
})();
