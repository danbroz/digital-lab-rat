// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

function validReferenceCircuit(data) {
  const times = data?.time_ms;
  const normalized = value => Number.isFinite(value) && value >= 0 && value <= 1;
  return Array.isArray(times) && times.length > 1 &&
    times.every((value, i) => Number.isFinite(value) && (!i || value > times[i - 1])) &&
    Array.isArray(data.pulse_ms) && data.pulse_ms.length === 2 &&
    data.pulse_ms.every(Number.isFinite) && data.pulse_ms[0] < data.pulse_ms[1] &&
    ['reference', 'scenario'].every(profile => ['excitatory', 'inhibitory'].every(key => {
      const values = data[profile]?.[key];
      return Array.isArray(values) && values.length === times.length && values.every(normalized);
    })) && [...circuitInputGlossary.keys()].every(key => normalized(data.inputs?.[key]));
}

(() => {
  const panel = document.getElementById('circuit-panel');
  if (!panel) return;

  const populations = [
    { key: 'excitatory', label: 'Excitatory', definition: 'The population that receives the pulse. As its modeled activity rises, it stimulates both itself and the inhibitory population.' },
    { key: 'inhibitory', label: 'Inhibitory', definition: 'The population activated by excitation. As its modeled activity rises, it feeds back to suppress the excitatory population.' }
  ];
  const controls = [...circuitInputGlossary];
  let parameters = new Map();
  let circuit = null;
  let lastWidth = 0;

  panel.setAttribute('aria-labelledby', 'pulse-title');
  panel.innerHTML = `
    <div class="card-top"><h2 id="pulse-title">Cortical pulse response</h2><span class="pulse-stale" hidden>Run to update</span></div>
    <p class="card-caption">A brief stimulus drives an illustrative circuit with excitatory and inhibitory populations.</p>
    <p id="pulse-message" class="card-caption">Loading the reference response…</p>
    <div id="pulse-results" hidden>
      <div class="pulse-legend">
        <span id="pulse-excitatory"><i class="pulse-dot excitatory" aria-hidden="true"></i>Excitatory</span>
        <span id="pulse-inhibitory"><i class="pulse-dot inhibitory" aria-hidden="true"></i>Inhibitory</span>
        <span id="pulse-reference"><i class="pulse-line reference" aria-hidden="true"></i>Reference</span>
        <span id="pulse-scenario"><i class="pulse-line scenario" aria-hidden="true"></i>Scenario</span>
      </div>
      <div class="pulse-frame">
        <div class="pulse-axis-title">
          <span id="pulse-activity">Normalized activity</span>
          <span id="pulse-stimulus"><i aria-hidden="true"></i>Pulse</span>
        </div>
        <svg class="pulse-chart" role="img" aria-labelledby="pulse-chart-title pulse-chart-description"></svg>
      </div>
      <table class="pulse-peaks">
        <caption class="sr-only">Peak normalized activity and time of peak for each population</caption>
        <thead><tr><th scope="col" id="pulse-population">Population</th><th scope="col" id="pulse-reference-peak">Reference peak</th><th scope="col" id="pulse-scenario-peak">Scenario peak</th></tr></thead>
        <tbody></tbody>
      </table>
      <div class="pulse-inputs"><h3>Circuit inputs</h3><div class="pulse-chips"></div></div>
    </div>`;

  const message = panel.querySelector('#pulse-message');
  const results = panel.querySelector('#pulse-results');
  const svg = panel.querySelector('.pulse-chart');
  const frame = panel.querySelector('.pulse-frame');
  const rows = panel.querySelector('.pulse-peaks tbody');
  const chips = panel.querySelector('.pulse-chips');

  for (const {key, label, definition} of populations) {
    appendTermHelp(panel.querySelector('#pulse-' + key), label, definition);
  }
  const labels = [
    ['#pulse-title', 'Cortical pulse response', 'How two simulated populations change their activity when a brief stimulus is applied. The lines follow the equations of this illustrative local circuit.'],
    ['#pulse-reference', 'Reference', 'The dashed traces show the response calculated with the circuit inputs set to the shared reference profile.'],
    ['#pulse-scenario', 'Scenario', 'The solid traces show the response calculated with the circuit inputs from the most recent run. The lines overlap the reference wherever those responses match.'],
    ['#pulse-activity', 'Normalized activity', 'The activity of a simulated population on a unitless scale from 0 to 1. Higher values mean more activity in that population. The vertical axis adjusts to fit the displayed curves.'],
    ['#pulse-stimulus', 'Pulse', 'The shaded interval marks when an external stimulus drives the excitatory population. Both traces use the same stimulus timing. Chronic stress can change its strength in the scenario.'],
    ['#pulse-population', 'Population', 'A group of neurons represented by a single activity value at each point in simulated time. This circuit includes one excitatory group and one inhibitory group.'],
    ['#pulse-reference-peak', 'Reference peak', 'The highest sampled activity for this population using the reference inputs. The time in milliseconds is the first sample that reaches this value.'],
    ['#pulse-scenario-peak', 'Scenario peak', 'The highest sampled activity for this population using the inputs from the most recent run. The time in milliseconds is the first sample that reaches this value.']
  ];
  for (const [selector, term, definition] of labels) {
    appendTermHelp(panel.querySelector(selector), term, definition);
  }

  function svgElement(tag, attributes, text) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function drawChart() {
    if (!circuit) return;
    const width = Math.floor(svg.getBoundingClientRect().width);
    if (width < 100) return;
    lastWidth = width;
    const height = width < 420 ? 164 : 184;
    const left = 37;
    const right = width - 15;
    const top = 15;
    const bottom = height - 35;
    const times = circuit.time_ms;
    const start = times[0];
    const end = times[times.length - 1];
    const maximum = Math.max(...populations.flatMap(({key}) => ['reference', 'scenario'].map(
      profile => circuit[profile][key].reduce((peak, value) => Math.max(peak, value), 0)
    )));
    const ceiling = [0.1, 0.2, 0.4, 0.6, 0.8, 1].find(level => maximum <= level) ?? 1;
    const x = time => left + (time - start) / (end - start) * (right - left);
    const y = value => bottom - value / ceiling * (bottom - top);
    const elements = [];
    function add(tag, attrs, text) { elements.push(svgElement(tag, attrs, text)); }

    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const [onset, offset] = circuit.pulse_ms;
    add('title', {id: 'pulse-chart-title'}, 'Excitatory and inhibitory activity after a brief pulse');
    add('desc', {id: 'pulse-chart-description'},
      `Time runs from ${start} to ${end} milliseconds. The shaded pulse lasts from ${onset} to ${offset} milliseconds. The table gives peak activity for reference and scenario traces.`);
    add('rect', {class: 'pulse-window', x: x(onset), y: top, width: x(offset) - x(onset), height: bottom - top});
    add('text', {class: 'pulse-annotation', x: (x(onset) + x(offset)) / 2, y: 10, 'text-anchor': 'middle'}, 'Pulse');

    for (let i = 0; i <= 4; i++) {
      const value = ceiling * i / 4;
      const ordinate = y(value);
      add('line', {class: 'pulse-grid', x1: left, x2: right, y1: ordinate, y2: ordinate});
      const label = parseFloat(value.toFixed(3)).toString();
      add('text', {class: 'pulse-tick', x: left - 6, y: ordinate + 3, 'text-anchor': 'end'}, label);
    }
    const intervals = width < 420 ? 4 : 6;
    for (let i = 0; i <= intervals; i++) {
      const time = start + (end - start) * i / intervals;
      add('text', {class: 'pulse-tick', x: x(time), y: bottom + 14, 'text-anchor': 'middle'}, String(Math.round(time)));
    }
    add('text', {class: 'pulse-axis-label', x: (left + right) / 2, y: height - 2, 'text-anchor': 'middle'}, 'Time (ms)');

    for (const {key} of populations) {
      for (const profile of ['scenario', 'reference']) {
        const points = times.map((time, i) =>
          `${x(time).toFixed(2)},${y(circuit[profile][key][i]).toFixed(2)}`).join(' ');
        add('polyline', {class: `pulse-trace ${key} ${profile}`, points});
      }
    }
    svg.replaceChildren(...elements);
  }

  function peakCell(values) {
    const peak = values.reduce((highest, value) => Math.max(highest, value), 0);
    const time = circuit.time_ms[values.indexOf(peak)];
    const cell = document.createElement('td');
    const unit = document.createElement('small');
    unit.textContent = ` at ${time} ms`;
    cell.append(peak.toFixed(3), unit);
    return cell;
  }

  function render(data) {
    hideTermHelp();
    circuit = validReferenceCircuit(data) ? data : null;
    panel.hidden = false;
    results.hidden = !circuit;
    message.hidden = Boolean(circuit);
    if (!circuit) {
      message.textContent = 'Circuit traces are unavailable.';
      return;
    }
    const atReference = controls.every(([key]) => circuit.inputs[key] === circuit.reference_inputs?.[key]);
    const overlapping = populations.every(({key}) =>
      circuit.reference[key].every((value, index) => value === circuit.scenario[key][index]));
    if (atReference && overlapping) {
      message.textContent = 'The curves overlap because all three cortical pulse inputs are at their reference settings.';
      message.hidden = false;
    }
    rows.replaceChildren(...populations.map(({key, label, definition}) => {
      const row = document.createElement('tr');
      const heading = document.createElement('th');
      heading.scope = 'row';
      heading.textContent = label;
      appendTermHelp(heading, label, definition);
      row.append(heading, peakCell(circuit.reference[key]), peakCell(circuit.scenario[key]));
      return row;
    }));
    chips.replaceChildren(...controls.map(([key, {label}]) => {
      const group = document.createElement('span');
      group.className = 'pulse-input';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'pulse-finder';
      button.textContent = `${label} · ${circuit.inputs[key].toFixed(2)}`;
      button.setAttribute('aria-label', `Find ${label} in the parameter editor, current run value ${circuit.inputs[key].toFixed(2)}`);
      button.addEventListener('click', () => {
        window.dispatchEvent(new CustomEvent('reference-find-parameter', {detail: key}));
      });
      group.append(button);
      const parameter = parameters.get(key) || {key, name: label};
      appendTermHelp(group, parameter.name, circuitInputDefinition(parameter));
      return group;
    }));
    drawChart();
  }

  new ResizeObserver(() => {
    if (Math.floor(svg.getBoundingClientRect().width) !== lastWidth) drawChart();
  }).observe(frame);
  window.addEventListener('reference-circuit-parameters', event => {
    parameters = new Map(event.detail.map(parameter => [parameter.key, parameter]));
  });
  window.addEventListener('reference-circuit', event => render(event.detail));
  window.addEventListener('reference-circuit-stale', event => {
    panel.querySelector('.pulse-stale').hidden = !circuit || !event.detail;
  });
})();
