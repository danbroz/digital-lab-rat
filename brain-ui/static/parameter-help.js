// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

// Keep the circuit mapping, searchable text and visible explanations in sync in both editors.
const circuitInputGlossary = new Map([
  ['chronic_stress_load', {label: 'Chronic stress', role: 'stimulus strength', effect: 'raising this setting strengthens the stimulus delivered to the excitatory population during the pulse.'}],
  ['neuronal_hyperexcitability_load', {label: 'Neuronal hyperexcitability', role: 'excitatory feedback', effect: 'raising this setting strengthens feedback from the excitatory population to itself.'}],
  ['glutamate_gaba_disruption', {label: 'Glutamate–GABA disruption', role: 'inhibitory feedback', effect: 'raising this setting weakens feedback from the inhibitory population to the excitatory population.'}]
]);

function circuitInputDefinition(parameter) {
  const entry = circuitInputGlossary.get(parameter.key);
  if (!entry) return '';
  return [parameter.definition, 'In this illustrative circuit, ' + entry.effect].filter(Boolean).join('\n\n');
}

function normalizeSearch(value) {
  return value.normalize('NFKD').toLowerCase().replace(/\p{M}/gu, '')
    .replace(/['’]/g, '').replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
}

function searchEntry(label, text) {
  return {label, text, normalized: ' ' + normalizeSearch(text)};
}

function parameterQuery(value) {
  const query = normalizeSearch(value);
  const words = query ? query.split(' ') : [];
  const matches = text => text.includes(query) ||
    (words.length > 1 && words.every(word => text.includes(' ' + word)));
  return {query, words, matches};
}

function parameterExcerpt(entry, search) {
  // Use the original text for display, including accents, punctuation and word order.
  const sentences = entry.text.split(/\n+|(?<=[.!?])\s+(?=[\p{Lu}])/u).filter(Boolean);
  const complete = sentences.find(sentence => search.matches(' ' + normalizeSearch(sentence)));
  const relevant = complete || sentences.filter(sentence =>
    search.words.some(word => normalizeSearch(sentence).includes(word))).join(' … ');
  const excerpt = document.createElement('span');
  excerpt.className = 'parameter-match';
  const label = document.createElement('span');
  label.className = 'parameter-match-source';
  label.textContent = entry.label;
  excerpt.append(label, ' ');
  let end = 0;
  for (const match of relevant.matchAll(/[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*/gu)) {
    if (!search.words.some(word => normalizeSearch(match[0]).includes(word))) continue;
    const mark = document.createElement('mark');
    mark.textContent = match[0];
    excerpt.append(relevant.slice(end, match.index), mark);
    end = match.index + match[0].length;
  }
  excerpt.append(relevant.slice(end));
  return excerpt;
}

function parameterImpact(parameter, count, reference) {
  const info = document.createElement('div');
  info.className = 'parameter-impact';
  const circuit = circuitInputGlossary.get(parameter.key);
  const role = circuit ? (reference ? 'Cortical pulse input' : 'Reference brain pulse input') + ' (' + circuit.role + ')' :
    (reference ? 'Cortical pulse unaffected' : '');
  info.textContent = 'Used by ' + count + (count === 1 ? ' model' : ' models') +
    (reference ? '' : ' in the current library') + (role ? ' · ' + role : '');
  return info;
}
