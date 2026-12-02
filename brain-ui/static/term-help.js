// Contact dan@danbroz.com to arrange sharing under a different license.
// SPDX-License-Identifier: GPL-3.0-only
'use strict';

const {appendTermHelp, hideTermHelp} = (() => {
  // One body-level bubble avoids clipping in panels and tables. Definitions stay text.
  const termTooltip = document.createElement('div');
  termTooltip.className = 'term-tooltip';
  termTooltip.id = 'term-definition-tooltip';
  termTooltip.setAttribute('role', 'tooltip');
  termTooltip.hidden = true;
  const termTooltipTitle = document.createElement('strong');
  termTooltipTitle.className = 'term-tooltip-title';
  const termTooltipBody = document.createElement('p');
  termTooltipBody.className = 'term-tooltip-body';
  termTooltip.append(termTooltipTitle, termTooltipBody);
  document.body.append(termTooltip);
  let activeTermHelp = null;
  let termHelpPinned = false;
  let termHelpHideTimer = null;

  function hideTermHelp() {
    clearTimeout(termHelpHideTimer);
    activeTermHelp?.removeAttribute('aria-describedby');
    activeTermHelp = null;
    termHelpPinned = false;
    termTooltip.hidden = true;
  }

  function positionTermHelp() {
    if (!activeTermHelp?.isConnected) { hideTermHelp(); return; }
    const anchor = activeTermHelp.getBoundingClientRect();
    const viewport = window.visualViewport;
    const leftEdge = viewport?.offsetLeft || 0;
    const topEdge = viewport?.offsetTop || 0;
    const viewportWidth = viewport?.width || window.innerWidth;
    const viewportHeight = viewport?.height || window.innerHeight;
    const margin = 12; const gap = 10;
    termTooltip.style.maxWidth = `${Math.max(0, viewportWidth - margin * 2)}px`;
    termTooltip.style.maxHeight = `${Math.max(0, viewportHeight - margin * 2)}px`;
    const bubble = termTooltip.getBoundingClientRect();
    const below = topEdge + viewportHeight - anchor.bottom - gap - margin;
    const above = anchor.top - topEdge - gap - margin;
    const placement = below >= bubble.height || below >= above ? 'below' : 'above';
    const left = Math.max(leftEdge + margin, Math.min(anchor.left + anchor.width / 2 - bubble.width / 2, leftEdge + viewportWidth - bubble.width - margin));
    const desiredTop = placement === 'below' ? anchor.bottom + gap : anchor.top - bubble.height - gap;
    const top = Math.max(topEdge + margin, Math.min(desiredTop, topEdge + viewportHeight - bubble.height - margin));
    termTooltip.style.left = `${left}px`;
    termTooltip.style.top = `${top}px`;
    termTooltip.style.setProperty('--term-arrow-left', `${Math.max(14, Math.min(anchor.left + anchor.width / 2 - left, bubble.width - 14))}px`);
    termTooltip.dataset.placement = placement;
  }

  function showTermHelp(button, term, definition) {
    clearTimeout(termHelpHideTimer);
    if (activeTermHelp !== button) {
      activeTermHelp?.removeAttribute('aria-describedby');
      termHelpPinned = false;
    }
    activeTermHelp = button;
    termTooltipTitle.textContent = term;
    termTooltipBody.textContent = definition;
    termTooltip.hidden = false;
    button.setAttribute('aria-describedby', termTooltip.id);
    positionTermHelp();
  }

  function scheduleTermHelpHide() {
    clearTimeout(termHelpHideTimer);
    if (termHelpPinned) return;
    termHelpHideTimer = setTimeout(() => {
      if (document.activeElement === activeTermHelp || termTooltip.matches(':hover')) return;
      hideTermHelp();
    }, 180);
  }

  function appendTermHelp(parent, term, definition) {
    if (typeof definition !== 'string' || !definition.trim()) return;
    const button = document.createElement('button');
    button.className = 'term-help';
    button.textContent = '?';
    button.type = 'button';
    button.setAttribute('aria-label', `Definition of ${term}`);
    button.addEventListener('mouseenter', () => showTermHelp(button, term, definition));
    button.addEventListener('mouseleave', scheduleTermHelpHide);
    button.addEventListener('focus', () => showTermHelp(button, term, definition));
    button.addEventListener('blur', () => { termHelpPinned = false; scheduleTermHelpHide(); });
    button.addEventListener('click', (event) => {
      event.stopPropagation();
      if (activeTermHelp === button && termHelpPinned) hideTermHelp();
      else { showTermHelp(button, term, definition); termHelpPinned = true; }
    });
    parent.append(button);
  }

  termTooltip.addEventListener('mouseenter', () => clearTimeout(termHelpHideTimer));
  termTooltip.addEventListener('mouseleave', scheduleTermHelpHide);
  document.addEventListener('click', (event) => {
    if (activeTermHelp && !activeTermHelp.contains(event.target) && !termTooltip.contains(event.target)) hideTermHelp();
  });
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && activeTermHelp) hideTermHelp(); });
  document.addEventListener('focusin', (event) => {
    if (activeTermHelp && event.target !== activeTermHelp && !termTooltip.contains(event.target)) hideTermHelp();
  });
  document.addEventListener('scroll', (event) => { if (event.target !== termTooltip) hideTermHelp(); }, true);
  window.addEventListener('resize', () => { if (activeTermHelp) positionTermHelp(); });
  window.visualViewport?.addEventListener('resize', () => { if (activeTermHelp) positionTermHelp(); });

  return {appendTermHelp, hideTermHelp};
})();
