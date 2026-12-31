/* Shared HTML builders for ECharts tooltips (styled in styles/charts.css). */

export const esc = value =>
  String(value).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch])

export const tipCell = (label, value, tone = '') =>
  `<div class="tip-cell"><span>${esc(label)}</span><b class="${tone}">${esc(value)}</b></div>`

export const tipHead = (left, right = '', tone = '') =>
  `<div class="chart-tip-head"><span>${esc(left)}</span>${right ? `<em class="${tone}">${esc(right)}</em>` : ''}</div>`

export const tipGrid = cells => `<div class="chart-tip-grid">${cells.join('')}</div>`

export const tipTags = tags => `<div class="tip-tags">${tags.map(tag => `<span>${esc(tag)}</span>`).join('')}</div>`

export const tipWrap = body => `<div class="chart-tip">${body}</div>`
