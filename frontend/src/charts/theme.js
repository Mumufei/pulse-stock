/* ECharts theme derived from the CSS design tokens (canvas cannot use var()). */
import { useEffect, useState } from 'react'

const FALLBACK = {
  up: '#ff4d5f',
  down: '#20c997',
  accent: '#4da3ff',
  text: '#8d9aae',
  textStrong: '#b9c4d4',
  axis: '#7a889e',
  grid: 'rgba(148,163,184,0.08)',
  border: 'rgba(148,163,184,0.16)',
  tooltipBg: 'rgba(10,14,21,0.97)',
  tooltipBorder: 'rgba(148,163,184,0.24)',
  font: 'sans-serif',
}

export function readChartTheme() {
  if (typeof window === 'undefined') return FALLBACK
  const style = getComputedStyle(document.documentElement)
  const read = (name, fallback) => style.getPropertyValue(name).trim() || fallback
  return {
    up: read('--up', FALLBACK.up),
    down: read('--down', FALLBACK.down),
    accent: read('--accent', FALLBACK.accent),
    text: read('--text-3', FALLBACK.text),
    textStrong: read('--text-2', FALLBACK.textStrong),
    axis: read('--text-4', FALLBACK.axis),
    grid: FALLBACK.grid,
    border: FALLBACK.border,
    tooltipBg: FALLBACK.tooltipBg,
    tooltipBorder: FALLBACK.tooltipBorder,
    font: read('--font-sans', FALLBACK.font),
  }
}

/** Re-reads the tokens whenever `dep` changes (e.g. the red/green preference). */
export function useChartTheme(dep) {
  const [theme, setTheme] = useState(readChartTheme)
  useEffect(() => {
    setTheme(readChartTheme())
  }, [dep])
  return theme
}

/* Indicator line colours — chosen to stay clear of the up/down hues. */
export const SERIES = {
  ma5: '#f7c948',
  ma10: '#60a5fa',
  ma20: '#c084fc',
  ma60: '#22d3ee',
  boll: 'rgba(148,163,184,0.62)',
  bollMid: 'rgba(148,163,184,0.38)',
  dif: '#f7c948',
  dea: '#60a5fa',
  rsi6: '#f7c948',
  rsi12: '#60a5fa',
  rsi24: '#c084fc',
  volumeMa: '#f59e0b',
  spike: '#f59e0b',
  gap: '#38bdf8',
}

export const COMPARE_COLORS = ['#4da3ff', '#f7c948', '#c084fc', '#22d3ee', '#f472b6', '#94a3b8']

export function tooltipBase(theme) {
  return {
    confine: true,
    backgroundColor: theme.tooltipBg,
    borderColor: theme.tooltipBorder,
    padding: 0,
    textStyle: { color: theme.textStrong, fontSize: 12, fontFamily: theme.font },
    extraCssText: 'border-radius:12px; box-shadow:0 16px 40px rgba(0,0,0,.5);',
  }
}

export function categoryAxis(theme, extra = {}) {
  return {
    type: 'category',
    axisLine: { lineStyle: { color: theme.border } },
    axisTick: { show: false },
    axisLabel: { color: theme.axis, fontSize: 11 },
    splitLine: { show: false },
    ...extra,
  }
}

export function valueAxis(theme, extra = {}) {
  return {
    type: 'value',
    axisLine: { show: false },
    axisTick: { show: false },
    axisLabel: { color: theme.axis, fontSize: 11 },
    splitLine: { lineStyle: { color: theme.grid } },
    ...extra,
  }
}
