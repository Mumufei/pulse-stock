import React, { useMemo } from 'react'
import { useEChart } from '../useEChart'
import { fmtNum, fmtPct } from '../format'

const COLORS = ['#4da3ff', '#f7c948', '#c084fc', '#22d3ee', '#f472b6', '#94a3b8']

export default function CompareChart({ data }) {
  const option = useMemo(() => {
    if (!data?.series?.length || !data?.dates?.length) return null
    const labels = data.dates.map(date => String(date).slice(5))
    const series = data.series.map((item, index) => ({
      name: item.name,
      type: 'line',
      data: item.values,
      smooth: false,
      showSymbol: false,
      connectNulls: false,
      lineStyle: { width: item.is_primary ? 2.2 : 1.3, color: COLORS[index % COLORS.length] },
      itemStyle: { color: COLORS[index % COLORS.length] },
      ...(item.is_primary
        ? {
            markLine: {
              silent: true,
              symbol: 'none',
              label: { show: false },
              lineStyle: { type: 'dashed', width: 1, color: 'rgba(148,163,184,.25)' },
              data: [{ yAxis: 100 }],
            },
          }
        : {}),
    }))
    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      legend: {
        top: 0,
        left: 0,
        itemWidth: 12,
        itemHeight: 6,
        itemGap: 12,
        icon: 'roundRect',
        textStyle: { color: '#9fb0c4', fontSize: 10 },
        formatter: name => (name.length > 14 ? `${name.slice(0, 12)}…` : name),
      },
      tooltip: {
        trigger: 'axis',
        confine: true,
        axisPointer: { type: 'line', lineStyle: { color: 'rgba(148,163,184,.28)', type: 'dashed' } },
        backgroundColor: 'rgba(8,12,19,.96)',
        borderColor: 'rgba(148,163,184,.22)',
        padding: 0,
        textStyle: { color: '#dbe6f3', fontSize: 12 },
        extraCssText: 'border-radius:12px; box-shadow:0 18px 48px rgba(0,0,0,.45);',
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const rows = list
            .filter(item => item.value !== null && item.value !== undefined)
            .map(item => {
              const change = Number(item.value) - 100
              return `<div class="compare-tip-row"><i style="background:${item.color}"></i><span>${item.seriesName}</span><b>${fmtNum(item.value, 2)}</b><em class="${change > 0 ? 'up' : change < 0 ? 'down' : 'flat'}">${fmtPct(change)}</em></div>`
            })
            .join('')
          return `<div class="chart-tip"><div class="chart-tip-head"><span>${list[0]?.axisValue || ''}</span><span class="tip-caption">起点 = 100</span></div><div class="compare-tip-list">${rows}</div></div>`
        },
      },
      grid: { left: 8, right: 48, top: 38, bottom: 26 },
      xAxis: {
        type: 'category',
        data: labels,
        boundaryGap: false,
        axisLine: { lineStyle: { color: 'rgba(148,163,184,.14)' } },
        axisTick: { show: false },
        axisLabel: { color: '#6f7f94', fontSize: 9, interval: Math.max(0, Math.ceil(labels.length / 6) - 1) },
      },
      yAxis: {
        type: 'value',
        scale: true,
        position: 'right',
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#77859a', fontSize: 9, formatter: value => Number(value).toFixed(0) },
        splitLine: { lineStyle: { color: 'rgba(148,163,184,.07)' } },
      },
      series,
    }
  }, [data])

  const { containerRef } = useEChart(option)
  if (!data?.series?.length) return <div className="chart-empty">暂无对比数据</div>
  const primary = data.series.find(item => item.is_primary) || data.series[0]
  const benchmark = data.series.find(item => item.symbol === data.default_benchmark)
  return (
    <div className="compare-wrap">
      <div className="compare-summary">
        <span>{primary.name} 区间 <b className={primary.return_pct >= 0 ? 'up' : 'down'}>{fmtPct(primary.return_pct)}</b></span>
        {benchmark && (
          <span>相对 {benchmark.name} <b className={data.excess_return_vs_default_pct >= 0 ? 'up' : 'down'}>{fmtPct(data.excess_return_vs_default_pct)}</b></span>
        )}
      </div>
      <div ref={containerRef} className="echart compare-echart" />
      {!!data.warnings?.length && <p className="panel-note warn">{data.warnings.join('；')}</p>}
    </div>
  )
}
