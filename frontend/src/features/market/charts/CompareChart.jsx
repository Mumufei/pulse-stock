import React, { useMemo } from 'react'
import { useEChart } from '../../../hooks/useEChart'
import { COMPARE_COLORS, categoryAxis, tooltipBase, useChartTheme, valueAxis } from '../../../charts/theme'
import { esc, tipWrap } from '../../../charts/tooltip'
import { fmtNum, fmtPct } from '../../../lib/format'
import { EmptyBlock } from '../../../components/StateBlock'

export default function CompareChart({ data }) {
  const theme = useChartTheme()

  const option = useMemo(() => {
    if (!data?.series?.length || !data?.dates?.length) return null
    const labels = data.dates.map(date => String(date).slice(5))
    const series = data.series.map((item, index) => {
      const color = COMPARE_COLORS[index % COMPARE_COLORS.length]
      return {
        name: item.name,
        type: 'line',
        data: item.values,
        smooth: false,
        showSymbol: false,
        connectNulls: false,
        lineStyle: { width: item.is_primary ? 2.2 : 1.3, color },
        itemStyle: { color },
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
      }
    })
    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      tooltip: {
        ...tooltipBase(theme),
        trigger: 'axis',
        axisPointer: { type: 'line', lineStyle: { color: 'rgba(148,163,184,.28)', type: 'dashed' } },
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const rows = list
            .filter(item => item.value !== null && item.value !== undefined)
            .map(item => {
              const change = Number(item.value) - 100
              const tone = change > 0 ? 'up' : change < 0 ? 'down' : 'flat'
              return `<div class="compare-tip-row"><i style="background:${esc(item.color)}"></i><span>${esc(item.seriesName)}</span><b>${fmtNum(item.value, 2)}</b><em class="${tone}">${fmtPct(change)}</em></div>`
            })
            .join('')
          return tipWrap(
            `<div class="chart-tip-head"><span>${esc(list[0]?.axisValue || '')}</span><span class="tip-caption">起点 = 100</span></div><div class="compare-tip-list">${rows}</div>`,
          )
        },
      },
      grid: { left: 8, right: 48, top: 16, bottom: 26 },
      xAxis: categoryAxis(theme, {
        data: labels,
        boundaryGap: false,
        axisLabel: { color: theme.axis, fontSize: 11, interval: Math.max(0, Math.ceil(labels.length / 6) - 1) },
      }),
      yAxis: valueAxis(theme, {
        scale: true,
        position: 'right',
        axisLabel: { color: theme.axis, fontSize: 11, formatter: value => Number(value).toFixed(0) },
      }),
      series,
    }
  }, [data, theme])

  const { containerRef } = useEChart(option)

  if (!data?.series?.length) return <EmptyBlock>暂无对比数据</EmptyBlock>
  const primary = data.series.find(item => item.is_primary) || data.series[0]
  const benchmark = data.series.find(item => item.symbol === data.default_benchmark)

  return (
    <div className="compare">
      <div className="compare-summary">
        <span>
          {primary.name} 区间 <b className={primary.return_pct >= 0 ? 'up' : 'down'}>{fmtPct(primary.return_pct)}</b>
        </span>
        {benchmark && (
          <span>
            相对 {benchmark.name}{' '}
            <b className={data.excess_return_vs_default_pct >= 0 ? 'up' : 'down'}>
              {fmtPct(data.excess_return_vs_default_pct)}
            </b>
          </span>
        )}
      </div>
      <div className="chart-legend" aria-hidden="true">
        {data.series.map((item, index) => (
          <span key={item.symbol || item.name}>
            <i style={{ background: COMPARE_COLORS[index % COMPARE_COLORS.length] }} />
            {item.name}
          </span>
        ))}
      </div>
      <div ref={containerRef} className="echart echart-compare" />
      {!!data.warnings?.length && <p className="panel-foot warn">{data.warnings.join('；')}</p>}
    </div>
  )
}
