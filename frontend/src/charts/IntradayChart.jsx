import React, { useMemo } from 'react'
import { useEChart } from '../useEChart'
import { fmtAmount, fmtPct, fmtPrice, fmtVolume, isNum, toneClass } from '../format'

export default function IntradayChart({ data, redUp }) {
  const upColor = redUp ? '#ff4d5f' : '#20c997'
  const downColor = redUp ? '#20c997' : '#ff4d5f'

  const option = useMemo(() => {
    const points = data?.points || []
    if (!points.length) return null
    const times = points.map(point => point.time)
    const prevClose = data?.prev_close
    const prices = points.flatMap(point => [point.price, point.avg_price]).filter(isNum)
    const rawMin = Math.min(...prices, ...(isNum(prevClose) ? [prevClose] : []))
    const rawMax = Math.max(...prices, ...(isNum(prevClose) ? [prevClose] : []))
    const pad = Math.max((rawMax - rawMin) * 0.12, Math.abs(rawMax) * 0.002, 0.01)
    const yMin = rawMin - pad
    const yMax = rawMax + pad
    const pctMin = isNum(prevClose) ? ((yMin / prevClose - 1) * 100) : undefined
    const pctMax = isNum(prevClose) ? ((yMax / prevClose - 1) * 100) : undefined
    const base = { scale: true, position: 'right', axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#77859a', fontSize: 10 } }

    return {
      backgroundColor: 'transparent',
      animationDuration: 260,
      axisPointer: { link: [{ xAxisIndex: [0, 1] }] },
      tooltip: {
        trigger: 'axis',
        confine: true,
        axisPointer: { type: 'cross', crossStyle: { color: 'rgba(148,163,184,.35)' } },
        backgroundColor: 'rgba(8,12,19,.96)',
        borderColor: 'rgba(148,163,184,.22)',
        padding: 0,
        textStyle: { color: '#dbe6f3', fontSize: 12 },
        extraCssText: 'border-radius:12px; box-shadow:0 18px 48px rgba(0,0,0,.45);',
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const index = list.find(item => item.seriesType === 'line')?.dataIndex ?? list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const point = points[index]
          if (!point) return ''
          const tone = toneClass(point.change_pct)
          const row = (label, value, className = '') =>
            `<div class="tip-cell"><span>${label}</span><b class="${className}">${value}</b></div>`
          return `<div class="chart-tip">
            <div class="chart-tip-head"><span>${point.time}</span><em class="${tone}">${fmtPct(point.change_pct)}</em></div>
            <div class="chart-tip-grid">
              ${row('价格', fmtPrice(point.price), tone)}
              ${row('均价', fmtPrice(point.avg_price))}
              ${row('成交量', fmtVolume(point.volume))}
              ${row('成交额', fmtAmount(point.amount))}
            </div>
          </div>`
        },
      },
      grid: [
        { left: 56, right: 62, top: 14, height: '68%' },
        { left: 56, right: 62, top: '79%', height: '13%' },
      ],
      xAxis: [0, 1].map(index => ({
        type: 'category',
        gridIndex: index,
        data: times,
        boundaryGap: true,
        axisLine: { lineStyle: { color: 'rgba(148,163,184,.14)' } },
        axisTick: { show: false },
        axisLabel: {
          show: index === 1,
          color: '#6f7f94',
          fontSize: 10,
          interval: Math.max(0, Math.floor(times.length / 6) - 1),
          formatter: value => String(value).slice(11, 16),
        },
        splitLine: { show: false },
      })),
      yAxis: [
        { ...base, gridIndex: 0, position: 'left', min: yMin, max: yMax, splitNumber: 4, axisLabel: { color: '#77859a', fontSize: 10, formatter: value => Number(value).toFixed(2) }, splitLine: { lineStyle: { color: 'rgba(148,163,184,.07)' } } },
        { ...base, gridIndex: 0, position: 'right', min: pctMin, max: pctMax, show: isNum(prevClose), splitNumber: 4, axisLabel: { color: '#77859a', fontSize: 10, formatter: value => `${value.toFixed(2)}%` }, splitLine: { show: false } },
        { ...base, gridIndex: 1, scale: true, min: 0, splitNumber: 2, axisLabel: { color: '#77859a', fontSize: 9, formatter: value => { const abs = Math.abs(value); return abs >= 1e8 ? `${(value / 1e8).toFixed(1)}亿` : abs >= 1e4 ? `${(value / 1e4).toFixed(0)}万` : `${value}` } }, splitLine: { show: false } },
      ],
      series: [
        {
          name: '分时价格',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: points.map(point => point.price),
          smooth: false,
          showSymbol: false,
          lineStyle: { width: 1.6, color: '#4da3ff' },
          itemStyle: { color: '#4da3ff' },
          areaStyle: {
            color: {
              type: 'linear',
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: 'rgba(77,163,255,.28)' },
                { offset: 1, color: 'rgba(77,163,255,0)' },
              ],
            },
          },
          markLine: isNum(prevClose)
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { type: 'dashed', width: 1, color: 'rgba(148,163,184,.5)' },
                label: { formatter: `昨收 ${fmtPrice(prevClose)}`, position: 'insideEndTop', color: '#8b98a9', fontSize: 10 },
                data: [{ yAxis: prevClose }],
              }
            : undefined,
        },
        {
          name: '均价',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: points.map(point => point.avg_price),
          smooth: false,
          showSymbol: false,
          lineStyle: { width: 1.2, color: '#f7c948' },
          itemStyle: { color: '#f7c948' },
        },
        {
          name: '成交量',
          type: 'bar',
          xAxisIndex: 1,
          yAxisIndex: 2,
          data: points.map(point => point.volume),
          barMaxWidth: 4,
          itemStyle: {
            color: params => {
              const point = points[params.dataIndex]
              const before = points[params.dataIndex - 1]?.price ?? prevClose ?? point.price
              return point.price >= before ? upColor : downColor
            },
            opacity: 0.7,
          },
        },
      ],
    }
  }, [data, redUp, upColor, downColor])

  const { containerRef } = useEChart(option)
  if (!data?.points?.length) return <div className="chart-empty">暂无分时数据</div>

  return (
    <div className="price-chart-wrap">
      <div className="chart-legend-row">
        <span className="legend-note static"><i style={{ background: '#4da3ff' }} />价格</span>
        <span className="legend-note static"><i style={{ background: '#f7c948' }} />均价</span>
        <span className="legend-note static muted"><i className="dashed" />昨收参考线</span>
        <span className="legend-note static muted">柱状图为每分钟成交量</span>
      </div>
      <div ref={containerRef} className="echart intraday-echart" />
    </div>
  )
}
