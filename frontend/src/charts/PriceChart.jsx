import React, { useEffect, useMemo, useState } from 'react'
import { useEChart } from '../useEChart'
import { fmtAmount, fmtPct, fmtPrice, fmtVolume, toneClass } from '../format'

const SERIES_COLORS = {
  ma5: '#f7c948',
  ma10: '#60a5fa',
  ma20: '#c084fc',
  ma60: '#22d3ee',
  boll: 'rgba(148,163,184,.6)',
  dif: '#f7c948',
  dea: '#60a5fa',
  rsi6: '#f7c948',
  rsi12: '#60a5fa',
  rsi24: '#c084fc',
}

const MARKER_LABEL = {
  limit_up: '涨停',
  limit_down: '跌停',
  volume_spike: '放量',
  big_move: '异动',
  gap_up: '高开',
  gap_down: '低开',
}

function pickMarkers(anomalies = [], points = []) {
  const pointByTime = new Map(points.map(point => [point.time, point]))
  const limits = anomalies.filter(item => item.type === 'limit_up' || item.type === 'limit_down')
  const volume = anomalies.filter(item => item.type === 'volume_spike').slice(-4)
  const moves = anomalies.filter(item => ['big_move', 'gap_up', 'gap_down'].includes(item.type)).slice(-4)
  const selected = [...limits, ...volume, ...moves]
    .filter(item => pointByTime.has(item.time))
    .slice(-14)

  return selected.map(item => {
    const point = pointByTime.get(item.time)
    const bullish = ['limit_up', 'gap_up', 'big_move'].includes(item.type) || (item.change_pct || 0) >= 0
    const isLimit = item.type === 'limit_up' || item.type === 'limit_down'
    const coordinatePrice = item.type === 'limit_down' || item.type === 'gap_down' ? point.low : point.high
    return {
      name: MARKER_LABEL[item.type] || '异动',
      value: MARKER_LABEL[item.type] || '异动',
      coord: [item.time, coordinatePrice],
      symbol: isLimit ? 'pin' : 'circle',
      symbolSize: isLimit ? 40 : 9,
      symbolOffset: isLimit ? [0, item.type === 'limit_down' ? 18 : -10] : [0, 0],
      itemStyle: {
        color: item.type === 'volume_spike' ? '#f59e0b' : item.type.startsWith('gap') ? '#38bdf8' : bullish ? '#ff4d5f' : '#20c997',
        borderColor: 'rgba(5,7,11,.85)',
        borderWidth: 1,
      },
      label: {
        show: true,
        color: '#fff',
        fontSize: isLimit ? 10 : 9,
        formatter: isLimit ? '{b}' : '',
        fontWeight: isLimit ? 600 : 400,
      },
    }
  })
}

export default function PriceChart({ data, redUp, focusTime }) {
  const [showMA, setShowMA] = useState(true)
  const [showBOLL, setShowBOLL] = useState(false)
  const upColor = redUp ? '#ff4d5f' : '#20c997'
  const downColor = redUp ? '#20c997' : '#ff4d5f'

  const option = useMemo(() => {
    if (!data?.points?.length) return null
    const points = data.points
    const times = points.map(point => point.time)
    const isMinute = data.period === '5m' || data.period === '15m' || data.period === '30m' || data.period === '60m'
    const labels = times.map(time => (isMinute ? String(time).slice(5, 16) : String(time).slice(5)))
    const anomalyByTime = new Map()
    for (const item of data.anomalies || []) {
      if (!anomalyByTime.has(item.time)) anomalyByTime.set(item.time, [])
      anomalyByTime.get(item.time).push(item.label)
    }
    const markers = pickMarkers(data.anomalies || [], points)
    const initialStart = points.length > 320 ? Math.max(0, 100 - (260 / points.length) * 100) : 0
    const rightAxis = {
      type: 'value',
      scale: true,
      position: 'right',
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: '#77859a', fontSize: 10 },
      splitLine: { lineStyle: { color: 'rgba(148,163,184,.07)' } },
    }
    const axisForGrid = gridIndex => ({ ...rightAxis, gridIndex })
    const axes = [0, 1, 2, 3].map(index => ({
      type: 'category',
      gridIndex: index,
      data: times,
      boundaryGap: true,
      axisLine: { lineStyle: { color: 'rgba(148,163,184,.14)' } },
      axisTick: { show: false },
      axisLabel: {
        show: index === 3,
        color: '#6f7f94',
        fontSize: 10,
        formatter: value => labels[times.indexOf(value)] || value,
      },
      splitLine: { show: false },
      axisPointer: { label: { formatter: ({ value }) => (isMinute ? String(value).slice(5, 16) : String(value).slice(5)) } },
    }))

    const series = [
      {
        name: 'K线',
        type: 'candlestick',
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: points.map(point => [point.open, point.close, point.low, point.high]),
        itemStyle: { color: upColor, color0: downColor, borderColor: upColor, borderColor0: downColor, borderWidth: 1 },
        markPoint: markers.length
          ? {
              data: markers,
              label: { show: true },
              emphasis: { disabled: true },
            }
          : undefined,
      },
      ...(showMA
        ? [
            ...[
              ['MA5', 'ma5'],
              ['MA10', 'ma10'],
              ['MA20', 'ma20'],
              ['MA60', 'ma60'],
            ].map(([name, key]) => ({
              name,
              type: 'line',
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: points.map(point => point[key]),
              smooth: false,
              showSymbol: false,
              silent: true,
              connectNulls: false,
              lineStyle: { width: 1, color: SERIES_COLORS[key] },
              itemStyle: { color: SERIES_COLORS[key] },
            })),
          ]
        : []),
      ...(showBOLL
        ? [
            {
              name: 'BOLL上轨',
              type: 'line',
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: points.map(point => point.boll_upper),
              showSymbol: false,
              silent: true,
              lineStyle: { width: 1, type: 'dashed', color: SERIES_COLORS.boll },
              itemStyle: { color: SERIES_COLORS.boll },
            },
            {
              name: 'BOLL中轨',
              type: 'line',
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: points.map(point => point.boll_mid),
              showSymbol: false,
              silent: true,
              lineStyle: { width: 1, color: 'rgba(148,163,184,.38)' },
              itemStyle: { color: 'rgba(148,163,184,.38)' },
            },
            {
              name: 'BOLL下轨',
              type: 'line',
              xAxisIndex: 0,
              yAxisIndex: 0,
              data: points.map(point => point.boll_lower),
              showSymbol: false,
              silent: true,
              lineStyle: { width: 1, type: 'dashed', color: SERIES_COLORS.boll },
              itemStyle: { color: SERIES_COLORS.boll },
            },
          ]
        : []),
      {
        name: '成交量',
        type: 'bar',
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: points.map(point => point.volume),
        barMaxWidth: 7,
        itemStyle: {
          color: params => {
            const point = points[params.dataIndex]
            return point.close >= point.open ? upColor : downColor
          },
          opacity: 0.72,
        },
      },
      {
        name: '量MA5',
        type: 'line',
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: points.map(point => point.volume_ma5),
        showSymbol: false,
        silent: true,
        connectNulls: false,
        lineStyle: { width: 1, color: '#f59e0b', opacity: 0.85 },
        itemStyle: { color: '#f59e0b' },
      },
      {
        name: 'MACD柱',
        type: 'bar',
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: points.map(point => point.macd),
        barMaxWidth: 7,
        itemStyle: {
          color: params => (params.value >= 0 ? upColor : downColor),
          opacity: 0.78,
        },
      },
      {
        name: 'DIF',
        type: 'line',
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: points.map(point => point.dif),
        showSymbol: false,
        silent: true,
        lineStyle: { width: 1, color: SERIES_COLORS.dif },
        itemStyle: { color: SERIES_COLORS.dif },
      },
      {
        name: 'DEA',
        type: 'line',
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: points.map(point => point.dea),
        showSymbol: false,
        silent: true,
        lineStyle: { width: 1, color: SERIES_COLORS.dea },
        itemStyle: { color: SERIES_COLORS.dea },
      },
      {
        name: 'RSI6',
        type: 'line',
        xAxisIndex: 3,
        yAxisIndex: 3,
        data: points.map(point => point.rsi6),
        showSymbol: false,
        silent: true,
        connectNulls: false,
        lineStyle: { width: 1.1, color: SERIES_COLORS.rsi6 },
        itemStyle: { color: SERIES_COLORS.rsi6 },
        markLine: {
          silent: true,
          symbol: 'none',
          label: { show: false },
          lineStyle: { type: 'dashed', width: 1, color: 'rgba(148,163,184,.22)' },
          data: [{ yAxis: 70 }, { yAxis: 30 }],
        },
      },
      {
        name: 'RSI12',
        type: 'line',
        xAxisIndex: 3,
        yAxisIndex: 3,
        data: points.map(point => point.rsi12),
        showSymbol: false,
        silent: true,
        connectNulls: false,
        lineStyle: { width: 1, color: SERIES_COLORS.rsi12 },
        itemStyle: { color: SERIES_COLORS.rsi12 },
      },
      {
        name: 'RSI24',
        type: 'line',
        xAxisIndex: 3,
        yAxisIndex: 3,
        data: points.map(point => point.rsi24),
        showSymbol: false,
        silent: true,
        connectNulls: false,
        lineStyle: { width: 1, color: SERIES_COLORS.rsi24 },
        itemStyle: { color: SERIES_COLORS.rsi24 },
      },
    ]

    return {
      backgroundColor: 'transparent',
      animationDuration: 260,
      title: [
        { text: '成交量', left: 10, top: '47.6%', textStyle: { color: '#6f7f94', fontSize: 11, fontWeight: 500 } },
        { text: 'MACD (12,26,9)', left: 10, top: '62.4%', textStyle: { color: '#6f7f94', fontSize: 11, fontWeight: 500 } },
        { text: 'RSI (6,12,24)', left: 10, top: '78.4%', textStyle: { color: '#6f7f94', fontSize: 11, fontWeight: 500 } },
      ],
      axisPointer: { link: [{ xAxisIndex: 'all' }], label: { backgroundColor: '#1f2937', borderColor: 'rgba(148,163,184,.2)' } },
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
          const candle = list.find(item => item.seriesType === 'candlestick')
          const index = candle?.dataIndex ?? list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const point = points[index]
          if (!point) return ''
          const tone = toneClass(point.change_pct)
          const anomalyLabels = anomalyByTime.get(point.time) || []
          const row = (label, value, className = '') => `<div class="tip-cell"><span>${label}</span><b class="${className}">${value}</b></div>`
          return `<div class="chart-tip">
            <div class="chart-tip-head"><span>${point.time}</span><em class="${tone}">${fmtPct(point.change_pct)}</em></div>
            ${anomalyLabels.length ? `<div class="tip-anomalies">${anomalyLabels.map(label => `<span>${label}</span>`).join('')}</div>` : ''}
            <div class="chart-tip-grid">
              ${row('开盘', fmtPrice(point.open))}
              ${row('最高', fmtPrice(point.high))}
              ${row('最低', fmtPrice(point.low))}
              ${row('收盘', fmtPrice(point.close), tone)}
              ${row('成交量', fmtVolume(point.volume))}
              ${row('成交额', fmtAmount(point.amount))}
              ${row('MA5', fmtPrice(point.ma5))}
              ${row('MA20', fmtPrice(point.ma20))}
              ${row('BOLL上轨', fmtPrice(point.boll_upper))}
              ${row('BOLL下轨', fmtPrice(point.boll_lower))}
              ${row('MACD', fmtPrice(point.macd, 3))}
              ${row('RSI6', fmtPrice(point.rsi6, 1))}
            </div>
          </div>`
        },
      },
      grid: [
        { left: 10, right: 62, top: 30, height: '41%' },
        { left: 10, right: 62, top: '51%', height: '11%' },
        { left: 10, right: 62, top: '66%', height: '13.5%' },
        { left: 10, right: 62, top: '82%', height: '10%' },
      ],
      xAxis: axes,
      yAxis: [
        axisForGrid(0),
        { ...axisForGrid(1), splitNumber: 2, splitLine: { show: false }, axisLabel: { color: '#77859a', fontSize: 9, formatter: value => { const abs = Math.abs(value); return abs >= 1e8 ? `${(value / 1e8).toFixed(1)}亿` : abs >= 1e4 ? `${(value / 1e4).toFixed(0)}万` : `${value}` } } },
        { ...axisForGrid(2), splitNumber: 2, splitLine: { show: false }, axisLabel: { color: '#77859a', fontSize: 9, formatter: value => Number(value).toFixed(2) } },
        { ...axisForGrid(3), min: 0, max: 100, interval: 50, splitNumber: 2, splitLine: { lineStyle: { color: 'rgba(148,163,184,.08)' } }, axisLabel: { color: '#77859a', fontSize: 9, formatter: value => `${value}` } },
      ],
      dataZoom: [
        { type: 'inside', xAxisIndex: [0, 1, 2, 3], start: initialStart, end: 100 },
        {
          type: 'slider',
          xAxisIndex: [0, 1, 2, 3],
          start: initialStart,
          end: 100,
          bottom: 8,
          height: 16,
          borderColor: 'transparent',
          backgroundColor: 'rgba(15,23,42,.7)',
          fillerColor: 'rgba(77,163,255,.18)',
          handleStyle: { color: '#4da3ff', borderColor: '#4da3ff' },
          moveHandleStyle: { color: 'rgba(77,163,255,.3)' },
          textStyle: { color: '#6f7f94', fontSize: 9 },
        },
      ],
      series,
    }
  }, [data, redUp, showMA, showBOLL, upColor, downColor])

  const { containerRef, chartRef } = useEChart(option)

  useEffect(() => {
    if (!focusTime || !data?.points?.length || !chartRef.current) return
    const index = data.points.findIndex(point => point.time === focusTime || point.time.startsWith(focusTime))
    if (index < 0) return
    chartRef.current.dispatchAction({
      type: 'dataZoom',
      startValue: Math.max(0, index - 20),
      endValue: Math.min(data.points.length - 1, index + 20),
    })
  }, [focusTime, data, chartRef])

  if (!data?.points?.length) return <div className="chart-empty">暂无 K 线数据</div>

  return (
    <div className="price-chart-wrap">
      <div className="chart-legend-row">
        <button className={`legend-chip ${showMA ? 'on' : ''}`} onClick={() => setShowMA(value => !value)}>
          <span className="legend-dot" style={{ background: SERIES_COLORS.ma5 }} />
          MA5/10/20/60
        </button>
        <button className={`legend-chip ${showBOLL ? 'on' : ''}`} onClick={() => setShowBOLL(value => !value)}>
          <span className="legend-dot" style={{ background: SERIES_COLORS.boll }} />
          BOLL(20,2)
        </button>
        <span className="legend-note">
          <i style={{ background: SERIES_COLORS.dif }} />DIF
          <i style={{ background: SERIES_COLORS.dea }} />DEA
          <span className="legend-sep" />
          <i style={{ background: SERIES_COLORS.rsi6 }} />RSI6
          <i style={{ background: SERIES_COLORS.rsi12 }} />RSI12
          <i style={{ background: SERIES_COLORS.rsi24 }} />RSI24
        </span>
      </div>
      <div ref={containerRef} className="echart price-echart" />
    </div>
  )
}
