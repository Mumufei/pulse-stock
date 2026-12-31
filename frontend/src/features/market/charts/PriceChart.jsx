import React, { useEffect, useMemo } from 'react'
import { useEChart } from '../../../hooks/useEChart'
import { SERIES, categoryAxis, tooltipBase, useChartTheme, valueAxis } from '../../../charts/theme'
import { tipCell, tipGrid, tipHead, tipTags, tipWrap } from '../../../charts/tooltip'
import { fmtAmount, fmtPct, fmtPrice, fmtVolume } from '../../../lib/format'
import { dirTone } from '../../../lib/tone'
import { EmptyBlock } from '../../../components/StateBlock'
import { usePreferences } from '../../../context/PreferencesContext'

const MARKER_LABEL = {
  limit_up: '涨停',
  limit_down: '跌停',
  volume_spike: '放量',
  big_move: '异动',
  gap_up: '高开',
  gap_down: '低开',
}
const MINUTE_PERIODS = ['1m', '5m', '15m', '30m', '60m']

function pickMarkers(anomalies, points, theme) {
  const pointByTime = new Map(points.map(point => [point.time, point]))
  const limits = anomalies.filter(item => item.type === 'limit_up' || item.type === 'limit_down')
  const volume = anomalies.filter(item => item.type === 'volume_spike').slice(-4)
  const moves = anomalies.filter(item => ['big_move', 'gap_up', 'gap_down'].includes(item.type)).slice(-4)
  const selected = [...limits, ...volume, ...moves].filter(item => pointByTime.has(item.time)).slice(-14)

  return selected.map(item => {
    const point = pointByTime.get(item.time)
    const bullish = ['limit_up', 'gap_up', 'big_move'].includes(item.type) || (item.change_pct || 0) >= 0
    const isLimit = item.type === 'limit_up' || item.type === 'limit_down'
    const coordinatePrice = item.type === 'limit_down' || item.type === 'gap_down' ? point.low : point.high
    const color =
      item.type === 'volume_spike' ? SERIES.spike : item.type.startsWith('gap') ? SERIES.gap : bullish ? theme.up : theme.down
    return {
      name: MARKER_LABEL[item.type] || '异动',
      value: MARKER_LABEL[item.type] || '异动',
      coord: [item.time, coordinatePrice],
      symbol: isLimit ? 'pin' : 'circle',
      symbolSize: isLimit ? 40 : 9,
      symbolOffset: isLimit ? [0, item.type === 'limit_down' ? 18 : -10] : [0, 0],
      itemStyle: { color, borderColor: 'rgba(5,7,11,.85)', borderWidth: 1 },
      label: {
        show: true,
        color: '#fff',
        fontSize: isLimit ? 11 : 10,
        formatter: isLimit ? '{b}' : '',
        fontWeight: isLimit ? 600 : 400,
      },
    }
  })
}

const volumeLabel = value => {
  const abs = Math.abs(value)
  if (abs >= 1e8) return `${(value / 1e8).toFixed(1)}亿`
  if (abs >= 1e4) return `${(value / 1e4).toFixed(0)}万`
  return `${value}`
}

export default function PriceChart({ data, focusTime, showMA = true, showBOLL = false }) {
  const { redUp } = usePreferences()
  const theme = useChartTheme(redUp)

  const option = useMemo(() => {
    if (!data?.points?.length) return null
    const points = data.points
    const times = points.map(point => point.time)
    const isMinute = MINUTE_PERIODS.includes(data.period)
    const labels = times.map(time => (isMinute ? String(time).slice(5, 16) : String(time).slice(5)))
    const anomalyByTime = new Map()
    for (const item of data.anomalies || []) {
      if (!anomalyByTime.has(item.time)) anomalyByTime.set(item.time, [])
      anomalyByTime.get(item.time).push(item.label)
    }
    const markers = pickMarkers(data.anomalies || [], points, theme)

    const axes = [0, 1, 2, 3].map(index =>
      categoryAxis(theme, {
        gridIndex: index,
        data: times,
        boundaryGap: true,
        axisLabel: {
          show: index === 3,
          color: theme.axis,
          fontSize: 11,
          formatter: value => labels[times.indexOf(value)] || value,
        },
        axisPointer: {
          label: { formatter: ({ value }) => (isMinute ? String(value).slice(5, 16) : String(value).slice(5)) },
        },
      }),
    )

    const line = (name, key, gridIndex, color, width = 1) => ({
      name,
      type: 'line',
      xAxisIndex: gridIndex,
      yAxisIndex: gridIndex,
      data: points.map(point => point[key]),
      smooth: false,
      showSymbol: false,
      silent: true,
      connectNulls: false,
      lineStyle: { width, color },
      itemStyle: { color },
    })

    const series = [
      {
        name: 'K线',
        type: 'candlestick',
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: points.map(point => [point.open, point.close, point.low, point.high]),
        itemStyle: {
          color: theme.up,
          color0: theme.down,
          borderColor: theme.up,
          borderColor0: theme.down,
          borderWidth: 1,
        },
        markPoint: markers.length
          ? { data: markers, label: { show: true }, emphasis: { disabled: true } }
          : undefined,
      },
      ...(showMA
        ? [
            ['MA5', 'ma5', SERIES.ma5],
            ['MA10', 'ma10', SERIES.ma10],
            ['MA20', 'ma20', SERIES.ma20],
            ['MA60', 'ma60', SERIES.ma60],
          ].map(([name, key, color]) => line(name, key, 0, color))
        : []),
      ...(showBOLL
        ? [
            { ...line('BOLL上轨', 'boll_upper', 0, SERIES.boll), lineStyle: { width: 1, type: 'dashed', color: SERIES.boll } },
            line('BOLL中轨', 'boll_mid', 0, SERIES.bollMid),
            { ...line('BOLL下轨', 'boll_lower', 0, SERIES.boll), lineStyle: { width: 1, type: 'dashed', color: SERIES.boll } },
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
            return point.close >= point.open ? theme.up : theme.down
          },
          opacity: 0.72,
        },
      },
      line('量MA5', 'volume_ma5', 1, SERIES.volumeMa),
      {
        name: 'MACD柱',
        type: 'bar',
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: points.map(point => point.macd),
        barMaxWidth: 7,
        itemStyle: { color: params => (params.value >= 0 ? theme.up : theme.down), opacity: 0.78 },
      },
      line('DIF', 'dif', 2, SERIES.dif),
      line('DEA', 'dea', 2, SERIES.dea),
      {
        ...line('RSI6', 'rsi6', 3, SERIES.rsi6, 1.1),
        markLine: {
          silent: true,
          symbol: 'none',
          label: { show: false },
          lineStyle: { type: 'dashed', width: 1, color: 'rgba(148,163,184,.22)' },
          data: [{ yAxis: 70 }, { yAxis: 30 }],
        },
      },
      line('RSI12', 'rsi12', 3, SERIES.rsi12),
      line('RSI24', 'rsi24', 3, SERIES.rsi24),
    ]

    const titleStyle = { color: theme.text, fontSize: 11, fontWeight: 500 }

    return {
      backgroundColor: 'transparent',
      animationDuration: 260,
      title: [
        { text: '成交量', left: 10, top: '47.6%', textStyle: titleStyle },
        { text: 'MACD (12,26,9)', left: 10, top: '62.4%', textStyle: titleStyle },
        { text: 'RSI (6,12,24)', left: 10, top: '78.4%', textStyle: titleStyle },
      ],
      axisPointer: {
        link: [{ xAxisIndex: 'all' }],
        label: { backgroundColor: '#1f2937', borderColor: theme.tooltipBorder },
      },
      tooltip: {
        ...tooltipBase(theme),
        trigger: 'axis',
        axisPointer: { type: 'cross', crossStyle: { color: 'rgba(148,163,184,.35)' } },
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const candle = list.find(item => item.seriesType === 'candlestick')
          const index = candle?.dataIndex ?? list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const point = points[index]
          if (!point) return ''
          const tone = dirTone(point.change_pct)
          const anomalyLabels = anomalyByTime.get(point.time) || []
          return tipWrap(
            tipHead(point.time, fmtPct(point.change_pct), tone) +
              (anomalyLabels.length ? tipTags(anomalyLabels) : '') +
              tipGrid([
                tipCell('开盘', fmtPrice(point.open)),
                tipCell('最高', fmtPrice(point.high)),
                tipCell('最低', fmtPrice(point.low)),
                tipCell('收盘', fmtPrice(point.close), tone),
                tipCell('成交量', fmtVolume(point.volume)),
                tipCell('成交额', fmtAmount(point.amount)),
                tipCell('MA5', fmtPrice(point.ma5)),
                tipCell('MA20', fmtPrice(point.ma20)),
                tipCell('BOLL上轨', fmtPrice(point.boll_upper)),
                tipCell('BOLL下轨', fmtPrice(point.boll_lower)),
                tipCell('MACD', fmtPrice(point.macd, 3)),
                tipCell('RSI6', fmtPrice(point.rsi6, 1)),
              ]),
          )
        },
      },
      grid: [
        { left: 10, right: 64, top: 30, height: '41%' },
        { left: 10, right: 64, top: '51%', height: '11%' },
        { left: 10, right: 64, top: '66%', height: '13.5%' },
        { left: 10, right: 64, top: '82%', height: '10%' },
      ],
      xAxis: axes,
      yAxis: [
        valueAxis(theme, { gridIndex: 0, scale: true, position: 'right' }),
        valueAxis(theme, {
          gridIndex: 1,
          position: 'right',
          splitNumber: 2,
          splitLine: { show: false },
          axisLabel: { color: theme.axis, fontSize: 11, formatter: volumeLabel },
        }),
        valueAxis(theme, {
          gridIndex: 2,
          position: 'right',
          splitNumber: 2,
          splitLine: { show: false },
          axisLabel: { color: theme.axis, fontSize: 11, formatter: value => Number(value).toFixed(2) },
        }),
        valueAxis(theme, {
          gridIndex: 3,
          position: 'right',
          min: 0,
          max: 100,
          interval: 50,
          splitNumber: 2,
          axisLabel: { color: theme.axis, fontSize: 11 },
        }),
      ],
      dataZoom: [
        { type: 'inside', xAxisIndex: [0, 1, 2, 3], start: 0, end: 100 },
        {
          type: 'slider',
          xAxisIndex: [0, 1, 2, 3],
          start: 0,
          end: 100,
          bottom: 8,
          height: 16,
          borderColor: 'transparent',
          backgroundColor: 'rgba(15,23,42,.7)',
          fillerColor: 'rgba(77,163,255,.18)',
          handleStyle: { color: theme.accent, borderColor: theme.accent },
          moveHandleStyle: { color: 'rgba(77,163,255,.3)' },
          textStyle: { color: theme.axis, fontSize: 11 },
        },
      ],
      series,
    }
  }, [data, theme, showMA, showBOLL])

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

  if (!data?.points?.length) return <EmptyBlock>暂无 K 线数据</EmptyBlock>

  return (
    <div className="chart">
      <div className="chart-legend" aria-hidden="true">
        {showMA && (
          <>
            <span><i style={{ background: SERIES.ma5 }} />MA5</span>
            <span><i style={{ background: SERIES.ma10 }} />MA10</span>
            <span><i style={{ background: SERIES.ma20 }} />MA20</span>
            <span><i style={{ background: SERIES.ma60 }} />MA60</span>
          </>
        )}
        {showBOLL && <span><i style={{ background: SERIES.boll }} />BOLL(20,2)</span>}
        <span className="chart-legend-sep" />
        <span><i style={{ background: SERIES.dif }} />DIF</span>
        <span><i style={{ background: SERIES.dea }} />DEA</span>
        <span className="chart-legend-sep" />
        <span><i style={{ background: SERIES.rsi6 }} />RSI6</span>
        <span><i style={{ background: SERIES.rsi12 }} />RSI12</span>
        <span><i style={{ background: SERIES.rsi24 }} />RSI24</span>
      </div>
      <div ref={containerRef} className="echart echart-price" />
    </div>
  )
}
