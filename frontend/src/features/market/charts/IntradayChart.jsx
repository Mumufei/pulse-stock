import React, { useMemo } from 'react'
import { useEChart } from '../../../hooks/useEChart'
import { SERIES, categoryAxis, tooltipBase, useChartTheme, valueAxis } from '../../../charts/theme'
import { tipCell, tipGrid, tipHead, tipWrap } from '../../../charts/tooltip'
import { fmtAmount, fmtPct, fmtPrice, fmtVolume, isNum } from '../../../lib/format'
import { dirTone } from '../../../lib/tone'
import { EmptyBlock } from '../../../components/StateBlock'
import { usePreferences } from '../../../context/PreferencesContext'

const volumeLabel = value => {
  const abs = Math.abs(value)
  if (abs >= 1e8) return `${(value / 1e8).toFixed(1)}亿`
  if (abs >= 1e4) return `${(value / 1e4).toFixed(0)}万`
  return `${value}`
}

export default function IntradayChart({ data }) {
  const { redUp } = usePreferences()
  const theme = useChartTheme(redUp)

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
    const pctMin = isNum(prevClose) ? (yMin / prevClose - 1) * 100 : undefined
    const pctMax = isNum(prevClose) ? (yMax / prevClose - 1) * 100 : undefined

    return {
      backgroundColor: 'transparent',
      animationDuration: 260,
      axisPointer: { link: [{ xAxisIndex: [0, 1] }] },
      tooltip: {
        ...tooltipBase(theme),
        trigger: 'axis',
        axisPointer: { type: 'cross', crossStyle: { color: 'rgba(148,163,184,.35)' } },
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const index = list.find(item => item.seriesType === 'line')?.dataIndex ?? list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const point = points[index]
          if (!point) return ''
          const tone = dirTone(point.change_pct)
          return tipWrap(
            tipHead(point.time, fmtPct(point.change_pct), tone) +
              tipGrid([
                tipCell('价格', fmtPrice(point.price), tone),
                tipCell('均价', fmtPrice(point.avg_price)),
                tipCell('成交量', fmtVolume(point.volume)),
                tipCell('成交额', fmtAmount(point.amount)),
              ]),
          )
        },
      },
      grid: [
        { left: 56, right: 64, top: 14, height: '68%' },
        { left: 56, right: 64, top: '79%', height: '13%' },
      ],
      xAxis: [0, 1].map(index =>
        categoryAxis(theme, {
          gridIndex: index,
          data: times,
          boundaryGap: true,
          axisLabel: {
            show: index === 1,
            color: theme.axis,
            fontSize: 11,
            interval: Math.max(0, Math.floor(times.length / 6) - 1),
            formatter: value => String(value).slice(11, 16),
          },
        }),
      ),
      yAxis: [
        valueAxis(theme, {
          gridIndex: 0,
          position: 'left',
          scale: true,
          min: yMin,
          max: yMax,
          splitNumber: 4,
          axisLabel: { color: theme.axis, fontSize: 11, formatter: value => Number(value).toFixed(2) },
        }),
        valueAxis(theme, {
          gridIndex: 0,
          position: 'right',
          scale: true,
          min: pctMin,
          max: pctMax,
          show: isNum(prevClose),
          splitNumber: 4,
          splitLine: { show: false },
          axisLabel: { color: theme.axis, fontSize: 11, formatter: value => `${value.toFixed(2)}%` },
        }),
        valueAxis(theme, {
          gridIndex: 1,
          position: 'left',
          scale: true,
          min: 0,
          splitNumber: 2,
          splitLine: { show: false },
          axisLabel: { color: theme.axis, fontSize: 11, formatter: volumeLabel },
        }),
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
          lineStyle: { width: 1.6, color: theme.accent },
          itemStyle: { color: theme.accent },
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
                label: { formatter: `昨收 ${fmtPrice(prevClose)}`, position: 'insideEndTop', color: theme.text, fontSize: 11 },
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
          lineStyle: { width: 1.2, color: SERIES.ma5 },
          itemStyle: { color: SERIES.ma5 },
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
              return point.price >= before ? theme.up : theme.down
            },
            opacity: 0.7,
          },
        },
      ],
    }
  }, [data, theme])

  const { containerRef } = useEChart(option)

  if (!data?.points?.length) return <EmptyBlock>暂无分时数据</EmptyBlock>

  return (
    <div className="chart">
      <div className="chart-legend" aria-hidden="true">
        <span><i style={{ background: theme.accent }} />价格</span>
        <span><i style={{ background: SERIES.ma5 }} />均价</span>
        <span className="chart-legend-muted"><i className="dashed" />昨收参考线</span>
        <span className="chart-legend-muted">柱状图为每分钟成交量</span>
      </div>
      <div ref={containerRef} className="echart echart-intraday" />
    </div>
  )
}
