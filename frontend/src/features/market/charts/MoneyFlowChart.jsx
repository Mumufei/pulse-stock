import React, { useMemo } from 'react'
import { useEChart } from '../../../hooks/useEChart'
import { SERIES, categoryAxis, tooltipBase, useChartTheme, valueAxis } from '../../../charts/theme'
import { tipCell, tipGrid, tipHead, tipWrap } from '../../../charts/tooltip'
import { fmtMoney, fmtPct, isNum } from '../../../lib/format'
import { dirTone } from '../../../lib/tone'
import { EmptyBlock } from '../../../components/StateBlock'
import { usePreferences } from '../../../context/PreferencesContext'

const BREAKDOWN = [
  ['super_large', '超大单'],
  ['large', '大单'],
  ['medium', '中单'],
  ['small', '小单'],
]

export default function MoneyFlowChart({ data }) {
  const { redUp } = usePreferences()
  const theme = useChartTheme(redUp)
  const days = data?.days || []
  const recent = days.slice(-20)
  const latest = days[days.length - 1]
  const mainLabel = data?.main_label || '主力净流入'

  const option = useMemo(() => {
    if (!recent.length) return null
    const dates = recent.map(item => item.time.slice(5))
    const values = recent.map(item => (isNum(item.main) ? item.main / 1e8 : 0))
    const ratios = recent.map(item => (isNum(item.main_ratio) ? item.main_ratio : null))
    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      tooltip: {
        ...tooltipBase(theme),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(148,163,184,.06)' } },
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const index = list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const row = recent[index]
          const cells = [
            tipCell(mainLabel, fmtMoney(row.main), dirTone(row.main)),
            tipCell('净占比', fmtPct(row.main_ratio), dirTone(row.main_ratio)),
          ]
          if (isNum(row.super_large)) cells.push(tipCell('超大单', fmtMoney(row.super_large), dirTone(row.super_large)))
          if (isNum(row.large)) cells.push(tipCell('大单', fmtMoney(row.large), dirTone(row.large)))
          return tipWrap(tipHead(row.time, fmtMoney(row.main), dirTone(row.main)) + tipGrid(cells))
        },
      },
      grid: { left: 48, right: 44, top: 24, bottom: 28 },
      xAxis: categoryAxis(theme, {
        data: dates,
        axisLabel: { color: theme.axis, fontSize: 11, interval: Math.max(0, Math.ceil(dates.length / 6) - 1) },
      }),
      yAxis: [
        valueAxis(theme, {
          position: 'left',
          splitNumber: 4,
          axisLabel: { color: theme.axis, fontSize: 11, formatter: value => `${Number(value).toFixed(1)}亿` },
        }),
        valueAxis(theme, {
          position: 'right',
          splitLine: { show: false },
          axisLabel: { color: theme.axis, fontSize: 11, formatter: value => `${Number(value).toFixed(0)}%` },
        }),
      ],
      series: [
        {
          name: mainLabel,
          type: 'bar',
          yAxisIndex: 0,
          data: values,
          barMaxWidth: 12,
          itemStyle: { color: params => (params.value >= 0 ? theme.up : theme.down), opacity: 0.82 },
        },
        {
          name: '净占比',
          type: 'line',
          yAxisIndex: 1,
          data: ratios,
          smooth: false,
          showSymbol: false,
          connectNulls: false,
          lineStyle: { width: 1.2, color: SERIES.ma5 },
          itemStyle: { color: SERIES.ma5 },
        },
      ],
    }
  }, [recent, theme, mainLabel])

  const { containerRef } = useEChart(option)

  if (!data) return <EmptyBlock>暂无资金流数据</EmptyBlock>
  if (data.available === false) return <EmptyBlock>{data.reason || '当前标的没有资金流数据'}</EmptyBlock>
  if (!days.length) return <EmptyBlock>暂无资金流数据</EmptyBlock>

  const breakdown = BREAKDOWN.map(([key, label]) => ({ key, label, value: latest?.[key] })).filter(item => isNum(item.value))
  const maxAbs = Math.max(1, ...breakdown.map(item => Math.abs(item.value)))
  const summary = data.summary || {}

  return (
    <div className="flow">
      <div className="flow-summary">
        <div>
          <span>今日{mainLabel}</span>
          <strong className={dirTone(summary.main_today)}>{fmtMoney(summary.main_today)}</strong>
        </div>
        <div>
          <span>5 日累计</span>
          <strong className={dirTone(summary.main_5d)}>{fmtMoney(summary.main_5d)}</strong>
        </div>
        <div>
          <span>10 日累计</span>
          <strong className={dirTone(summary.main_10d)}>{fmtMoney(summary.main_10d)}</strong>
        </div>
        <div>
          <span>5 日净流入天数</span>
          <strong>{isNum(summary.inflow_days_5d) ? `${summary.inflow_days_5d}/5` : '—'}</strong>
        </div>
      </div>
      {breakdown.length > 0 && (
        <div className="flow-breakdown">
          <div className="flow-breakdown-title">
            最新交易日资金结构 <span>{latest?.time || ''}</span>
          </div>
          {breakdown.map(item => {
            const side = item.value >= 0
            const width = (Math.abs(item.value) / maxAbs) * 50
            return (
              <div className="flow-row" key={item.key}>
                <span className="flow-label">{item.label}</span>
                <div className="flow-track">
                  <span
                    className={`flow-fill ${side ? 'up' : 'down'}`}
                    style={{ width: `${Math.max(1.5, width)}%`, [side ? 'left' : 'right']: '50%' }}
                  />
                </div>
                <strong className={dirTone(item.value)}>{fmtMoney(item.value)}</strong>
              </div>
            )
          })}
        </div>
      )}
      <div ref={containerRef} className="echart echart-flow" />
      <p className="panel-foot">
        {data.basis === 'sina_netamount'
          ? '当前为新浪备用口径：全单净流入；历史明细仅含全单与超大单，最新一日已补齐超大/大/中/小单。'
          : '柱：近 20 日资金净流入（亿元） · 线：净占比（%）；主力净流入 = 超大单 + 大单。'}
      </p>
    </div>
  )
}
