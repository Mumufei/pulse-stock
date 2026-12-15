import React, { useMemo } from 'react'
import { useEChart } from '../useEChart'
import { fmtMoney, fmtPct, isNum, toneClass } from '../format'

const BREAKDOWN = [
  ['super_large', '超大单'],
  ['large', '大单'],
  ['medium', '中单'],
  ['small', '小单'],
]

export default function MoneyFlowChart({ data, redUp }) {
  const upColor = redUp ? '#ff4d5f' : '#20c997'
  const downColor = redUp ? '#20c997' : '#ff4d5f'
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
        trigger: 'axis',
        confine: true,
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(148,163,184,.06)' } },
        backgroundColor: 'rgba(8,12,19,.96)',
        borderColor: 'rgba(148,163,184,.22)',
        padding: 0,
        textStyle: { color: '#dbe6f3', fontSize: 12 },
        extraCssText: 'border-radius:12px; box-shadow:0 18px 48px rgba(0,0,0,.45);',
        formatter: params => {
          const list = Array.isArray(params) ? params : [params]
          const index = list[0]?.dataIndex
          if (index === undefined || index === null) return ''
          const row = recent[index]
          const parts = [`<div class="chart-tip-head"><span>${row.time}</span><em class="${toneClass(row.main)}">${fmtMoney(row.main)}</em></div>`]
          const cells = [
            ['main', mainLabel, fmtMoney(row.main), toneClass(row.main)],
            ['main_ratio', '净占比', fmtPct(row.main_ratio), toneClass(row.main_ratio)],
          ]
          if (isNum(row.super_large)) cells.push(['super_large', '超大单', fmtMoney(row.super_large), toneClass(row.super_large)])
          if (isNum(row.large)) cells.push(['large', '大单', fmtMoney(row.large), toneClass(row.large)])
          const grid = cells.map(([, label, value, tone]) => `<div class="tip-cell"><span>${label}</span><b class="${tone}">${value}</b></div>`).join('')
          return `<div class="chart-tip">${parts.join('')}<div class="chart-tip-grid">${grid}</div></div>`
        },
      },
      grid: { left: 46, right: 40, top: 24, bottom: 28 },
      xAxis: {
        type: 'category',
        data: dates,
        axisLine: { lineStyle: { color: 'rgba(148,163,184,.14)' } },
        axisTick: { show: false },
        axisLabel: { color: '#6f7f94', fontSize: 9, interval: Math.max(0, Math.ceil(dates.length / 6) - 1) },
      },
      yAxis: [
        {
          type: 'value',
          position: 'left',
          splitNumber: 4,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: { color: '#77859a', fontSize: 9, formatter: value => `${Number(value).toFixed(1)}亿` },
          splitLine: { lineStyle: { color: 'rgba(148,163,184,.07)' } },
        },
        {
          type: 'value',
          position: 'right',
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: { color: '#77859a', fontSize: 9, formatter: value => `${Number(value).toFixed(0)}%` },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: mainLabel,
          type: 'bar',
          yAxisIndex: 0,
          data: values,
          barMaxWidth: 12,
          itemStyle: { color: params => (params.value >= 0 ? upColor : downColor), opacity: 0.82 },
        },
        {
          name: '净占比',
          type: 'line',
          yAxisIndex: 1,
          data: ratios,
          smooth: false,
          showSymbol: false,
          connectNulls: false,
          lineStyle: { width: 1.2, color: '#f7c948' },
          itemStyle: { color: '#f7c948' },
        },
      ],
    }
  }, [recent, upColor, downColor, mainLabel])

  const { containerRef } = useEChart(option)
  if (!data) return <div className="chart-empty">暂无资金流数据</div>
  if (data.available === false) return <div className="chart-empty">{data.reason || '当前标的没有资金流数据'}</div>
  if (!days.length) return <div className="chart-empty">暂无资金流数据</div>

  const breakdown = BREAKDOWN.map(([key, label]) => ({ key, label, value: latest?.[key] })).filter(item => isNum(item.value))
  const maxAbs = Math.max(1, ...breakdown.map(item => Math.abs(item.value)))
  const summary = data.summary || {}

  return (
    <div className="moneyflow-wrap">
      <div className="money-summary">
        <div><span>今日{mainLabel}</span><strong className={toneClass(summary.main_today)}>{fmtMoney(summary.main_today)}</strong></div>
        <div><span>5日累计</span><strong className={toneClass(summary.main_5d)}>{fmtMoney(summary.main_5d)}</strong></div>
        <div><span>10日累计</span><strong className={toneClass(summary.main_10d)}>{fmtMoney(summary.main_10d)}</strong></div>
        <div><span>5日净流入天数</span><strong>{isNum(summary.inflow_days_5d) ? `${summary.inflow_days_5d}/5` : '—'}</strong></div>
      </div>
      {breakdown.length > 0 && (
        <div className="flow-breakdown">
          <div className="flow-breakdown-title">最新交易日资金结构 <span>{latest?.time || ''}</span></div>
          {breakdown.map(item => {
            const side = item.value >= 0
            const width = (Math.abs(item.value) / maxAbs) * 50
            return (
              <div className="flow-row" key={item.key}>
                <span className="flow-label">{item.label}</span>
                <div className="flow-track">
                  <span className={`flow-fill ${side ? 'up' : 'down'}`} style={{ width: `${Math.max(1.5, width)}%`, [side ? 'left' : 'right']: '50%' }} />
                </div>
                <strong className={toneClass(item.value)}>{fmtMoney(item.value)}</strong>
              </div>
            )
          })}
        </div>
      )}
      <div ref={containerRef} className="echart flow-echart" />
      <p className="panel-note">
        {data.basis === 'sina_netamount'
          ? '当前为新浪备用口径：全单净流入；历史明细仅含全单与超大单，最新一日已补齐超大/大/中/小单。'
          : '柱：近20日资金净流入（亿元） · 线：净占比（%）；主力净流入 = 超大单 + 大单。'}
      </p>
    </div>
  )
}
