import React from 'react'
import { Activity, AlertTriangle, CheckCircle2, ShieldCheck } from 'lucide-react'
import { Panel } from '../../components/Panel'
import { Tag } from '../../components/ui'
import { fmtAnchor, fmtPct, fmtPrice, fmtSigned, isNum } from '../../lib/format'
import { dirTone } from '../../lib/tone'

const fmt = (value, digits = 2) => (isNum(value) ? value.toFixed(digits) : '—')
const signed = (value, digits = 3) => (isNum(value) ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}` : '—')

export function TimeBoundaryCard({ meta, assertions, counts, daily }) {
  const checks = [
    ['published_at ≤ anchor', assertions.all_published_le_anchor],
    ['available_at ≤ anchor', assertions.all_available_le_anchor],
    ['K 线收盘 ≤ anchor', assertions.kline_all_closed_le_anchor],
  ]
  return (
    <Panel title="时间对齐与数据边界" kicker="只用决策时点之前已发布的信息" icon={ShieldCheck}>
      <ul className="checks">
        {checks.map(([label, ok]) => (
          <li key={label} className={ok ? 'is-ok' : 'is-bad'}>
            {ok ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
            <span>{label}</span>
            <b>{ok ? '通过' : '未通过'}</b>
          </li>
        ))}
      </ul>
      <dl className="facts">
        <div>
          <dt>情报筛选</dt>
          <dd>
            扫描库存 {counts.stored ?? 0} 条 → 时间可用 {counts.eligible_time ?? 0} 条 → 相关性过滤后{' '}
            {(counts.eligible_time ?? 0) - (counts.irrelevant ?? 0)} 条 → 跨源去重后 {counts.used ?? 0} 条
          </dd>
        </div>
        <div>
          <dt>排除</dt>
          <dd>
            晚于锚点 {counts.future_relative_to_anchor ?? 0} · 窗口外 {counts.outside_window ?? 0} · 时间缺失{' '}
            {counts.missing_published_at ?? 0} · 相关性不足 {counts.irrelevant ?? 0} · 跨源重复 {counts.deduped ?? 0}
          </dd>
        </div>
        <div>
          <dt>K 线</dt>
          <dd>
            30 分钟 {meta.anchor_bar_count ?? 0} 根，最后 {fmtAnchor(meta.kline_last_bar_ts)}；日线背景截至 {daily.as_of || '—'}
          </dd>
        </div>
      </dl>
    </Panel>
  )
}

export function MarketSnapshotCard({ anchorBar, intraday, indicators, dailyStats, dailyFeatures, signals }) {
  return (
    <Panel title={`场内盘面（截至 ${fmtAnchor(anchorBar.time)}）`} kicker="30 分钟锚点快照" icon={Activity}>
      <div className="quote-row">
        <strong className={dirTone(anchorBar.change_pct)}>{fmtPrice(anchorBar.close)}</strong>
        <span className={dirTone(anchorBar.change_pct)}>{fmtPct(anchorBar.change_pct)}</span>
        <span className="quote-row-ohlc">
          开 {fmtPrice(anchorBar.open)} · 高 {fmtPrice(anchorBar.high)} · 低 {fmtPrice(anchorBar.low)}
        </span>
      </div>
      <dl className="facts">
        <div>
          <dt>当日</dt>
          <dd>
            跳空 {fmtSigned(intraday.gap_pct, 2)}% · 相对昨收 {fmtSigned(intraday.morning_return_pct, 2)}% · 日内区间{' '}
            {fmt(intraday.day_range_pct, 2)}% · 量比 {fmt(anchorBar.volume_ratio, 2)}
          </dd>
        </div>
        <div>
          <dt>30 分钟指标</dt>
          <dd>
            MA5 {fmt(indicators.ma5)} · MA20 {fmt(indicators.ma20)} · MA60 {fmt(indicators.ma60)} · MACD DIF{' '}
            {fmt(indicators.dif, 4)} / DEA {fmt(indicators.dea, 4)} · RSI6 {fmt(indicators.rsi6)}
          </dd>
        </div>
        <div>
          <dt>日线背景</dt>
          <dd>
            20 日收益 {fmtSigned(dailyFeatures.return_20d_pct, 2)}% · 20 日年化波动{' '}
            {fmt(dailyFeatures.volatility_20d_annualized_pct, 2)}% · 上涨占比 {fmt(dailyFeatures.up_ratio_20d_pct, 1)}% · 60
            日最大回撤 {fmtSigned(dailyFeatures.max_drawdown_60d_pct, 2)}%
          </dd>
        </div>
        <div>
          <dt>盘面状态代理</dt>
          <dd>
            μ_ret {fmt(dailyStats.mu_ret, 6)} · σ_vol {fmt(dailyStats.sigma_vol, 6)} · P_up {fmt(dailyStats.p_up, 3)} · Z_in{' '}
            {signed(dailyStats.z_in)}（近 20 个交易日日线）
          </dd>
        </div>
      </dl>
      {signals.length > 0 && (
        <div className="chip-row">
          {signals.slice(0, 5).map(signal => (
            <Tag key={signal.indicator + signal.label}>{signal.label}</Tag>
          ))}
        </div>
      )}
    </Panel>
  )
}
