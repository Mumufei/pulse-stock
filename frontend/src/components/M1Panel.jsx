import React, { useEffect, useState } from 'react'
import { BarChart3, ShieldAlert, Vote } from 'lucide-react'
import { api } from '../api'

const fmt = (value, digits = 3) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'

const signed = (value, digits = 3) =>
  typeof value === 'number' && Number.isFinite(value)
    ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}`
    : '—'

const actionTone = action => (action === 'BUY' ? 'bull' : action === 'SELL' ? 'bear' : 'neutral')

const actionLabel = action => {
  if (action === 'BUY') return '买入'
  if (action === 'SELL') return '卖出'
  if (action === 'HOLD') return '观望 / 维持'
  return action || '—'
}

export default function M1Panel({ symbol }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    if (!symbol) return undefined
    setLoading(true)
    setError('')
    api.m1(symbol)
      .then(result => {
        if (!cancelled) setData(result)
      })
      .catch(err => {
        if (!cancelled) {
          setData(null)
          setError(err.message || 'M1 离线结果加载失败')
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [symbol])

  if (loading && !data) {
    return (
      <section className="panel m1-panel">
        <span className="eyebrow">STAGE 5 · M1 OFFLINE DECISION</span>
        <p className="analysis-small">正在读取 Stage-5 M1 离线决策票…</p>
      </section>
    )
  }

  if (error) {
    // M1 only covers the 300-name HS300 research universe; a 404 is an
    // explicit boundary, not a Stage-4 data error.
    const boundary = /300只|不覆盖|不在/.test(error)
    return (
      <section className={`panel m1-panel ${boundary ? 'm1-panel-boundary' : 'm1-panel-error'}`}>
        <span className="eyebrow">STAGE 5 · M1 OFFLINE DECISION</span>
        <h2>{boundary ? 'M1 不覆盖该股票' : 'M1 离线结果暂时不可用'}</h2>
        <p className="analysis-small">
          {boundary ? 'M1 快照只覆盖 2026 年沪深300的300只股票。' : error}
        </p>
      </section>
    )
  }

  if (!data) return null
  const { meta = {}, ticket = {} } = data
  const drivers = Array.isArray(ticket.top_drivers) ? ticket.top_drivers : []
  const isHold = ticket.action === 'HOLD'
  const weightText =
    ticket.target_weight == null
      ? isHold
        ? '维持当前仓位（不是空仓）'
        : '目标仓位未给出'
      : `目标仓位 ${(ticket.target_weight * 100).toFixed(1)}%`

  return (
    <section className="panel m1-panel">
      <div className="m1-head">
        <div>
          <span className="eyebrow">STAGE 5 · M1 OFFLINE DECISION</span>
          <h2>
            阶段5 M1 离线决策
            <small>{ticket.anchor_ts ? String(ticket.anchor_ts).replace('T', ' ').slice(0, 16) : '—'}</small>
          </h2>
          <p className="analysis-small">
            M1 36角色等权规则Swarm · 最新可用研究快照 {meta.snapshot_date || '—'} · 非实时
          </p>
        </div>
        <span className="analysis-badge warn">
          <ShieldAlert size={14} /> OFFLINE RESEARCH
        </span>
      </div>

      <div className="m1-body">
        <div className={`m1-action ${actionTone(ticket.action)}`}>
          <span>FINAL ACTION</span>
          <strong>{ticket.action || '—'}</strong>
          <small>{actionLabel(ticket.action)}</small>
          <small>{weightText}</small>
        </div>

        <div className="m1-metrics">
          <div>
            <span>mu_swarm</span>
            <strong>{signed(ticket.mu_swarm)}</strong>
            <small>多空净票：BUY−SELL</small>
          </div>
          <div>
            <span>H_norm</span>
            <strong>{fmt(ticket.h_norm)}</strong>
            <small>意见分歧度</small>
          </div>
          <div>
            <span>Polar</span>
            <strong>{fmt(ticket.polar)}</strong>
            <small>多空极化度</small>
          </div>
          <div>
            <span>有效角色</span>
            <strong>{ticket.n_active ?? '—'}</strong>
            <small>36角色</small>
          </div>
        </div>
      </div>

      <div className="m1-detail-grid">
        <div>
          <span className="m1-label"><Vote size={14} /> 角色票</span>
          <p>
            BUY {ticket.n_buy ?? '—'} / HOLD {ticket.n_hold ?? '—'} / SELL {ticket.n_sell ?? '—'}
          </p>
          <p className="analysis-small">
            p_buy {fmt(ticket.p_buy)} · p_hold {fmt(ticket.p_hold)} · p_sell {fmt(ticket.p_sell)}
          </p>
        </div>
        <div>
          <span className="m1-label"><ShieldAlert size={14} /> 门控</span>
          <p>{ticket.gate_reason || '—'}</p>
          <p className="analysis-small">
            KiT来源 {ticket.kit_source || '—'} · 止损 {fmt(ticket.stop_loss_pct)} · 止盈 {fmt(ticket.take_profit_pct)}
          </p>
        </div>
        <div>
          <span className="m1-label"><BarChart3 size={14} /> 主要驱动</span>
          <p className="analysis-small">
            {drivers.length
              ? drivers.map(driver => `${driver.feature} ${driver.direction === 'negative' ? '−' : '+'}${Number(driver.contribution).toFixed(2)}`).join(' · ')
              : '—'}
          </p>
        </div>
      </div>

      <p className="analysis-note">
        {meta.disclaimer || '阶段5 M1 是离线研究结果，不是实时信号，也不是投资建议。'}
        {ticket.split ? ` 本票来自 ${ticket.split} 时段。` : ''}
      </p>
    </section>
  )
}
