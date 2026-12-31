import React from 'react'
import { ShieldAlert } from 'lucide-react'
import { Badge, Details, KeyValue, Metric, Note, Tag } from '../../components/ui'
import { BoundaryBlock, ErrorBlock, LoadingBlock } from '../../components/StateBlock'
import { fmtAnchor, isNum } from '../../lib/format'
import { actionTone } from '../../lib/tone'

const fmt = (value, digits = 3) => (isNum(value) ? value.toFixed(digits) : '—')
const signed = (value, digits = 3) => (isNum(value) ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}` : '—')

const ACTION_LABEL = { BUY: '买入', SELL: '卖出', HOLD: '观望 / 维持' }

/** Stage-5 M1 offline decision ticket — the primary conclusion of the analysis view. */
export default function M1Card({ resource }) {
  const { data, loading, error } = resource

  if (loading && !data) {
    return (
      <article className="card card-primary m1">
        <LoadingBlock rows={5} text="正在读取阶段 5 M1 离线决策票…" />
      </article>
    )
  }

  if (error) {
    // M1 only covers the 300-name HS300 research universe; a 404 is a declared
    // boundary, not a data error.
    const boundary = error.status === 404
    return (
      <article className="card card-primary m1">
        <header className="card-head">
          <div>
            <span className="kicker">阶段 5 · 主模型 M1</span>
            <h2>离线决策票</h2>
          </div>
          <Badge tone="warn" icon={ShieldAlert}>
            OFFLINE RESEARCH
          </Badge>
        </header>
        {boundary ? (
          <BoundaryBlock title="M1 不覆盖该股票">M1 快照只覆盖 2026 年沪深300的 300 只股票。</BoundaryBlock>
        ) : (
          <ErrorBlock error={error} />
        )}
      </article>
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
  const votes = [
    ['BUY', ticket.p_buy, ticket.n_buy, 'up'],
    ['HOLD', ticket.p_hold, ticket.n_hold, 'flat'],
    ['SELL', ticket.p_sell, ticket.n_sell, 'down'],
  ]
  const total = votes.reduce((sum, [, share]) => sum + (isNum(share) ? share : 0), 0) || 1

  return (
    <article className="card card-primary m1" data-ready="m1">
      <header className="card-head">
        <div>
          <span className="kicker">阶段 5 · 主模型 M1</span>
          <h2>离线决策票</h2>
        </div>
        <div className="card-head-side">
          <span className="card-time">快照 {fmtAnchor(ticket.anchor_ts)}</span>
          <Badge tone="warn" icon={ShieldAlert}>
            OFFLINE RESEARCH
          </Badge>
        </div>
      </header>

      <div className="m1-main">
        <div className={`m1-action ${actionTone(ticket.action)}`}>
          <span className="m1-action-label">最终动作</span>
          <strong className="m1-action-code">{ticket.action || '—'}</strong>
          <span className="m1-action-cn">{ACTION_LABEL[ticket.action] || ticket.action || '—'}</span>
          <span className="m1-action-weight">{weightText}</span>
        </div>

        <div className="m1-why">
          <div className="m1-why-row">
            <span className="m1-why-label">门控原因</span>
            <span className="mono m1-gate">{ticket.gate_reason || '—'}</span>
          </div>
          <div className="m1-why-row">
            <span className="m1-why-label">主要驱动</span>
            <div className="m1-drivers">
              {drivers.length ? (
                drivers.map(driver => (
                  <Tag key={driver.feature} tone={driver.direction === 'negative' ? 'down' : 'up'}>
                    {driver.feature} {driver.direction === 'negative' ? '−' : '+'}
                    {Number(driver.contribution).toFixed(2)}
                  </Tag>
                ))
              ) : (
                <span className="m1-none">—</span>
              )}
            </div>
          </div>
          <div className="m1-why-row">
            <span className="m1-why-label">角色票</span>
            <div className="votes">
              <div
                className="vote-bar"
                role="img"
                aria-label={`角色票：BUY ${ticket.n_buy ?? '—'}、HOLD ${ticket.n_hold ?? '—'}、SELL ${ticket.n_sell ?? '—'}`}
              >
                {votes.map(([name, share, , tone]) => (
                  <span key={name} className={`vote-seg ${tone}`} style={{ width: `${((isNum(share) ? share : 0) / total) * 100}%` }} />
                ))}
              </div>
              <div className="vote-legend">
                {votes.map(([name, share, count, tone]) => (
                  <span key={name} className={tone}>
                    <b>{name}</b> {count ?? '—'} 票 · {fmt(share)}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="m1-metrics">
        <Metric label="mu_swarm" value={signed(ticket.mu_swarm)} sub="多空净票：BUY − SELL" mono />
        <Metric label="H_norm" value={fmt(ticket.h_norm)} sub="意见分歧度" mono />
        <Metric label="Polar" value={fmt(ticket.polar)} sub="多空极化度" mono />
        <Metric label="有效角色" value={ticket.n_active ?? '—'} sub="共 36 角色" />
      </div>

      <Details summary="参数明细">
        <KeyValue
          items={[
            ['p_buy', fmt(ticket.p_buy)],
            ['p_hold', fmt(ticket.p_hold)],
            ['p_sell', fmt(ticket.p_sell)],
            ['止损', fmt(ticket.stop_loss_pct)],
            ['止盈', fmt(ticket.take_profit_pct)],
            ['KiT 来源', ticket.kit_source || '—'],
            ['时段', ticket.split || '—'],
            ['快照日期', meta.snapshot_date || '—'],
            ['快照 ID', ticket.snapshot_id || '—'],
          ]}
        />
      </Details>

      <Note tone="warn" icon={ShieldAlert}>
        {meta.disclaimer || '阶段5 M1 是离线研究结果，不是实时信号，也不是投资建议。'} 只覆盖 2026 年沪深300的{' '}
        {meta.n_stocks ?? 300} 只股票 · 最新可用研究快照 {meta.snapshot_date || '—'} · 非实时。
        {ticket.split ? ` 本票来自 ${ticket.split} 时段。` : ''}
      </Note>
    </article>
  )
}
