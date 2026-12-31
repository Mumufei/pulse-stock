import React from 'react'
import { fmtDateTime, fmtPct, fmtPrice } from '../../lib/format'
import { dirTone } from '../../lib/tone'

export default function TickerStrip({ resource, activeSymbol, onSelect }) {
  const { data, loading, error, reload } = resource
  const phase = data?.market_phase
  const phaseTone = phase?.is_trading ? 'live' : phase?.phase === '休市' ? 'closed' : 'after'

  return (
    <section className="ticker" aria-label="大盘指数">
      <div className="ticker-phase">
        <span className={`phase-dot ${phaseTone}`} />
        <b>{phase?.phase || '—'}</b>
        <span className="ticker-time">{phase?.server_time ? fmtDateTime(phase.server_time) : '上海时间'}</span>
      </div>
      <div className="ticker-list">
        {(data?.indices || []).map(index => (
          <button
            key={index.symbol}
            type="button"
            className={`ticker-item${activeSymbol === index.symbol ? ' is-active' : ''}`}
            onClick={() => onSelect(index.symbol)}
          >
            <span className="ticker-name">{index.name}</span>
            <strong>{fmtPrice(index.price)}</strong>
            <span className={dirTone(index.change_pct)}>{fmtPct(index.change_pct)}</span>
          </button>
        ))}
        {loading && !data && <span className="ticker-placeholder">正在读取指数行情…</span>}
        {error && !data && (
          <span className="ticker-placeholder">
            {error.message}
            <button type="button" onClick={reload}>
              重试
            </button>
          </span>
        )}
      </div>
    </section>
  )
}
