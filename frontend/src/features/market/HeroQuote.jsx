import React from 'react'
import { ArrowDownRight, ArrowUpRight, Info } from 'lucide-react'
import { fmtAmount, fmtCap, fmtDateTime, fmtNum, fmtPct, fmtPrice, fmtRatio, fmtVolume, isNum } from '../../lib/format'
import { Details, KeyValue, Note, Tag } from '../../components/ui'
import { EmptyBlock, LoadingBlock } from '../../components/StateBlock'
import { looksLikeIndex } from './useMarketData'

const KEY_LABELS = ['今开', '最高', '最低', '昨收', '成交量', '成交额']

function buildMetrics(quote) {
  const common = [
    ['今开', fmtPrice(quote.open)],
    ['最高', fmtPrice(quote.high)],
    ['最低', fmtPrice(quote.low)],
    ['昨收', fmtPrice(quote.prev_close)],
    ['成交量', fmtVolume(quote.volume)],
    ['成交额', fmtAmount(quote.amount)],
  ]
  if (quote.is_index) {
    return [...common, ['振幅', fmtRatio(quote.amplitude)], ['数据更新', quote.trade_date || '—']]
  }
  return [
    ...common,
    ['换手率', fmtRatio(quote.turnover_rate)],
    ['量比', isNum(quote.volume_ratio) ? fmtNum(quote.volume_ratio, 2) : '—'],
    ['市盈率 TTM', isNum(quote.pe) ? fmtNum(quote.pe, 2) : '—'],
    ['市净率', isNum(quote.pb) ? fmtNum(quote.pb, 2) : '—'],
    ['总市值', fmtCap(quote.market_cap)],
    ['流通市值', fmtCap(quote.float_market_cap)],
    ['振幅', fmtRatio(quote.amplitude)],
    ['均价', fmtPrice(quote.avg_price)],
    ['涨停价', fmtPrice(quote.limit_up)],
    ['跌停价', fmtPrice(quote.limit_down)],
  ]
}

export default function HeroQuote({ symbol, quote, loading, profile }) {
  if (!quote) {
    return (
      <section className="hero">
        {loading ? <LoadingBlock rows={4} text="正在载入股票行情…" /> : <EmptyBlock>暂无行情数据</EmptyBlock>}
      </section>
    )
  }

  const isIndex = quote.is_index ?? looksLikeIndex(symbol)
  const changeTone = (quote.change_pct ?? 0) > 0 ? 'up' : (quote.change_pct ?? 0) < 0 ? 'down' : 'flat'
  const atLimitUp = !isIndex && isNum(quote.limit_up) && quote.price >= quote.limit_up - 0.01
  const atLimitDown = !isIndex && isNum(quote.limit_down) && quote.price <= quote.limit_down + 0.01
  const metrics = buildMetrics(quote)
  const keyMetrics = metrics.filter(([label]) => KEY_LABELS.includes(label))
  const moreMetrics = metrics.filter(([label]) => !KEY_LABELS.includes(label))
  const Arrow = changeTone === 'up' ? ArrowUpRight : changeTone === 'down' ? ArrowDownRight : null

  return (
    <section className="hero" data-ready="quote">
      <div className="hero-top">
        <div className="hero-id">
          <h1>{quote.name}</h1>
          <div className="hero-meta">
            <span className="mono">{quote.symbol}</span>
            <span>{quote.exchange_name || '—'}</span>
            {profile?.industry && <Tag>{profile.industry}</Tag>}
            <Tag tone={isIndex ? 'accent' : undefined}>{isIndex ? '指数' : 'A股'}</Tag>
            {atLimitUp && <Tag tone="up">涨停</Tag>}
            {atLimitDown && <Tag tone="down">跌停</Tag>}
            {quote.is_stale && <Tag tone="warn">缓存数据</Tag>}
          </div>
        </div>
        <div className={`hero-price ${changeTone}`}>
          <div className="hero-price-value">{fmtPrice(quote.price)}</div>
          <div className="hero-price-change">
            {Arrow && <Arrow size={18} />}
            <span>
              {quote.change >= 0 ? '+' : ''}
              {fmtPrice(quote.change)}（{fmtPct(quote.change_pct)}）
            </span>
          </div>
        </div>
      </div>

      <KeyValue items={keyMetrics} className="hero-metrics" />
      {moreMetrics.length > 0 && (
        <Details summary={`更多指标（${moreMetrics.length} 项）`} className="hero-more">
          <KeyValue items={moreMetrics} />
        </Details>
      )}

      <div className="hero-foot">
        <span className="hero-source">
          {quote.source || '实时行情'} · {fmtDateTime(quote.timestamp)}
          {quote.trade_date ? ` · 交易日 ${quote.trade_date}` : ''}
        </span>
        <Note icon={Info}>
          实时报价与历史 K 线均来自公开行情接口，指标由后端基于历史 OHLCV 计算，不使用未来数据。
        </Note>
      </div>
    </section>
  )
}
