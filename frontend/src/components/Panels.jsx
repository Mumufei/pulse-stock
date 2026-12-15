import React, { useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Building2,
  Clock,
  Gauge,
  Globe2,
  Layers,
  MapPin,
  TrendingUp,
} from 'lucide-react'
import { fmtAmount, fmtCap, fmtMoney, fmtNum, fmtPct, fmtPrice, fmtRatio, fmtVolume, isNum, toneClass } from '../format'

function PanelHeader({ icon: Icon, title, eyebrow, extra }) {
  return (
    <header className="panel-header">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{Icon ? <Icon size={17} /> : null}{title}</h2>
      </div>
      {extra}
    </header>
  )
}

function LoadingBlock({ text = '正在加载…' }) {
  return <div className="panel-loading"><span className="loader-dot" />{text}</div>
}

function ErrorBlock({ error, onRetry }) {
  if (!error) return null
  return (
    <div className="panel-error">
      <AlertTriangle size={14} />
      <span>{error}</span>
      {onRetry && <button onClick={onRetry}>重试</button>}
    </div>
  )
}

export function TechnicalPanel({ analysis, loading, error, onRetry }) {
  const latest = analysis?.indicators?.latest
  const signals = analysis?.indicators?.signals || []
  const groups = latest
    ? [
        { title: '均线 MA', items: [['MA5', latest.ma5], ['MA10', latest.ma10], ['MA20', latest.ma20], ['MA60', latest.ma60]] },
        { title: '布林带 BOLL', items: [['上轨', latest.boll_upper], ['中轨', latest.boll_mid], ['下轨', latest.boll_lower]] },
        { title: 'MACD (12,26,9)', items: [['DIF', latest.dif], ['DEA', latest.dea], ['柱', latest.macd]] },
        { title: 'RSI', items: [['RSI6', latest.rsi6], ['RSI12', latest.rsi12], ['RSI24', latest.rsi24]] },
      ]
    : []

  return (
    <section className="panel side-panel">
      <PanelHeader
        icon={Gauge}
        eyebrow="TECHNICAL SNAPSHOT"
        title="技术指标"
        extra={analysis?.indicators?.as_of ? <span className="panel-badge">{analysis.indicators.as_of}</span> : null}
      />
      {loading && !analysis ? <LoadingBlock /> : null}
      <ErrorBlock error={error} onRetry={onRetry} />
      {analysis && (
        <>
          <div className="indicator-groups">
            {groups.map(group => (
              <div className="indicator-group" key={group.title}>
                <span className="indicator-title">{group.title}</span>
                <div className="indicator-values">
                  {group.items.map(([label, value]) => (
                    <div key={label}>
                      <span>{label}</span>
                      <strong>{fmtPrice(value, label.startsWith('RSI') ? 1 : 3)}</strong>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
          <div className="signal-list">
            {signals.map((signal, index) => (
              <div className={`signal-row tone-${signal.tone}`} key={`${signal.indicator}-${signal.label}-${index}`}>
                <span className="signal-dot" />
                <div>
                  <strong>{signal.label}</strong>
                  <small>{signal.indicator} · {signal.detail}</small>
                </div>
              </div>
            ))}
          </div>
          <p className="panel-note">基于日线（近 6 个月）计算；MACD 柱按通达信口径 2 × (DIF − DEA)。</p>
        </>
      )}
      {!analysis && !loading && !error && <div className="panel-empty">暂无指标数据</div>}
    </section>
  )
}

export function FeaturePanel({ analysis, loading, error }) {
  const features = analysis?.features
  const returnRows = features
    ? [
        ['近 1 日', features.return_1d_pct],
        ['近 5 日', features.return_5d_pct],
        ['近 20 日', features.return_20d_pct],
        ['近 60 日', features.return_60d_pct],
      ]
    : []
  const quantiles = features
    ? [features.price_q05, features.price_q25, features.price_median, features.price_q75, features.price_q95]
    : []
  const hasQuantiles = quantiles.every(isNum) && quantiles[4] > quantiles[0]

  return (
    <section className="panel side-panel">
      <PanelHeader
        icon={BarChart3}
        eyebrow="QUANT FEATURES · STEP 3 ALIGNED"
        title="盘面量化特征"
        extra={features ? <span className="panel-badge">近 {features.bars} 根日线</span> : null}
      />
      {loading && !analysis ? <LoadingBlock /> : null}
      <ErrorBlock error={error} />
      {features && (
        <>
          <div className="feature-returns">
            {returnRows.map(([label, value]) => (
              <div key={label}>
                <span>{label}</span>
                <strong className={toneClass(value)}>{fmtPct(value)}</strong>
              </div>
            ))}
          </div>
          <div className="feature-grid">
            <div><span>20 日年化波动</span><strong>{fmtRatio(features.volatility_20d_annualized_pct)}</strong></div>
            <div><span>20 日上涨占比</span><strong>{fmtRatio(features.up_ratio_20d_pct)}</strong></div>
            <div><span>60 日最大回撤</span><strong className={toneClass(features.max_drawdown_60d_pct)}>{fmtPct(features.max_drawdown_60d_pct)}</strong></div>
            <div><span>5 日均换手率</span><strong>{fmtRatio(features.avg_turnover_5d_pct)}</strong></div>
          </div>
          {hasQuantiles && (
            <div className="quantile-box">
              <div className="quantile-head">
                <span>近 {features.price_window} 日价格分布</span>
                <span>q05–q95</span>
              </div>
              <div className="quantile-track">
                <span className="quantile-fill" style={{ left: '0%', width: '100%' }} />
                <span className="quantile-whisker" style={{ left: `${((quantiles[1] - quantiles[0]) / (quantiles[4] - quantiles[0])) * 100}%`, width: `${((quantiles[3] - quantiles[1]) / (quantiles[4] - quantiles[0])) * 100}%` }} />
                <span className="quantile-median" style={{ left: `${((quantiles[2] - quantiles[0]) / (quantiles[4] - quantiles[0])) * 100}%` }} />
              </div>
              <div className="quantile-labels">
                <span>{fmtPrice(quantiles[0])}</span>
                <span>中位 {fmtPrice(quantiles[2])}</span>
                <span>{fmtPrice(quantiles[4])}</span>
              </div>
            </div>
          )}
          <p className="panel-note">收益、波动、上涨占比、价格范围为历史统计特征，用于后续与场外文本对齐融合，不是未来预测。</p>
        </>
      )}
      {!features && !loading && !error && <div className="panel-empty">暂无量化特征</div>}
    </section>
  )
}

function anomalyIcon(type) {
  if (type === 'limit_up') return <ArrowUpRight size={14} />
  if (type === 'limit_down') return <ArrowDownRight size={14} />
  if (type === 'volume_spike') return <BarChart3 size={14} />
  return <AlertTriangle size={14} />
}

export function AnomalyPanel({ analysis, loading, error, onSelect }) {
  const anomalies = [...(analysis?.anomalies || [])].reverse()
  const counts = anomalies.reduce((acc, item) => {
    const key = item.type.startsWith('gap') ? 'gap' : item.type === 'big_move' ? 'big_move' : item.type === 'volume_spike' ? 'volume_spike' : item.type
    acc[key] = (acc[key] || 0) + 1
    return acc
  }, {})

  return (
    <section className="panel">
      <PanelHeader
        icon={Activity}
        eyebrow="ANOMALY MARKERS"
        title="异动与涨跌停标记"
        extra={<span className="panel-badge">{anomalies.length} 条信号</span>}
      />
      {loading && !analysis ? <LoadingBlock /> : null}
      <ErrorBlock error={error} />
      {analysis && (
        <>
          <div className="anomaly-legend">
            <span className="legend-pill limit">涨停/跌停 <b>{counts.limit_up || 0}/{counts.limit_down || 0}</b></span>
            <span className="legend-pill volume">异常放量 <b>{counts.volume_spike || 0}</b></span>
            <span className="legend-pill gap">跳空 <b>{counts.gap || 0}</b></span>
            <span className="legend-pill move">大幅波动 <b>{counts.big_move || 0}</b></span>
          </div>
          {anomalies.length ? (
            <div className="anomaly-list">
              {anomalies.slice(0, 40).map((item, index) => (
                <button
                  key={`${item.time}-${item.type}-${index}`}
                  className={`anomaly-item anomaly-${item.type}`}
                  onClick={() => onSelect?.(item.time)}
                  title="点击在 K 线图上定位该交易日"
                >
                  <span className="anomaly-icon">{anomalyIcon(item.type)}</span>
                  <span className="anomaly-main">
                    <strong>{item.label}</strong>
                    <small>{item.time} · 收盘 {fmtPrice(item.close)} · 涨跌 {fmtPct(item.change_pct)}</small>
                  </span>
                  <span className={`anomaly-change ${toneClass(item.change_pct)}`}>{fmtPct(item.change_pct)}</span>
                </button>
              ))}
            </div>
          ) : (
            <div className="panel-empty">近 6 个月未检测到涨停、跌停或异常放量信号。</div>
          )}
          <p className="panel-note">
            自动标记规则：异常放量 ≥ 2× 前 5 日均量；涨跌停按板块限制判断（主板 10%、创业板/科创板 20%、北交所 30%、ST 5%）。
            点击异动条目可自动切换到日 K 并定位。
          </p>
        </>
      )}
    </section>
  )
}

const SECTOR_TABS = [
  ['gainers', '涨幅领先'],
  ['inflow', '主力净流入'],
  ['losers', '领跌'],
]

export function SectorPanel({ data, loading, error, onRetry }) {
  const [tab, setTab] = useState('gainers')
  const rows = data?.[tab] || []
  const inflowAvailable = (data?.inflow || []).length > 0

  return (
    <section className="panel side-panel">
      <PanelHeader
        icon={Layers}
        eyebrow="SECTOR BOARD"
        title="行业板块"
        extra={data?.source ? <span className="source-chip">{data.source.replace(' · ', ' ')}</span> : null}
      />
      {loading && !data ? <LoadingBlock /> : null}
      <ErrorBlock error={error} onRetry={onRetry} />
      {data && (
        <>
          <div className="sector-tabs">
            {SECTOR_TABS.map(([key, label]) => (
              <button
                key={key}
                className={tab === key ? 'active' : ''}
                disabled={key === 'inflow' && !inflowAvailable}
                onClick={() => setTab(key)}
                title={key === 'inflow' && !inflowAvailable ? '当前备用源不提供板块资金流' : ''}
              >
                {label}
              </button>
            ))}
          </div>
          {rows.length ? (
            <div className="sector-list">
              {rows.slice(0, 8).map((row, index) => (
                <div className="sector-row" key={`${tab}-${row.code}-${row.name}`}>
                  <span className="sector-rank">{index + 1}</span>
                  <div className="sector-main">
                    <strong>{row.name}</strong>
                    <small>
                      {tab === 'inflow'
                        ? `主力净流入 ${fmtMoney(row.main_net_inflow)}`
                        : `${row.leader || '—'}${isNum(row.leader_change_pct) ? ` · ${fmtPct(row.leader_change_pct)}` : ''}`}
                    </small>
                  </div>
                  <div className="sector-right">
                    <strong className={toneClass(row.change_pct)}>{fmtPct(row.change_pct)}</strong>
                    {tab === 'inflow' && isNum(row.main_net_inflow_pct) && (
                      <small className={toneClass(row.main_net_inflow_pct)}>{fmtPct(row.main_net_inflow_pct)}</small>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="panel-empty">
              {tab === 'inflow' ? '当前数据源不提供板块资金流排名（已切换新浪行业榜）。' : '暂无板块数据'}
            </div>
          )}
          {!!data.warnings?.length && <p className="panel-note warn">{data.warnings.join('；')}</p>}
          <p className="panel-note">板块涨跌幅为行业指数当日表现；主力净流入为超大单与大单合计（元）。</p>
        </>
      )}
      {!data && !loading && !error && <div className="panel-empty">暂无板块数据</div>}
    </section>
  )
}

export function ProfilePanel({ profile, loading, error }) {
  return (
    <section className="panel side-panel">
      <PanelHeader icon={Building2} eyebrow="INSTRUMENT PROFILE" title="标的信息" />
      {loading && !profile ? <LoadingBlock /> : null}
      <ErrorBlock error={error} />
      {profile?.available ? (
        <>
          {profile.is_index ? (
            <div className="profile-block">
              <p><Globe2 size={14} /> 指数标的</p>
              <small>指数没有所属行业与个股资金流；行情与 K 线数据正常可用。</small>
            </div>
          ) : (
            <>
              <div className="profile-top">
                <div><span>所属行业</span><strong>{profile.industry || '—'}</strong></div>
                <div><span>上市日期</span><strong>{profile.listing_date || '—'}</strong></div>
              </div>
              {profile.industry_path && <p className="profile-path">{profile.industry_path}</p>}
              {!!profile.boards?.length && (
                <div className="chip-row">
                  {profile.boards.slice(0, 5).map(board => <span className="tag" key={board}>{board}</span>)}
                </div>
              )}
              <div className="profile-meta">
                <span><MapPin size={12} /> {profile.province || '—'}</span>
                <span><Clock size={12} /> {profile.security_type || '—'}</span>
              </div>
              {profile.company_name && <p className="profile-company">{profile.company_name}</p>}
              {profile.business && (
                <details className="profile-details">
                  <summary>主营业务</summary>
                  <p>{profile.business}</p>
                </details>
              )}
              <p className="panel-note">资料来自 {profile.source || '东方财富 F10'}；用于行业对比与后续文本融合。</p>
            </>
          )}
        </>
      ) : (
        !loading && <div className="panel-empty">{profile?.reason || '暂无标的信息'}</div>
      )}
    </section>
  )
}

export function MarketMetric({ label, value, tone }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong className={tone}>{value}</strong>
    </div>
  )
}

export function QuoteMetrics({ quote, profile }) {
  if (!quote) return null
  const stockMetrics = [
    ['今开', fmtPrice(quote.open)],
    ['最高', fmtPrice(quote.high)],
    ['最低', fmtPrice(quote.low)],
    ['昨收', fmtPrice(quote.prev_close)],
    ['成交量', fmtVolume(quote.volume)],
    ['成交额', fmtAmount(quote.amount)],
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
  const indexMetrics = [
    ['今开', fmtPrice(quote.open)],
    ['最高', fmtPrice(quote.high)],
    ['最低', fmtPrice(quote.low)],
    ['昨收', fmtPrice(quote.prev_close)],
    ['成交量', fmtVolume(quote.volume)],
    ['成交额', fmtAmount(quote.amount)],
    ['振幅', fmtRatio(quote.amplitude)],
    ['数据更新', quote.trade_date],
  ]
  const metrics = quote.is_index ? indexMetrics : stockMetrics
  return (
    <div className="metrics-grid">
      {metrics.map(([label, value]) => <MarketMetric label={label} value={value} key={label} />)}
    </div>
  )
}

export function SectorMini({ sectors }) {
  if (!sectors?.gainers?.length) return null
  return (
    <div className="sector-mini">
      {sectors.gainers.slice(0, 3).map(item => (
        <span key={item.code}>{item.name} <b className={toneClass(item.change_pct)}>{fmtPct(item.change_pct)}</b></span>
      ))}
    </div>
  )
}
