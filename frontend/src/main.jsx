import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Info,
  LineChart,
  Newspaper,
  RefreshCw,
  Search,
  Sparkles,
  TrendingUp,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { api } from './api'
import { fmtDateTime, fmtPct, fmtPrice, fmtVolume, isNum } from './format'
import PriceChart from './charts/PriceChart'
import IntradayChart from './charts/IntradayChart'
import MoneyFlowChart from './charts/MoneyFlowChart'
import CompareChart from './charts/CompareChart'
import IntelPanel from './components/IntelPanel'
import AnalysisPanel from './components/AnalysisPanel'
import {
  AnomalyPanel,
  FeaturePanel,
  ProfilePanel,
  QuoteMetrics,
  SectorPanel,
  TechnicalPanel,
} from './components/Panels'
import './style.css'

const PERIOD_TABS = [
  ['intraday', '分时'],
  ['5d', '5日'],
  ['day', '日K'],
  ['week', '周K'],
  ['month', '月K'],
]
const RANGE_OPTIONS = ['1M', '3M', '6M', '1Y', '2Y']
const ADJUST_OPTIONS = [
  ['qfq', '前复权'],
  ['none', '不复权'],
  ['hfq', '后复权'],
]
const COMPARE_RANGES = ['3M', '6M', '1Y', '2Y']
const QUICK_SYMBOLS = [
  ['SH600519', '贵州茅台'],
  ['SZ300750', '宁德时代'],
  ['SZ002594', '比亚迪'],
  ['SZ300308', '中际旭创'],
  ['SZ300059', '东方财富'],
  ['SH000300', '沪深300'],
  ['SZ399001', '深证成指'],
]

const looksLikeIndex = symbol => /^(SH000|SZ399|BJ899)/.test(symbol || '')

function CardHeader({ icon: Icon, eyebrow, title, action }) {
  return (
    <header className="panel-header">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{Icon && <Icon size={17} />}{title}</h2>
      </div>
      {action}
    </header>
  )
}

function InlineLoading({ text = '正在加载…' }) {
  return <div className="panel-loading"><span className="loader-dot" />{text}</div>
}

function InlineError({ error, onRetry }) {
  if (!error) return null
  return (
    <div className="panel-error">
      <WifiOff size={14} />
      <span>{error}</span>
      {onRetry && <button onClick={onRetry}>重试</button>}
    </div>
  )
}

function App() {
  const [view, setView] = useState('market')
  const [symbol, setSymbol] = useState('SH600519')
  const [input, setInput] = useState('SH600519')
  const [quote, setQuote] = useState(null)
  const [quoteLoading, setQuoteLoading] = useState(false)
  const [quoteError, setQuoteError] = useState('')
  const [period, setPeriod] = useState('day')
  const [rangeKey, setRangeKey] = useState('1Y')
  const [adjust, setAdjust] = useState('qfq')
  const [chart, setChart] = useState(null)
  const [chartLoading, setChartLoading] = useState(false)
  const [chartError, setChartError] = useState('')
  const [analysis, setAnalysis] = useState(null)
  const [analysisLoading, setAnalysisLoading] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [profile, setProfile] = useState(null)
  const [profileLoading, setProfileLoading] = useState(false)
  const [profileError, setProfileError] = useState('')
  const [moneyflow, setMoneyflow] = useState(null)
  const [moneyLoading, setMoneyLoading] = useState(false)
  const [moneyError, setMoneyError] = useState('')
  const [comparison, setComparison] = useState(null)
  const [compareRange, setCompareRange] = useState('6M')
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState('')
  const [overview, setOverview] = useState(null)
  const [overviewError, setOverviewError] = useState('')
  const [sectors, setSectors] = useState(null)
  const [sectorsLoading, setSectorsLoading] = useState(false)
  const [sectorsError, setSectorsError] = useState('')
  const [suggestions, setSuggestions] = useState([])
  const [searchFocused, setSearchFocused] = useState(false)
  const [redUp, setRedUp] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [focusTime, setFocusTime] = useState(null)

  const quoteRequestRef = useRef(0)
  const chartRequestRef = useRef(0)
  const analysisRequestRef = useRef(0)
  const profileRequestRef = useRef(0)
  const moneyRequestRef = useRef(0)
  const compareRequestRef = useRef(0)

  const loadSymbol = useCallback(async raw => {
    const target = String(raw || '').trim()
    if (!target) return false
    const requestId = ++quoteRequestRef.current
    setQuoteLoading(true)
    setQuoteError('')
    try {
      const result = await api.quote(target)
      if (requestId !== quoteRequestRef.current) return false
      setQuote(result)
      setSymbol(result.symbol)
      setInput(result.symbol)
      setSuggestions([])
      setSearchFocused(false)
      setFocusTime(null)
      setView(current => (current === 'analysis' ? 'analysis' : 'market'))
      return true
    } catch (error) {
      if (requestId === quoteRequestRef.current) setQuoteError(error.message || '行情服务暂时不可用')
      return false
    } finally {
      if (requestId === quoteRequestRef.current) setQuoteLoading(false)
    }
  }, [])

  const loadChart = useCallback(async (code, nextPeriod, nextRange, nextAdjust, { keep = false } = {}) => {
    if (!code) return
    const requestId = ++chartRequestRef.current
    setChartLoading(true)
    setChartError('')
    if (!keep) setChart(null)
    try {
      const result =
        nextPeriod === 'intraday'
          ? await api.intraday(code)
          : nextPeriod === '5d'
            ? await api.kline(code, '5m', '5D', 'none')
            : await api.kline(code, nextPeriod, nextRange, nextAdjust)
      if (requestId === chartRequestRef.current) setChart(result)
    } catch (error) {
      if (requestId === chartRequestRef.current) {
        setChartError(error.message || '图表数据加载失败')
        if (!keep) setChart(null)
      }
    } finally {
      if (requestId === chartRequestRef.current) setChartLoading(false)
    }
  }, [])

  const loadAnalysis = useCallback(async code => {
    if (!code) return
    const requestId = ++analysisRequestRef.current
    setAnalysisLoading(true)
    setAnalysisError('')
    try {
      const result = await api.kline(code, 'day', '6M', looksLikeIndex(code) ? 'none' : 'qfq')
      if (requestId === analysisRequestRef.current) setAnalysis(result)
    } catch (error) {
      if (requestId === analysisRequestRef.current) setAnalysisError(error.message || '盘面量化特征加载失败')
    } finally {
      if (requestId === analysisRequestRef.current) setAnalysisLoading(false)
    }
  }, [])

  const loadProfile = useCallback(async code => {
    if (!code) return
    const requestId = ++profileRequestRef.current
    setProfileLoading(true)
    setProfileError('')
    try {
      const result = await api.profile(code)
      if (requestId === profileRequestRef.current) setProfile(result)
    } catch (error) {
      if (requestId === profileRequestRef.current) setProfileError(error.message || '标的信息加载失败')
    } finally {
      if (requestId === profileRequestRef.current) setProfileLoading(false)
    }
  }, [])

  const loadMoneyflow = useCallback(async code => {
    if (!code) return
    const requestId = ++moneyRequestRef.current
    setMoneyLoading(true)
    setMoneyError('')
    try {
      const result = await api.moneyflow(code)
      if (requestId === moneyRequestRef.current) setMoneyflow(result)
    } catch (error) {
      if (requestId === moneyRequestRef.current) setMoneyError(error.message || '资金流向加载失败')
    } finally {
      if (requestId === moneyRequestRef.current) setMoneyLoading(false)
    }
  }, [])

  const loadComparison = useCallback(async (code, nextRange) => {
    if (!code) return
    const requestId = ++compareRequestRef.current
    setCompareLoading(true)
    setCompareError('')
    try {
      const result = await api.comparison(code, nextRange)
      if (requestId === compareRequestRef.current) setComparison(result)
    } catch (error) {
      if (requestId === compareRequestRef.current) setCompareError(error.message || '对比数据加载失败')
    } finally {
      if (requestId === compareRequestRef.current) setCompareLoading(false)
    }
  }, [])

  const loadOverview = useCallback(async () => {
    try {
      const result = await api.marketOverview()
      setOverview(result)
      setOverviewError('')
    } catch (error) {
      setOverviewError(error.message || '大盘指数加载失败')
    }
  }, [])

  const loadSectors = useCallback(async () => {
    setSectorsLoading(true)
    setSectorsError('')
    try {
      const result = await api.sectors()
      setSectors(result)
    } catch (error) {
      setSectorsError(error.message || '行业板块加载失败')
    } finally {
      setSectorsLoading(false)
    }
  }, [])

  useEffect(() => {
    loadSymbol('600519')
    loadOverview()
    loadSectors()
  }, [loadSymbol, loadOverview, loadSectors])

  useEffect(() => {
    if (!symbol) return
    setAnalysis(null)
    setProfile(null)
    setMoneyflow(null)
    loadAnalysis(symbol)
    loadProfile(symbol)
    loadMoneyflow(symbol)
  }, [symbol, loadAnalysis, loadProfile, loadMoneyflow])

  useEffect(() => {
    if (!symbol) return
    setComparison(null)
    loadComparison(symbol, compareRange)
  }, [symbol, compareRange, loadComparison])

  useEffect(() => {
    if (!symbol) return
    loadChart(symbol, period, rangeKey, adjust)
  }, [symbol, period, rangeKey, adjust, loadChart])

  useEffect(() => {
    if (!symbol) return undefined
    const timer = setInterval(() => {
      if (document.visibilityState !== 'visible') return
      api.quote(symbol).then(setQuote).catch(() => {})
      api.marketOverview().then(setOverview).catch(() => {})
    }, 15000)
    return () => clearInterval(timer)
  }, [symbol])

  useEffect(() => {
    if (period !== 'intraday' || !quote?.is_trading || !symbol) return undefined
    const timer = setInterval(() => loadChart(symbol, 'intraday', rangeKey, adjust, { keep: true }), 30000)
    return () => clearInterval(timer)
  }, [period, quote?.is_trading, symbol, rangeKey, adjust, loadChart])

  useEffect(() => {
    const query = input.trim()
    const currentCode = symbol.replace(/^(SH|SZ|BJ)/, '')
    if (!query || query.toUpperCase() === symbol || query === currentCode) {
      setSuggestions([])
      return undefined
    }
    const timer = setTimeout(() => api.search(query).then(setSuggestions).catch(() => setSuggestions([])), 200)
    return () => clearTimeout(timer)
  }, [input, symbol])

  const submitSearch = async event => {
    event?.preventDefault()
    const raw = input.trim()
    if (!raw) return
    const exact = suggestions.find(item => item.code === raw || item.symbol.toUpperCase() === raw.toUpperCase())
    let target = exact?.symbol || suggestions[0]?.symbol
    if (!target && /^(SH|SZ|BJ)?\d{6}(\.(SH|SZ|BJ|SS))?$/i.test(raw)) target = raw
    if (!target) {
      try {
        const hits = await api.search(raw)
        target = hits[0]?.symbol
      } catch {
        target = null
      }
    }
    if (!target) {
      setQuoteError('未找到匹配的股票或指数')
      return
    }
    await loadSymbol(target)
  }

  const refreshAll = async () => {
    if (refreshing) return
    setRefreshing(true)
    await Promise.allSettled([
      loadSymbol(symbol),
      loadAnalysis(symbol),
      loadProfile(symbol),
      loadMoneyflow(symbol),
      loadComparison(symbol, compareRange),
      loadChart(symbol, period, rangeKey, adjust, { keep: true }),
      loadOverview(),
      loadSectors(),
    ])
    setRefreshing(false)
  }

  const goToAnomaly = time => {
    setPeriod('day')
    setRangeKey('6M')
    setAdjust(looksLikeIndex(symbol) ? 'none' : 'qfq')
    setFocusTime(time)
  }

  const phase = quote?.market_phase || overview?.market_phase?.phase || '—'
  const isTrading = quote?.is_trading ?? overview?.market_phase?.is_trading
  const isIndex = quote?.is_index ?? looksLikeIndex(symbol)
  const changeTone = (quote?.change_pct ?? 0) > 0 ? 'up' : (quote?.change_pct ?? 0) < 0 ? 'down' : 'flat'
  const atLimitUp = quote && !isIndex && isNum(quote.limit_up) && quote.price >= quote.limit_up - 0.01
  const atLimitDown = quote && !isIndex && isNum(quote.limit_down) && quote.price <= quote.limit_down + 0.01
  const periodLabel = PERIOD_TABS.find(([id]) => id === period)?.[1] || '日K'
  const isIntraday = period === 'intraday'
  const showRange = ['day', 'week', 'month'].includes(period)
  const adjustValue = isIndex ? 'none' : adjust
  const activeSource = chart?.source || analysis?.source || '—'
  const phaseTone = isTrading ? 'live' : phase === '休市' ? 'closed' : 'after'

  const quickButtons = useMemo(
    () =>
      QUICK_SYMBOLS.map(([code, label]) => (
        <button
          key={code}
          className={symbol === code ? 'active' : ''}
          onClick={() => loadSymbol(code)}
        >
          {label}
        </button>
      )),
    [symbol, loadSymbol],
  )

  return (
    <main className={`app-shell ${redUp ? '' : 'green-up'}`}>
      <header className="topbar">
        <a className="brand" href="#" onClick={event => event.preventDefault()}>
          <span className="brand-mark"><Activity size={18} /></span>
          <span>pulse<span className="brand-dot">.</span></span>
        </a>
        <nav className="view-tabs" aria-label="功能视图">
          <button className={view === 'market' ? 'active' : ''} onClick={() => setView('market')}>
            <TrendingUp size={15} /> 行情看板
          </button>
          <button className={view === 'intel' ? 'active' : ''} onClick={() => setView('intel')}>
            <Newspaper size={15} /> 场外情报
          </button>
          <button className={view === 'analysis' ? 'active' : ''} onClick={() => setView('analysis')}>
            <Sparkles size={15} /> 综合研判
          </button>
        </nav>
        <div className="search-area">
          <form className="search-box" onSubmit={submitSearch}>
            <Search size={16} />
            <input
              aria-label="股票代码或名称"
              value={input}
              onChange={event => setInput(event.target.value)}
              onFocus={() => setSearchFocused(true)}
              onBlur={() => setTimeout(() => setSearchFocused(false), 160)}
              placeholder="代码 / 名称，如 600519、宁德时代、SH000300"
              autoComplete="off"
            />
            <kbd>↵</kbd>
          </form>
          {searchFocused && suggestions.length > 0 && (
            <div className="suggestions">
              {suggestions.map(item => (
                <button
                  key={item.symbol}
                  onMouseDown={event => event.preventDefault()}
                  onClick={() => loadSymbol(item.symbol)}
                >
                  <span className="suggestion-main">
                    <b>{item.name}</b>
                    <small>{item.symbol} · {item.exchange_name}</small>
                  </span>
                  <span className={`suggestion-type ${item.type}`}>{item.type === 'index' ? '指数' : '股票'}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="top-actions">
          <button className="ghost-button" onClick={() => setRedUp(value => !value)} title="切换涨跌颜色">
            <span className="mode-dot" /> {redUp ? '红涨绿跌' : '绿涨红跌'}
          </button>
          {view === 'market' && (
            <button className="ghost-button" onClick={refreshAll} disabled={refreshing} title="刷新全部行情数据">
              <RefreshCw size={14} className={refreshing ? 'spin' : ''} /> 刷新
            </button>
          )}
        </div>
      </header>

      {view === 'intel' ? (
        <IntelPanel />
      ) : view === 'analysis' ? (
        <AnalysisPanel symbol={symbol} />
      ) : (
        <>
          {quoteError && (
            <div className="error-banner">
              <WifiOff size={15} />
              <span>{quoteError}</span>
              <button onClick={() => loadSymbol(input)}>重试</button>
            </div>
          )}

          <section className="ticker-strip" aria-label="大盘指数">
            <div className="market-phase">
              <span className={`phase-dot ${phaseTone}`} />
              <b>{phase}</b>
              <small>{overview?.market_phase?.server_time ? fmtDateTime(overview.market_phase.server_time) : '上海时间'}</small>
            </div>
            <div className="ticker-list">
              {(overview?.indices || []).map(index => (
                <button
                  key={index.symbol}
                  className={`ticker-item ${symbol === index.symbol ? 'active' : ''}`}
                  onClick={() => loadSymbol(index.symbol)}
                >
                  <span className="ticker-name">{index.name}</span>
                  <strong>{fmtPrice(index.price)}</strong>
                  <span className={index.change_pct >= 0 ? 'up' : 'down'}>{fmtPct(index.change_pct)}</span>
                </button>
              ))}
              {!overview && !overviewError && <span className="ticker-placeholder">正在读取指数行情…</span>}
              {overviewError && <span className="ticker-placeholder error">{overviewError}</span>}
            </div>
          </section>

          <section className="hero">
            <div className="hero-top">
              <div className="instrument">
                <div>
                  <h1>{quote?.name || (quoteLoading ? '正在加载行情…' : '—')}</h1>
                  <div className="instrument-meta">
                    <span>{quote?.symbol || symbol}</span>
                    <span className="meta-sep">/</span>
                    <span>{quote?.exchange_name || '—'}</span>
                    {profile?.industry && <span className="tag">{profile.industry}</span>}
                    <span className={`tag ${isIndex ? 'index' : ''}`}>{isIndex ? '指数' : 'A股'}</span>
                    {atLimitUp && <span className="tag limit-up">涨停</span>}
                    {atLimitDown && <span className="tag limit-down">跌停</span>}
                    {quote?.is_stale && <span className="tag stale">缓存数据</span>}
                  </div>
                </div>
              </div>
              <div className={`price-row ${changeTone}`}>
                <div className="price">{quote ? fmtPrice(quote.price) : '——'}</div>
                <div className="change-line">
                  {changeTone === 'up' ? <ArrowUpRight size={18} /> : changeTone === 'down' ? <ArrowDownRight size={18} /> : null}
                  <span>{quote ? `${quote.change >= 0 ? '+' : ''}${fmtPrice(quote.change)} (${fmtPct(quote.change_pct)})` : '—'}</span>
                </div>
              </div>
            </div>
            <div className="hero-foot">
              <span className="source-line">
                <span className={`phase-dot ${phaseTone}`} />
                {quote?.source || '实时行情'} · {quote ? fmtDateTime(quote.timestamp) : '—'}
                {quote?.trade_date ? ` · 交易日 ${quote.trade_date}` : ''}
              </span>
              <span className="hero-note">
                <Info size={13} /> 实时报价与历史 K 线均来自公开行情接口，指标由后端基于历史 OHLCV 计算，不使用未来数据。
              </span>
            </div>
            {quote && <QuoteMetrics quote={quote} profile={profile} />}
            {quoteLoading && !quote && <InlineLoading text="正在载入股票行情…" />}
          </section>

          <div className="quick-row">
            <span className="quick-label">快速查看</span>
            {quickButtons}
          </div>

          <section className="dashboard-grid">
            <div className="main-column">
              <section className="panel chart-panel">
                <CardHeader
                  icon={LineChart}
                  eyebrow="PRICE ACTION & INDICATORS"
                  title={`${quote?.name || '价格走势'} · ${periodLabel}`}
                  action={
                    <div className="chart-tabs">
                      {PERIOD_TABS.map(([id, label]) => (
                        <button
                          key={id}
                          className={period === id ? 'active' : ''}
                          onClick={() => {
                            setPeriod(id)
                            setFocusTime(null)
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  }
                />
                <div className="chart-toolbar">
                  {showRange && (
                    <div className="range-tabs" aria-label="时间范围">
                      {RANGE_OPTIONS.map(option => (
                        <button
                          key={option}
                          className={rangeKey === option ? 'active' : ''}
                          onClick={() => {
                            setRangeKey(option)
                            setFocusTime(null)
                          }}
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                  )}
                  {showRange && (
                    <label className="adjust-select">
                      复权
                      <select
                        value={adjustValue}
                        disabled={isIndex}
                        onChange={event => {
                          setAdjust(event.target.value)
                          setFocusTime(null)
                        }}
                      >
                        {isIndex ? <option value="none">指数不复权</option> : ADJUST_OPTIONS.map(([value, label]) => (
                          <option key={value} value={value}>{label}</option>
                        ))}
                      </select>
                    </label>
                  )}
                  {!showRange && (
                    <span className="chart-mode-note">
                      {isIntraday ? '当日分时 · 价格 / 均价 / 分钟成交量' : '最近 5 个交易日 · 5 分钟 K 线 · 不复权'}
                    </span>
                  )}
                  <span className="chart-source">
                    {chart?.is_stale && <span className="stale-badge">缓存快照</span>}
                    {activeSource}
                  </span>
                  {chartLoading && <span className="chart-loading-inline"><span className="loader-dot" />更新中</span>}
                </div>
                {chartError && (
                  <div className="panel-error chart-error">
                    <WifiOff size={14} />
                    <span>{chartError}</span>
                    <button onClick={() => loadChart(symbol, period, rangeKey, adjust)}>重试</button>
                  </div>
                )}
                {!chart && chartLoading && <div className="chart-skeleton"><span className="loader-dot" />正在载入图表数据…</div>}
                {chart && isIntraday && <IntradayChart data={chart} redUp={redUp} />}
                {chart && !isIntraday && <PriceChart data={chart} redUp={redUp} focusTime={focusTime} />}
                {chart && isIntraday && (
                  <div className="intraday-strip">
                    <span>分时日期 <b>{chart.date}</b></span>
                    <span>昨收 <b>{fmtPrice(chart.prev_close)}</b></span>
                    <span>均价 <b>{fmtPrice(chart.summary?.avg_price)}</b></span>
                    <span>最高 <b>{fmtPrice(chart.summary?.high)}</b></span>
                    <span>最低 <b>{fmtPrice(chart.summary?.low)}</b></span>
                    <span>成交量 <b>{fmtVolume(chart.summary?.volume)}</b></span>
                  </div>
                )}
                {chart && (
                  <div className="chart-foot">
                    <span><i className="status-dot" /> 数据源：{chart.source}</span>
                    <span>
                      {isIntraday
                        ? `${chart.points.length} 个分钟点 · ${chart.date}`
                        : `${chart.meta?.bars || chart.points.length} 根 K 线 · ${chart.meta?.first_time || '—'} → ${chart.meta?.last_time || '—'}`}
                    </span>
                    {chart.meta?.indicator_note && <span>{chart.meta.indicator_note}</span>}
                    {chart.is_stale && <span className="stale-badge">缓存快照</span>}
                  </div>
                )}
              </section>

              <div className="two-column">
                <section className="panel half-panel">
                  <CardHeader
                    icon={BarChart3}
                    eyebrow="CAPITAL FLOW"
                    title="资金流向"
                    action={moneyflow?.source ? <span className="source-chip">{moneyflow.source}</span> : null}
                  />
                  {moneyLoading && !moneyflow && <InlineLoading />}
                  <InlineError error={moneyError} onRetry={() => loadMoneyflow(symbol)} />
                  {moneyflow && moneyflow.is_stale && <span className="stale-badge inline">缓存快照</span>}
                  {moneyflow && <MoneyFlowChart data={moneyflow} redUp={redUp} />}
                </section>

                <section className="panel half-panel">
                  <CardHeader
                    icon={Activity}
                    eyebrow="MARKET & INDUSTRY COMPARISON"
                    title="大盘 / 板块对比"
                    action={
                      <div className="range-tabs small">
                        {COMPARE_RANGES.map(option => (
                          <button
                            key={option}
                            className={compareRange === option ? 'active' : ''}
                            onClick={() => setCompareRange(option)}
                          >
                            {option}
                          </button>
                        ))}
                      </div>
                    }
                  />
                  {compareLoading && !comparison && <InlineLoading />}
                  <InlineError error={compareError} onRetry={() => loadComparison(symbol, compareRange)} />
                  {comparison && <CompareChart data={comparison} />}
                </section>
              </div>

              <AnomalyPanel analysis={analysis} loading={analysisLoading} error={analysisError} onSelect={goToAnomaly} />
            </div>

            <aside className="side-column">
              <TechnicalPanel analysis={analysis} loading={analysisLoading} error={analysisError} onRetry={() => loadAnalysis(symbol)} />
              <FeaturePanel analysis={analysis} loading={analysisLoading} error={analysisError} />
              <SectorPanel data={sectors} loading={sectorsLoading} error={sectorsError} onRetry={loadSectors} />
              <ProfilePanel profile={profile} loading={profileLoading} error={profileError} />
            </aside>
          </section>

          <footer className="page-footer">
            <span>© 2026 PULSE MARKET · 阶段三：A 股行情、量化特征与交互式 K 线</span>
            <span><Wifi size={12} /> 数据源：AkShare / 腾讯财经 / 新浪财经 / 东方财富</span>
            <span>仅供课程研究，不构成投资建议</span>
          </footer>
        </>
      )}
    </main>
  )
}

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
