import React, { useEffect, useRef, useState } from 'react'
import { useSymbol } from '../../context/SymbolContext'
import { ErrorBlock } from '../../components/StateBlock'
import { looksLikeIndex, useMarketData } from './useMarketData'
import TickerStrip from './TickerStrip'
import HeroQuote from './HeroQuote'
import ChartPanel from './ChartPanel'
import { AnomalyPanel, ComparePanel, FeaturePanel, MoneyFlowPanel, ProfilePanel, SectorPanel, TechnicalPanel } from './panels'

const QUICK_SYMBOLS = [
  ['SH600519', '贵州茅台'],
  ['SZ300750', '宁德时代'],
  ['SZ002594', '比亚迪'],
  ['SZ300308', '中际旭创'],
  ['SZ300059', '东方财富'],
  ['SH000300', '沪深300'],
  ['SZ399001', '深证成指'],
]

export default function MarketView({ refreshToken = 0, onRefreshEnd }) {
  const { symbol, quote, quoteLoading, quoteError, selectSymbol, reloadQuote } = useSymbol()
  const [period, setPeriod] = useState('day')
  const [rangeKey, setRangeKey] = useState('1Y')
  const [adjust, setAdjust] = useState('qfq')
  const [compareRange, setCompareRange] = useState('6M')
  const [focusTime, setFocusTime] = useState(null)
  const { isIndex, overview, sectors, daily, profile, moneyflow, comparison, chart } = useMarketData(symbol, {
    period,
    rangeKey,
    adjust,
    compareRange,
    refreshToken,
    isTrading: Boolean(quote?.is_trading),
  })

  useEffect(() => {
    setFocusTime(null)
  }, [symbol])

  // Manual refresh: reload every resource, then tell the top bar we are done.
  const resources = [overview, sectors, daily, profile, moneyflow, comparison, chart]
  const busy = resources.some(resource => resource.loading || resource.refreshing) || quoteLoading
  const refreshPending = useRef(false)
  useEffect(() => {
    if (refreshToken === 0) return
    refreshPending.current = true
    reloadQuote()
    resources.forEach(resource => resource.reload())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshToken])
  useEffect(() => {
    if (busy || !refreshPending.current) return
    refreshPending.current = false
    if (onRefreshEnd) onRefreshEnd()
  }, [busy, onRefreshEnd])
  // Leaving the view mid-refresh must not leave the top-bar button spinning.
  useEffect(
    () => () => {
      if (refreshPending.current && onRefreshEnd) onRefreshEnd()
    },
    [onRefreshEnd],
  )

  const goToAnomaly = time => {
    setPeriod('day')
    setRangeKey('6M')
    setAdjust(looksLikeIndex(symbol) ? 'none' : 'qfq')
    setFocusTime(time)
  }

  return (
    <div className="page market-page">
      {quoteError && <ErrorBlock error={quoteError} onRetry={reloadQuote} />}

      <TickerStrip resource={overview} activeSymbol={symbol} onSelect={selectSymbol} />

      <HeroQuote symbol={symbol} quote={quote} loading={quoteLoading} profile={profile.data} />

      <div className="quick-row" aria-label="快速查看">
        <span className="quick-label">快速查看</span>
        {QUICK_SYMBOLS.map(([code, label]) => (
          <button key={code} type="button" className={`chip${symbol === code ? ' is-on' : ''}`} onClick={() => selectSymbol(code)}>
            {label}
          </button>
        ))}
      </div>

      <div className="market-grid">
        <div className="market-main">
          <ChartPanel
            name={quote?.name}
            symbol={symbol}
            resource={chart}
            period={period}
            onPeriod={next => {
              setPeriod(next)
              setFocusTime(null)
            }}
            rangeKey={rangeKey}
            onRange={next => {
              setRangeKey(next)
              setFocusTime(null)
            }}
            adjust={adjust}
            onAdjust={next => {
              setAdjust(next)
              setFocusTime(null)
            }}
            isIndex={isIndex}
            focusTime={focusTime}
          />
          <div className="market-pair">
            <MoneyFlowPanel resource={moneyflow} />
            <ComparePanel resource={comparison} range={compareRange} onRange={setCompareRange} />
          </div>
          <AnomalyPanel resource={daily} onSelect={goToAnomaly} />
        </div>
        <aside className="market-side">
          <TechnicalPanel resource={daily} />
          <FeaturePanel resource={daily} />
          <SectorPanel resource={sectors} />
          <ProfilePanel resource={profile} />
        </aside>
      </div>
    </div>
  )
}
