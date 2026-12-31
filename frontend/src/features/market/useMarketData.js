import { api } from '../../lib/api'
import { useAsync } from '../../hooks/useAsync'

export const looksLikeIndex = symbol => /^(SH000|SZ399|BJ899)/.test(symbol || '')

/**
 * All market-view resources for one symbol. Each resource is independent
 * (own loading / error / cache), so one slow endpoint never blocks the others.
 */
export function useMarketData(symbol, { period, rangeKey, adjust, compareRange, refreshToken = 0, isTrading = false }) {
  const isIndex = looksLikeIndex(symbol)
  const adjustValue = isIndex ? 'none' : adjust
  const chartKey =
    period === 'intraday' ? 'intraday' : period === '5d' ? '5m:5D:none' : `${period}:${rangeKey}:${adjustValue}`

  const overview = useAsync(({ signal }) => api.marketOverview({ signal }), [refreshToken], {
    cacheKey: 'market:overview',
    refreshMs: 15000,
  })
  const sectors = useAsync(({ signal }) => api.sectors({ signal }), [refreshToken], {
    cacheKey: 'market:sectors',
  })
  const daily = useAsync(
    ({ signal }) => api.kline(symbol, 'day', '6M', isIndex ? 'none' : 'qfq', { signal }),
    [symbol, refreshToken],
    { cacheKey: `market:daily:${symbol}` },
  )
  const profile = useAsync(({ signal }) => api.profile(symbol, { signal }), [symbol, refreshToken], {
    cacheKey: `market:profile:${symbol}`,
  })
  const moneyflow = useAsync(({ signal }) => api.moneyflow(symbol, { signal }), [symbol, refreshToken], {
    cacheKey: `market:moneyflow:${symbol}`,
  })
  const comparison = useAsync(({ signal }) => api.comparison(symbol, compareRange, { signal }), [symbol, compareRange, refreshToken], {
    cacheKey: `market:compare:${symbol}:${compareRange}`,
  })
  const chart = useAsync(
    ({ signal }) => {
      if (period === 'intraday') return api.intraday(symbol, { signal })
      if (period === '5d') return api.kline(symbol, '5m', '5D', 'none', { signal })
      return api.kline(symbol, period, rangeKey, adjustValue, { signal })
    },
    [symbol, chartKey, refreshToken],
    {
      cacheKey: `market:chart:${symbol}:${chartKey}`,
      refreshMs: period === 'intraday' && isTrading ? 30000 : 0,
    },
  )

  return { isIndex, overview, sectors, daily, profile, moneyflow, comparison, chart }
}
