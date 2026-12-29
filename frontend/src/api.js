const BASE = import.meta.env.VITE_API_BASE_URL || ''

async function request(path, options) {
  let response
  try {
    response = await fetch(`${BASE}${path}`, options)
  } catch {
    throw new Error('无法连接后端服务，请确认服务已启动')
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    const detail = typeof payload.detail === 'string' ? payload.detail : `请求失败 (${response.status})`
    throw new Error(detail)
  }
  return response.json()
}

const get = path => request(path)
const query = params => new URLSearchParams(params).toString()

export const api = {
  health: () => get('/api/v1/health'),
  search: q => get(`/api/v1/stocks/search?q=${encodeURIComponent(q || '')}`),
  quote: symbol => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/quote`),
  kline: (symbol, period = 'day', range = '1Y', adjust = 'qfq') =>
    get(`/api/v1/stocks/${encodeURIComponent(symbol)}/kline?${query({ period, range, adjust })}`),
  intraday: symbol => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/intraday`),
  moneyflow: symbol => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/moneyflow`),
  comparison: (symbol, range = '6M') =>
    get(`/api/v1/stocks/${encodeURIComponent(symbol)}/comparison?${query({ range })}`),
  profile: symbol => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/profile`),
  marketOverview: () => get('/api/v1/market/overview'),
  sectors: () => get('/api/v1/market/sectors'),
  intel: (q, { source = 'all', sort = 'time', limit = 50, offset = 0 } = {}) =>
    get(`/api/v1/intel?${query({ query: q, source, sort, limit, offset })}`),
  intelStatus: () => get('/api/v1/intel/status'),
  fetchIntel: (q, limit = 10, sources = ['cninfo', 'eastmoney_news', 'eastmoney_search']) =>
    request('/api/v1/intel/fetch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, limit, sources }),
    }),
  analysis: (symbol, { anchor = '', windowHours = 48 } = {}) => {
    const params = { window_hours: windowHours }
    if (anchor) params.anchor = anchor
    return get(`/api/v1/stocks/${encodeURIComponent(symbol)}/analysis?${query(params)}`)
  },
  refreshAnalysis: (symbol, { anchor = '', windowHours = 48, limit = 10 } = {}) => {
    const params = { window_hours: windowHours, limit }
    if (anchor) params.anchor = anchor
    return request(`/api/v1/stocks/${encodeURIComponent(symbol)}/analysis/refresh?${query(params)}`, { method: 'POST' })
  },
  m1: symbol => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/m1`),
}
