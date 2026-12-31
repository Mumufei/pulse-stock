/*
 * Backend API client. Every method takes an optional `{ signal }` so callers
 * can cancel in-flight requests, and failures carry the HTTP status.
 */
const BASE = import.meta.env.VITE_API_BASE_URL || ''

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request(path, { method = 'GET', body, signal } = {}) {
  let response
  try {
    response = await fetch(`${BASE}${path}`, {
      method,
      signal,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch (error) {
    if (error?.name === 'AbortError') throw error
    throw new ApiError('无法连接后端服务，请确认服务已启动', 0)
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    const detail = typeof payload.detail === 'string' ? payload.detail : `请求失败 (${response.status})`
    throw new ApiError(detail, response.status)
  }
  return response.json()
}

const get = (path, options) => request(path, options)
const query = params => new URLSearchParams(params).toString()
const stock = symbol => encodeURIComponent(symbol)

export const api = {
  health: options => get('/api/v1/health', options),
  search: (q, options) => get(`/api/v1/stocks/search?q=${encodeURIComponent(q || '')}`, options),
  quote: (symbol, options) => get(`/api/v1/stocks/${stock(symbol)}/quote`, options),
  kline: (symbol, period = 'day', range = '1Y', adjust = 'qfq', options) =>
    get(`/api/v1/stocks/${stock(symbol)}/kline?${query({ period, range, adjust })}`, options),
  intraday: (symbol, options) => get(`/api/v1/stocks/${stock(symbol)}/intraday`, options),
  moneyflow: (symbol, options) => get(`/api/v1/stocks/${stock(symbol)}/moneyflow`, options),
  comparison: (symbol, range = '6M', options) =>
    get(`/api/v1/stocks/${stock(symbol)}/comparison?${query({ range })}`, options),
  profile: (symbol, options) => get(`/api/v1/stocks/${stock(symbol)}/profile`, options),
  marketOverview: options => get('/api/v1/market/overview', options),
  sectors: options => get('/api/v1/market/sectors', options),
  intel: (q, { source = 'all', sort = 'time', limit = 50, offset = 0, signal } = {}) =>
    get(`/api/v1/intel?${query({ query: q, source, sort, limit, offset })}`, { signal }),
  intelStatus: options => get('/api/v1/intel/status', options),
  fetchIntel: (q, limit = 10, sources = ['cninfo', 'eastmoney_news', 'eastmoney_search']) =>
    request('/api/v1/intel/fetch', { method: 'POST', body: { query: q, limit, sources } }),
  analysis: (symbol, { anchor = '', windowHours = 48, signal } = {}) => {
    const params = { window_hours: windowHours }
    if (anchor) params.anchor = anchor
    return get(`/api/v1/stocks/${stock(symbol)}/analysis?${query(params)}`, { signal })
  },
  refreshAnalysis: (symbol, { anchor = '', windowHours = 48, limit = 10 } = {}) => {
    const params = { window_hours: windowHours, limit }
    if (anchor) params.anchor = anchor
    return request(`/api/v1/stocks/${stock(symbol)}/analysis/refresh?${query(params)}`, { method: 'POST' })
  },
  m1: (symbol, options) => get(`/api/v1/stocks/${stock(symbol)}/m1`, options),
}
