const BASE = import.meta.env.VITE_API_BASE_URL || ''

async function get(path) {
  const response = await fetch(`${BASE}${path}`)
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}))
    throw new Error(detail.detail || `请求失败 (${response.status})`)
  }
  return response.json()
}

export const api = {
  health: () => get('/api/v1/health'),
  search: (q) => get(`/api/v1/stocks/search?q=${encodeURIComponent(q)}`),
  quote: (symbol) => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/quote`),
  history: (symbol, range) => get(`/api/v1/stocks/${encodeURIComponent(symbol)}/history?range=${range}`),
  intel: (query, { source = 'all', sort = 'time', limit = 50, offset = 0 } = {}) => get(`/api/v1/intel?query=${encodeURIComponent(query)}&source=${encodeURIComponent(source)}&sort=${sort}&limit=${limit}&offset=${offset}`),
  intelStatus: () => get('/api/v1/intel/status'),
  fetchIntel: async (query, limit = 10, sources = ['cninfo', 'eastmoney_news', 'eastmoney_search']) => {
    const response = await fetch(`${BASE}/api/v1/intel/fetch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, limit, sources }),
    })
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}))
      throw new Error(detail.detail || `抓取失败 (${response.status})`)
    }
    return response.json()
  },
}
