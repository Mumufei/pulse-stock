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
}
