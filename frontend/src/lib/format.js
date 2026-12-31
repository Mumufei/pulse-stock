/* Number and date formatting. Display only — never changes a value. */

export const isNum = value => typeof value === 'number' && Number.isFinite(value)

const fixed = (value, digits) =>
  value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })

export const fmtNum = (value, digits = 2) => (isNum(value) ? fixed(value, digits) : '—')

export const fmtPrice = (value, digits = 2) => (isNum(value) ? fixed(value, digits) : '—')

export const fmtPct = (value, digits = 2) => {
  if (!isNum(value)) return '—'
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}%`
}

export const fmtSigned = (value, digits = 2) => {
  if (!isNum(value)) return '—'
  return `${value > 0 ? '+' : ''}${fmtNum(value, digits)}`
}

export const fmtVolume = shares => {
  if (!isNum(shares)) return '—'
  const abs = Math.abs(shares)
  if (abs >= 1e8) return `${(shares / 1e8).toFixed(2)}亿股`
  if (abs >= 1e4) return `${(shares / 1e4).toFixed(2)}万股`
  return `${shares.toFixed(0)}股`
}

export const fmtVolumeShort = value => {
  if (!isNum(value)) return ''
  const abs = Math.abs(value)
  if (abs >= 1e8) return `${(value / 1e8).toFixed(1)}亿`
  if (abs >= 1e4) return `${(value / 1e4).toFixed(0)}万`
  return `${value.toFixed(0)}`
}

export const fmtAmount = yuan => {
  if (!isNum(yuan)) return '—'
  const abs = Math.abs(yuan)
  if (abs >= 1e12) return `${(yuan / 1e12).toFixed(2)}万亿`
  if (abs >= 1e8) return `${(yuan / 1e8).toFixed(2)}亿`
  if (abs >= 1e4) return `${(yuan / 1e4).toFixed(2)}万`
  return `${yuan.toFixed(0)}元`
}

export const fmtMoney = yuan => {
  if (!isNum(yuan)) return '—'
  const value = yuan / 1e8
  return `${value > 0 ? '+' : ''}${value.toFixed(2)}亿`
}

export const fmtCap = yi => (isNum(yi) ? `${yi.toFixed(2)}亿` : '—')

export const fmtRatio = value => (isNum(value) ? `${value.toFixed(2)}%` : '—')

export const fmtDateTime = value => {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return date.toLocaleString('zh-CN', {
    hour12: false,
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export const fmtTime = value => {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return date.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit' })
}

/** "2026-12-30T11:30:00+08:00" -> "2026-12-30 11:30" */
export const fmtAnchor = value => (value ? String(value).replace('T', ' ').slice(0, 16) : '—')

export const shortDate = value => (value ? String(value).slice(0, 10) : '—')

export const chartTimeLabel = (value, minute = false) => {
  if (!value) return ''
  return minute ? String(value).slice(5, 16) : String(value).slice(5)
}
