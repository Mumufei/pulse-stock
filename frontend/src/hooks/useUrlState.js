import { useCallback, useState } from 'react'

function readParam(key, fallback, allowed) {
  if (typeof window === 'undefined') return fallback
  const value = new URLSearchParams(window.location.search).get(key)
  if (!value) return fallback
  if (allowed && !allowed.includes(value)) return fallback
  return value
}

/**
 * State that mirrors one URL query parameter, e.g. `?view=analysis&symbol=SH600519`.
 * Uses replaceState so deep links work without adding history noise.
 */
export function useUrlState(key, fallback, { allowed } = {}) {
  const [value, setValue] = useState(() => readParam(key, fallback, allowed))

  const update = useCallback(
    next => {
      setValue(next)
      const params = new URLSearchParams(window.location.search)
      if (next === fallback) params.delete(key)
      else params.set(key, next)
      const search = params.toString()
      window.history.replaceState(null, '', `${window.location.pathname}${search ? `?${search}` : ''}`)
    },
    [key, fallback],
  )

  return [value, update]
}
