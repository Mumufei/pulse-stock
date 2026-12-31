import { useCallback, useEffect, useRef, useState } from 'react'
import { getCached, setCached } from '../lib/cache'

/**
 * Run an async loader and expose { data, loading, error, refreshing, reload, mutate }.
 *
 * - The loader receives `{ signal }`; the request is aborted when dependencies
 *   change or the component unmounts, and late responses are ignored.
 * - `cacheKey` seeds the initial data from the cache and revalidates in the
 *   background (stale-while-revalidate), so switching back is instant.
 * - `refreshMs` polls while the tab is visible; a failed poll keeps the last data.
 */
export function useAsync(fn, deps, { enabled = true, cacheKey, refreshMs = 0 } = {}) {
  const [state, setState] = useState({ data: null, loading: enabled, error: null, refreshing: false })
  const [tick, setTick] = useState(0)
  const fnRef = useRef(fn)
  fnRef.current = fn
  const runId = useRef(0)
  const prevDeps = useRef(deps)

  useEffect(() => {
    if (!enabled) {
      setState({ data: null, loading: false, error: null, refreshing: false })
      return undefined
    }
    let cancelled = false
    let timer = null
    const controller = new AbortController()
    const depsChanged =
      deps.length !== prevDeps.current.length || deps.some((dep, index) => !Object.is(dep, prevDeps.current[index]))
    prevDeps.current = deps
    // A manual reload keeps the current data on screen; a dependency change
    // (or the first load) starts from the cache or from empty.
    const isReload = tick > 0 && !depsChanged
    const cached = cacheKey && !isReload ? getCached(cacheKey) : undefined
    setState(current =>
      isReload
        ? { ...current, loading: false, error: null, refreshing: true }
        : { data: cached ?? null, loading: cached === undefined, error: null, refreshing: cached !== undefined },
    )

    const schedule = () => {
      timer = setTimeout(() => {
        if (document.hidden) schedule()
        else run(true)
      }, refreshMs)
    }

    const run = async isPoll => {
      const id = ++runId.current
      try {
        const data = await fnRef.current({ signal: controller.signal })
        if (cancelled || id !== runId.current) return
        if (cacheKey) setCached(cacheKey, data)
        setState({ data, loading: false, error: null, refreshing: false })
      } catch (error) {
        if (cancelled || id !== runId.current || error?.name === 'AbortError') return
        setState(s => ({ data: isPoll ? s.data : null, loading: false, error, refreshing: false }))
      }
      if (!cancelled && refreshMs > 0) schedule()
    }

    run(false)
    return () => {
      cancelled = true
      controller.abort()
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, tick, cacheKey, refreshMs])

  const reload = useCallback(() => setTick(value => value + 1), [])

  const mutate = useCallback(
    data => {
      if (cacheKey) setCached(cacheKey, data)
      setState({ data, loading: false, error: null, refreshing: false })
    },
    [cacheKey],
  )

  return { ...state, reload, mutate }
}
