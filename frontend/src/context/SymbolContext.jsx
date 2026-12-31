import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../lib/api'

const SymbolContext = createContext(null)
const POLL_MS = 15000

/**
 * The selected instrument and its live quote, shared by all three views.
 *
 * `selectSymbol` validates the input first (a quote request) and only commits
 * the normalised symbol on success, so an unknown code never leaves the page
 * half-switched. The committed symbol is then polled every 15 s.
 */
export function SymbolProvider({ initialSymbol = 'SH600519', onSymbolChange, children }) {
  const [symbol, setSymbol] = useState(initialSymbol)
  const [state, setState] = useState({ quote: null, loading: true, error: null })
  const latest = useRef(0)
  const pending = useRef(false)
  const quoteRef = useRef(null)
  quoteRef.current = state.quote

  const load = useCallback(async target => {
    const id = ++latest.current
    pending.current = true
    setState(current => ({ ...current, loading: true, error: null }))
    try {
      const quote = await api.quote(target)
      if (id !== latest.current) return null
      setState({ quote, loading: false, error: null })
      setSymbol(quote.symbol)
      return quote
    } catch (error) {
      if (id !== latest.current) return null
      setState(current => ({ ...current, loading: false, error }))
      return null
    } finally {
      if (id === latest.current) pending.current = false
    }
  }, [])

  const selectSymbol = useCallback(
    raw => {
      const target = String(raw || '').trim()
      return target ? load(target) : Promise.resolve(null)
    },
    [load],
  )

  const reloadQuote = useCallback(() => load(symbol), [load, symbol])

  useEffect(() => {
    if (onSymbolChange) onSymbolChange(symbol)
  }, [symbol, onSymbolChange])

  useEffect(() => {
    let alive = true
    let timer = null
    const controller = new AbortController()

    const poll = async () => {
      if (document.hidden) {
        timer = setTimeout(poll, 5000)
        return
      }
      try {
        const quote = await api.quote(symbol, { signal: controller.signal })
        if (alive && !pending.current) setState(current => ({ ...current, quote }))
      } catch {
        /* keep the last quote; the next poll retries */
      }
      if (alive) timer = setTimeout(poll, POLL_MS)
    }

    if (!quoteRef.current || quoteRef.current.symbol !== symbol) load(symbol)
    timer = setTimeout(poll, POLL_MS)
    return () => {
      alive = false
      controller.abort()
      clearTimeout(timer)
    }
  }, [symbol, load])

  const value = useMemo(
    () => ({
      symbol,
      quote: state.quote,
      quoteLoading: state.loading,
      quoteError: state.error,
      selectSymbol,
      reloadQuote,
    }),
    [symbol, state, selectSymbol, reloadQuote],
  )

  return <SymbolContext.Provider value={value}>{children}</SymbolContext.Provider>
}

export const useSymbol = () => useContext(SymbolContext)
