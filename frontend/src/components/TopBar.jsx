import React, { useEffect, useRef, useState } from 'react'
import { Activity, Newspaper, RefreshCw, Search, Sparkles, TrendingUp } from 'lucide-react'
import { api } from '../lib/api'
import { useSymbol } from '../context/SymbolContext'
import { usePreferences } from '../context/PreferencesContext'
import { Button, Tag } from './ui'

const VIEWS = [
  { id: 'market', label: '行情看板', icon: TrendingUp },
  { id: 'intel', label: '场外情报', icon: Newspaper },
  { id: 'analysis', label: '综合研判', icon: Sparkles },
]

function SearchBox({ onSelect }) {
  const { symbol } = useSymbol()
  const [input, setInput] = useState(symbol)
  const [items, setItems] = useState([])
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const [notice, setNotice] = useState('')
  const rootRef = useRef(null)

  useEffect(() => {
    setInput(symbol)
  }, [symbol])

  useEffect(() => {
    const query = input.trim()
    const code = symbol.replace(/^(SH|SZ|BJ)/, '')
    setNotice('')
    if (!query || query.toUpperCase() === symbol.toUpperCase() || query === code) {
      setItems([])
      return undefined
    }
    const controller = new AbortController()
    const timer = setTimeout(() => {
      api
        .search(query, { signal: controller.signal })
        .then(list => {
          setItems(list)
          setActive(-1)
        })
        .catch(error => {
          if (error?.name !== 'AbortError') setItems([])
        })
    }, 200)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [input, symbol])

  useEffect(() => {
    const close = event => {
      if (rootRef.current && !rootRef.current.contains(event.target)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const choose = target => {
    setOpen(false)
    setItems([])
    setNotice('')
    onSelect(target)
  }

  const submit = async event => {
    event.preventDefault()
    const raw = input.trim()
    if (!raw) return
    if (active >= 0 && items[active]) {
      choose(items[active].symbol)
      return
    }
    const exact = items.find(item => item.code === raw || item.symbol.toUpperCase() === raw.toUpperCase())
    let target = exact?.symbol || items[0]?.symbol
    if (!target && /^(SH|SZ|BJ)?\d{6}(\.(SH|SZ|BJ|SS))?$/i.test(raw)) target = raw
    if (!target) {
      try {
        const hits = await api.search(raw)
        target = hits[0]?.symbol
      } catch {
        target = null
      }
    }
    if (!target) {
      setNotice('未找到匹配的股票或指数')
      setOpen(true)
      return
    }
    choose(target)
  }

  const onKeyDown = event => {
    if (event.key === 'Escape') {
      setOpen(false)
      return
    }
    if (!open || !items.length) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActive(index => (index + 1) % items.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActive(index => (index - 1 + items.length) % items.length)
    }
  }

  const showList = open && (items.length > 0 || Boolean(notice))

  return (
    <div className="search" ref={rootRef}>
      <form className="search-box" role="search" onSubmit={submit}>
        <Search size={15} />
        <input
          aria-label="股票代码或名称"
          role="combobox"
          aria-expanded={showList}
          aria-autocomplete="list"
          value={input}
          onChange={event => setInput(event.target.value)}
          onFocus={() => setOpen(true)}
          onKeyDown={onKeyDown}
          placeholder="代码 / 名称，如 600519、宁德时代、SH000300"
          autoComplete="off"
        />
        <kbd>↵</kbd>
      </form>
      {showList && (
        <div className="suggestions" role="listbox">
          {items.map((item, index) => (
            <button
              key={item.symbol}
              type="button"
              role="option"
              aria-selected={index === active}
              className="suggestion"
              onMouseDown={event => event.preventDefault()}
              onClick={() => choose(item.symbol)}
            >
              <span className="suggestion-main">
                <b>{item.name}</b>
                <small>
                  {item.symbol} · {item.exchange_name}
                </small>
              </span>
              <Tag tone={item.type === 'index' ? 'accent' : undefined}>{item.type === 'index' ? '指数' : '股票'}</Tag>
            </button>
          ))}
          {notice && <div className="suggestion-notice">{notice}</div>}
        </div>
      )}
    </div>
  )
}

export default function TopBar({ view, onView, onRefresh, refreshing }) {
  const { selectSymbol } = useSymbol()
  const { redUp, toggleRedUp } = usePreferences()

  return (
    <header className="topbar">
      <a
        className="brand"
        href="#"
        onClick={event => {
          event.preventDefault()
          onView('market')
        }}
      >
        <span className="brand-mark">
          <Activity size={17} />
        </span>
        <span>
          pulse<span className="brand-dot">.</span>
        </span>
      </a>

      <nav className="view-tabs" role="tablist" aria-label="功能视图">
        {VIEWS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={view === id}
            data-view={id}
            onClick={() => onView(id)}
          >
            <Icon size={15} />
            {label}
          </button>
        ))}
      </nav>

      <SearchBox onSelect={selectSymbol} />

      <div className="top-actions">
        <Button
          variant="ghost"
          size="sm"
          className="mode-toggle"
          onClick={toggleRedUp}
          title="切换涨跌颜色"
        >
          <span className="mode-dot" />
          {redUp ? '红涨绿跌' : '绿涨红跌'}
        </Button>
        {view === 'market' && (
          <Button variant="ghost" size="sm" onClick={onRefresh} disabled={refreshing} title="刷新全部行情数据">
            <RefreshCw size={14} className={refreshing ? 'spin' : ''} />
            刷新
          </Button>
        )}
      </div>
    </header>
  )
}
