/* Loading / empty / error / boundary blocks — the only four state styles in the app. */
import React from 'react'
import { AlertTriangle, ShieldAlert } from 'lucide-react'
import { Button } from './ui'

export function LoadingBlock({ rows = 3, text = '正在加载…' }) {
  return (
    <div className="state" role="status" aria-live="polite">
      <div className="skeleton" aria-hidden="true">
        {Array.from({ length: rows }, (_, index) => (
          <span key={index} style={{ width: `${100 - index * 14}%` }} />
        ))}
      </div>
      <span className="sr-only">{text}</span>
    </div>
  )
}

export function EmptyBlock({ icon: Icon, title, children }) {
  return (
    <div className="state state-empty">
      {Icon && <Icon size={16} />}
      <div className="state-body">
        {title && <b>{title}</b>}
        {children && <span>{children}</span>}
      </div>
    </div>
  )
}

export function ErrorBlock({ error, onRetry }) {
  if (!error) return null
  const message = typeof error === 'string' ? error : error.message || '加载失败'
  return (
    <div className="state state-error" role="alert" data-state="error">
      <AlertTriangle size={15} />
      <div className="state-body">
        <span>{message}</span>
      </div>
      {onRetry && (
        <Button size="sm" onClick={onRetry}>
          重试
        </Button>
      )}
    </div>
  )
}

/** A declared coverage / data boundary (for example "M1 does not cover this stock"). */
export function BoundaryBlock({ icon: Icon = ShieldAlert, title, children }) {
  return (
    <div className="state state-boundary">
      <Icon size={15} />
      <div className="state-body">
        {title && <b>{title}</b>}
        {children && <span>{children}</span>}
      </div>
    </div>
  )
}

/** Renders the right state block, or `children` when data is ready. */
export function PanelContent({ loading, error, empty, onRetry, emptyText = '暂无数据', emptyIcon, children }) {
  if (loading) return <LoadingBlock />
  if (error) return <ErrorBlock error={error} onRetry={onRetry} />
  if (empty) return <EmptyBlock icon={emptyIcon}>{emptyText}</EmptyBlock>
  return children
}
