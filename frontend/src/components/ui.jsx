/* Small presentational primitives shared by every view. */
import React from 'react'
import { Info } from 'lucide-react'

export function Button({ variant = 'default', size, icon: Icon, children, className = '', type = 'button', ...rest }) {
  const classes = ['btn', `btn-${variant}`]
  if (size) classes.push(`btn-${size}`)
  if (className) classes.push(className)
  return (
    <button type={type} className={classes.join(' ')} {...rest}>
      {Icon && <Icon size={14} />}
      {children}
    </button>
  )
}

export function Tag({ tone, children, className = '' }) {
  return <span className={`tag${tone ? ` tag-${tone}` : ''}${className ? ` ${className}` : ''}`}>{children}</span>
}

export function Badge({ tone, icon: Icon, children }) {
  return (
    <span className={`badge${tone ? ` badge-${tone}` : ''}`}>
      {Icon && <Icon size={14} />}
      {children}
    </span>
  )
}

/**
 * Segmented control. `options` is a list of [value, label] pairs or
 * { value, label, disabled } objects. Pass `tabs` for tab semantics.
 */
export function Segmented({ options, value, onChange, label, tabs = false, className = '' }) {
  return (
    <div
      className={`seg${className ? ` ${className}` : ''}`}
      role={tabs ? 'tablist' : 'group'}
      aria-label={label}
    >
      {options.map(option => {
        const item = Array.isArray(option) ? { value: option[0], label: option[1] } : option
        const active = item.value === value
        return (
          <button
            key={item.value}
            type="button"
            role={tabs ? 'tab' : undefined}
            aria-selected={tabs ? active : undefined}
            aria-pressed={tabs ? undefined : active}
            disabled={item.disabled}
            title={item.title}
            onClick={() => onChange(item.value)}
          >
            {item.label}
          </button>
        )
      })}
    </div>
  )
}

/** Label/value grid. `items` is a list of [label, value, tone?]. */
export function KeyValue({ items, className = '' }) {
  return (
    <dl className={`kv${className ? ` ${className}` : ''}`}>
      {items.map(([label, value, tone]) => (
        <div className="kv-item" key={label}>
          <dt className="kv-label">{label}</dt>
          <dd className={`kv-value${tone ? ` ${tone}` : ''}`}>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Metric({ label, value, sub, tone, mono = false }) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <strong className={`metric-value${mono ? ' mono' : ''}${tone ? ` ${tone}` : ''}`}>{value}</strong>
      {sub && <span className="metric-sub">{sub}</span>}
    </div>
  )
}

/** Boundary / provenance note. `tone="warn"` marks research-only statements. */
export function Note({ tone, icon: Icon = Info, children }) {
  return (
    <p className={`note${tone ? ` note-${tone}` : ''}`}>
      <Icon size={13} />
      <span>{children}</span>
    </p>
  )
}

/** Collapsible section for secondary parameters. */
export function Details({ summary, children, className = '', open }) {
  return (
    <details className={`details${className ? ` ${className}` : ''}`} open={open}>
      <summary>{summary}</summary>
      <div className="details-body">{children}</div>
    </details>
  )
}
