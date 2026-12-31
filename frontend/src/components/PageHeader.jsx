import React from 'react'

/** The shared page header used by all three views. */
export default function PageHeader({ kicker, title, subtitle, meta, badges, actions }) {
  return (
    <header className="page-header">
      <div className="page-header-main">
        {kicker && <span className="kicker">{kicker}</span>}
        <h1>{title}</h1>
        {subtitle && <p className="page-subtitle">{subtitle}</p>}
        {meta && <div className="page-meta">{meta}</div>}
      </div>
      {(badges || actions) && (
        <div className="page-header-side">
          {badges && <div className="page-badges">{badges}</div>}
          {actions && <div className="page-actions">{actions}</div>}
        </div>
      )}
    </header>
  )
}
