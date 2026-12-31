import React from 'react'

/** Card container with the shared anatomy: header (kicker + title + actions), body, footer. */
export function Panel({
  title,
  kicker,
  icon: Icon,
  actions,
  footer,
  children,
  className = '',
  as: Component = 'section',
  ...rest
}) {
  return (
    <Component className={`panel${className ? ` ${className}` : ''}`} {...rest}>
      {(title || actions) && (
        <header className="panel-head">
          <div className="panel-heading">
            {kicker && <span className="kicker">{kicker}</span>}
            {title && (
              <h2 className="panel-title">
                {Icon && <Icon size={16} />}
                {title}
              </h2>
            )}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {children}
      {footer && <footer className="panel-foot">{footer}</footer>}
    </Component>
  )
}
