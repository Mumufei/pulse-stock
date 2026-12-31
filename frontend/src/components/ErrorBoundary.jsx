import React from 'react'
import { AlertTriangle } from 'lucide-react'
import { Button } from './ui'

export default class ErrorBoundary extends React.Component {
  state = { error: null }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error(error, info)
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="page">
        <div className="state state-error" role="alert" data-state="error">
          <AlertTriangle size={16} />
          <div className="state-body">
            <b>页面渲染出错</b>
            <span>{String(this.state.error?.message || this.state.error)}</span>
          </div>
          <Button onClick={() => window.location.reload()}>重新加载</Button>
        </div>
      </div>
    )
  }
}
