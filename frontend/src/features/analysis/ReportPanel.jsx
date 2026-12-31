import React, { useState } from 'react'
import { Check, Copy, FileText } from 'lucide-react'
import { Panel } from '../../components/Panel'
import { Button } from '../../components/ui'
import { ErrorBlock } from '../../components/StateBlock'
import Markdown from '../../lib/markdown'
import { fmtDateTime } from '../../lib/format'

export default function ReportPanel({ report, meta }) {
  const [copied, setCopied] = useState(false)
  const [copyError, setCopyError] = useState(null)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(report)
      setCopyError(null)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      setCopyError('浏览器未允许复制，请手动选择报告文本')
    }
  }

  return (
    <Panel
      title="系统自动生成 · 场内外综合分析"
      kicker="自动报告"
      icon={FileText}
      actions={
        <Button size="sm" icon={copied ? Check : Copy} onClick={copy}>
          {copied ? '已复制' : '复制报告'}
        </Button>
      }
    >
      {copyError && <ErrorBlock error={copyError} />}
      <div className="report">
        <Markdown text={report} />
      </div>
      <footer className="panel-foot">
        snapshot：{meta.snapshot_hash} · 规则版本：{meta.methods?.quant} · 生成于 {fmtDateTime(meta.generated_at)}
      </footer>
    </Panel>
  )
}
