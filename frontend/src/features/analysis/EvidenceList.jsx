import React from 'react'
import { ExternalLink, Newspaper } from 'lucide-react'
import { Panel } from '../../components/Panel'
import { Tag } from '../../components/ui'
import { EmptyBlock } from '../../components/StateBlock'
import { fmtDateTime, isNum } from '../../lib/format'
import { signalTone } from '../../lib/tone'

const fmt = (value, digits = 2) => (isNum(value) ? value.toFixed(digits) : '—')
const signed = (value, digits = 2) => (isNum(value) ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}` : '—')
const contentKind = kind => (kind === 'full_text' ? '公告全文' : kind === 'summary' ? '新闻摘要' : '搜索片段')
const polarityTone = value => {
  const tone = signalTone(value)
  return tone === 'bull' ? 'up' : tone === 'bear' ? 'down' : undefined
}

export default function EvidenceList({ items, hasNews }) {
  return (
    <Panel
      title="场外情报证据"
      kicker="按权重排序"
      icon={Newspaper}
      actions={hasNews ? <Tag>{items.length} 条纳入</Tag> : <Tag tone="warn">窗口内暂无可用情报</Tag>}
    >
      {items.length ? (
        <ol className="evidence-list">
          {items.map((item, index) => (
            <li className="evidence" key={item.content_hash || index}>
              <span className="evidence-rank">{index + 1}</span>
              <div className="evidence-main">
                <a href={item.url} target="_blank" rel="noreferrer" className="evidence-title">
                  {item.title} <ExternalLink size={12} />
                </a>
                <div className="evidence-meta">
                  <span>{item.source}</span>
                  <span>发布 {fmtDateTime(item.published_at)}</span>
                  <span>可用 {fmtDateTime(item.available_at)}</span>
                  <span>{contentKind(item.content_kind)}</span>
                </div>
                <div className="evidence-tags">
                  <Tag tone={polarityTone(item.polarity_score)}>{item.event_label}</Tag>
                  <span>极性 {signed(item.polarity_score)}</span>
                  <span>强度 {fmt(item.impact_intensity)}</span>
                  <span>置信 {fmt(item.confidence)}</span>
                  <span>权重 {fmt(item.weight, 3)}</span>
                  <span>衰减 {fmt(item.decay)}</span>
                </div>
                <blockquote className="evidence-span">{item.evidence_span}</blockquote>
              </div>
            </li>
          ))}
        </ol>
      ) : (
        <EmptyBlock icon={Newspaper} title="没有在时间窗口内通过相关性过滤与去重的情报">
          可点击右上角“抓取最新情报并研判”更新场外情报后重试。
        </EmptyBlock>
      )}
    </Panel>
  )
}
