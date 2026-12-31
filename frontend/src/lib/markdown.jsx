/* Minimal, dependency-free Markdown renderer for the auto-generated report.
   Supports headings, blockquotes, bullet / ordered lists, tables, code fences,
   paragraphs and inline bold / code / links. Renders React elements only, so
   the report text is always escaped. */
import React from 'react'

const INLINE = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)\s]+\))/g
const SAFE_LINK = /^(https?:\/\/|\/|#)/

function renderInline(text, key = 'i') {
  const nodes = []
  let last = 0
  let match
  let index = 0
  INLINE.lastIndex = 0
  while ((match = INLINE.exec(text))) {
    if (match.index > last) nodes.push(text.slice(last, match.index))
    const token = match[0]
    const tokenKey = `${key}-${index++}`
    if (token.startsWith('**')) {
      nodes.push(<strong key={tokenKey}>{token.slice(2, -2)}</strong>)
    } else if (token.startsWith('`')) {
      nodes.push(<code key={tokenKey}>{token.slice(1, -1)}</code>)
    } else {
      const link = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(token)
      if (link && SAFE_LINK.test(link[2])) {
        const external = link[2].startsWith('http')
        nodes.push(
          <a key={tokenKey} href={link[2]} {...(external ? { target: '_blank', rel: 'noreferrer' } : {})}>
            {link[1]}
          </a>,
        )
      } else {
        nodes.push(token)
      }
    }
    last = INLINE.lastIndex
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

const isBlockStart = line => /^(#{1,6}\s|>\s?|[-*]\s|\d+\.\s|```|\|)/.test(line)

export default function Markdown({ text }) {
  const lines = String(text || '').split(/\r?\n/)
  const blocks = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const key = blocks.length

    if (!line.trim()) {
      i += 1
      continue
    }

    if (/^```/.test(line)) {
      const code = []
      i += 1
      while (i < lines.length && !/^```/.test(lines[i])) code.push(lines[i++])
      i += 1
      blocks.push(
        <pre className="md-code" key={key}>
          <code>{code.join('\n')}</code>
        </pre>,
      )
      continue
    }

    const heading = /^(#{1,6})\s+(.*)$/.exec(line)
    if (heading) {
      const Tag = `h${Math.min(heading[1].length, 4)}`
      blocks.push(<Tag key={key}>{renderInline(heading[2], `h${key}`)}</Tag>)
      i += 1
      continue
    }

    if (/^>\s?/.test(line)) {
      const quote = []
      while (i < lines.length && /^>\s?/.test(lines[i])) quote.push(lines[i++].replace(/^>\s?/, ''))
      blocks.push(
        <blockquote key={key}>
          {quote.map((item, index) => (
            <p key={index}>{renderInline(item, `q${key}-${index}`)}</p>
          ))}
        </blockquote>,
      )
      continue
    }

    if (/^[-*]\s+/.test(line)) {
      const items = []
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) items.push(lines[i++].replace(/^[-*]\s+/, ''))
      blocks.push(
        <ul key={key}>
          {items.map((item, index) => (
            <li key={index}>{renderInline(item, `u${key}-${index}`)}</li>
          ))}
        </ul>,
      )
      continue
    }

    if (/^\d+\.\s+/.test(line)) {
      const items = []
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) items.push(lines[i++].replace(/^\d+\.\s+/, ''))
      blocks.push(
        <ol key={key}>
          {items.map((item, index) => (
            <li key={index}>{renderInline(item, `o${key}-${index}`)}</li>
          ))}
        </ol>,
      )
      continue
    }

    if (/^\|/.test(line) && i + 1 < lines.length && /^\|\s*[-:]/.test(lines[i + 1])) {
      const cells = row => row.replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim())
      const head = cells(lines[i])
      i += 2
      const rows = []
      while (i < lines.length && /^\|/.test(lines[i])) rows.push(cells(lines[i++]))
      blocks.push(
        <div className="md-table-wrap" key={key}>
          <table className="md-table">
            <thead>
              <tr>
                {head.map((cell, index) => (
                  <th key={index}>{renderInline(cell, `th${key}-${index}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex}>{renderInline(cell, `td${key}-${rowIndex}-${cellIndex}`)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      )
      continue
    }

    const paragraph = []
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) paragraph.push(lines[i++])
    blocks.push(
      <p key={key}>
        {paragraph.map((item, index) => (
          <React.Fragment key={index}>
            {index > 0 && <br />}
            {renderInline(item, `p${key}-${index}`)}
          </React.Fragment>
        ))}
      </p>,
    )
  }

  return <div className="md">{blocks}</div>
}
