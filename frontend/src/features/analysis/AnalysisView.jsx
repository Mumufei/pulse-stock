import React, { useState } from 'react'
import { RefreshCw, ShieldCheck, Sparkles } from 'lucide-react'
import { api } from '../../lib/api'
import { useAsync } from '../../hooks/useAsync'
import { useSymbol } from '../../context/SymbolContext'
import PageHeader from '../../components/PageHeader'
import { Badge, Button } from '../../components/ui'
import { ErrorBlock, LoadingBlock } from '../../components/StateBlock'
import { fmtAnchor } from '../../lib/format'
import M1Card from './M1Card'
import { K16Card, RuleV1Card, TextMetrics } from './FusionCards'
import { MarketSnapshotCard, TimeBoundaryCard } from './DetailCards'
import EvidenceList from './EvidenceList'
import ReportPanel from './ReportPanel'

export default function AnalysisView() {
  const { symbol } = useSymbol()
  const [anchorInput, setAnchorInput] = useState('')
  const [anchor, setAnchor] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [refreshError, setRefreshError] = useState(null)

  const analysis = useAsync(({ signal }) => api.analysis(symbol, { anchor, windowHours: 48, signal }), [symbol, anchor], {
    cacheKey: `analysis:${symbol}:${anchor}`,
  })
  const m1 = useAsync(({ signal }) => api.m1(symbol, { signal }), [symbol], { cacheKey: `m1:${symbol}` })

  const data = analysis.data
  const meta = data?.meta || {}
  const fusion = data?.fusion || {}
  const kit16 = data?.kit16 || null
  const assertions = data?.assertions || {}
  const market = data?.market || {}
  const text = data?.text || {}
  const textWindow = text.window || {}
  const counts = text.counts || {}
  const items = text.items || []
  const daily = market.daily_context || {}
  const textView = kit16
    ? {
        S_ext: kit16.S_ext_model,
        I_ext: kit16.I_ext_model,
        D_ext: kit16.D_ext_model,
        n_items: kit16.text_n_model,
        n_positive: 0,
        n_negative: 0,
        n_neutral: 0,
      }
    : textWindow

  const refresh = async () => {
    setRefreshing(true)
    setRefreshError(null)
    try {
      analysis.mutate(await api.refreshAnalysis(symbol, { anchor, windowHours: 48, limit: 10 }))
    } catch (error) {
      setRefreshError(error)
    } finally {
      setRefreshing(false)
    }
  }

  return (
    <div className="page analysis-page" data-ready={data ? 'analysis' : undefined}>
      <PageHeader
        kicker="综合研判 · 阶段四"
        title="综合研判"
        subtitle={data ? `${meta.name || symbol} · ${meta.code || ''}` : undefined}
        meta={
          data ? (
            <>
              <span>锚点 {fmtAnchor(meta.anchor_ts)}</span>
              <span className="sep">·</span>
              <span>回看 {meta.window_hours || 48} 小时</span>
              <span className="sep">·</span>
              <span>30 分钟 K 线</span>
              <span className="sep">·</span>
              <span>{meta.calendar_source || '交易日历'}</span>
            </>
          ) : undefined
        }
        badges={
          data ? (
            <>
              <Badge tone={assertions.no_future_items_used ? 'ok' : 'warn'} icon={ShieldCheck}>
                无未来信息断言 {assertions.no_future_items_used ? '通过' : '未通过'}
              </Badge>
              {kit16 && (
                <Badge tone="ok" icon={Sparkles}>
                  K=16 快照已接入
                </Badge>
              )}
            </>
          ) : undefined
        }
        actions={
          <>
            <form
              className="anchor-form"
              onSubmit={event => {
                event.preventDefault()
                setAnchor(anchorInput.trim())
              }}
            >
              <label className="field">
                <span>决策时点</span>
                <input
                  value={anchorInput}
                  onChange={event => setAnchorInput(event.target.value)}
                  placeholder="留空 = 最近交易日 11:30"
                />
              </label>
              <Button type="submit" size="sm">
                应用锚点
              </Button>
            </form>
            <Button
              size="sm"
              icon={RefreshCw}
              className={refreshing ? 'is-busy' : ''}
              onClick={refresh}
              disabled={refreshing || analysis.loading}
              title="会抓取三个来源并做时间对齐"
            >
              {refreshing ? '抓取并研判中…' : '抓取最新情报并研判'}
            </Button>
          </>
        }
      />

      <ErrorBlock error={refreshError || (analysis.error && !data ? analysis.error : null)} onRetry={analysis.reload} />
      {analysis.loading && !data && <LoadingBlock rows={6} text="正在对齐 30 分钟行情、场外情报并生成研判…" />}

      {data && (
        <>
          <section className="conclusion" aria-label="结论区">
            <M1Card resource={m1} />
            <div className="conclusion-side">
              <K16Card kit16={kit16} />
              <RuleV1Card fusion={fusion} />
            </div>
            <TextMetrics view={textView} kit16={kit16} />
          </section>

          <div className="analysis-pair">
            <TimeBoundaryCard meta={meta} assertions={assertions} counts={counts} daily={daily} />
            <MarketSnapshotCard
              anchorBar={market.anchor_bar || {}}
              intraday={market.intraday || {}}
              indicators={market.indicators || {}}
              dailyStats={daily.stats_20d || {}}
              dailyFeatures={daily.features || {}}
              signals={market.signals || []}
            />
          </div>

          <EvidenceList items={items} hasNews={(textWindow.n_items || 0) > 0} />
          <ReportPanel report={data.report_md} meta={meta} />
        </>
      )}

      {!data && !analysis.loading && !analysis.error && (
        <div className="state state-empty">
          <Sparkles size={16} />
          <span>选择“综合研判”后会按最近交易日 11:30 自动生成分析。</span>
        </div>
      )}
    </div>
  )
}
