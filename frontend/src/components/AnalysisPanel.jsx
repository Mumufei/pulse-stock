import React, { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, Check, CheckCircle2, Copy, ExternalLink, RefreshCw, ShieldCheck, Sparkles } from 'lucide-react'
import { api } from '../api'
import { fmtDateTime, fmtPct, fmtPrice, fmtSigned } from '../format'
import M1Panel from './M1Panel'

const num = (value, digits = 2) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'

const signed = (value, digits = 3) =>
  typeof value === 'number' && Number.isFinite(value) ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}` : '—'

const anchorText = value => (value ? String(value).replace('T', ' ').slice(0, 16) : '—')

const toneClass = value => value > 0.1 ? 'bull' : value < -0.1 ? 'bear' : 'neutral'

export default function AnalysisPanel({ symbol }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [anchorInput, setAnchorInput] = useState('')
  const [appliedAnchor, setAppliedAnchor] = useState('')
  const [copied, setCopied] = useState(false)

  const load = useCallback(async (refresh = false) => {
    if (!symbol) return
    if (refresh) setRefreshing(true)
    else setLoading(true)
    setError('')
    try {
      const result = refresh
        ? await api.refreshAnalysis(symbol, { anchor: appliedAnchor, windowHours: 48, limit: 10 })
        : await api.analysis(symbol, { anchor: appliedAnchor, windowHours: 48 })
      setData(result)
    } catch (err) {
      setError(err.message || '综合研判加载失败')
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [symbol, appliedAnchor])

  useEffect(() => {
    load(false)
  }, [load])

  const applyAnchor = event => {
    event.preventDefault()
    setAppliedAnchor(anchorInput.trim())
  }

  const copyReport = async () => {
    if (!data?.report_md) return
    try {
      await navigator.clipboard.writeText(data.report_md)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      setError('浏览器未允许复制，请手动选择报告文本')
    }
  }

  const meta = data?.meta || {}
  const fusion = data?.fusion || {}
  const kit16 = data?.kit16 || null
  const market = data?.market || {}
  const text = data?.text || {}
  const window = text.window || {}
  const counts = text.counts || {}
  const assertions = data?.assertions || {}
  const anchorBar = market.anchor_bar || {}
  const intraday = market.intraday || {}
  const daily = market.daily_context || {}
  const dailyStats = daily.stats_20d || {}
  const dailyFeatures = daily.features || {}
  const indicators = market.indicators || {}
  const items = text.items || []
  const hasNews = (window.n_items || 0) > 0
  const textView = kit16 ? {
    S_ext: kit16.S_ext_model,
    I_ext: kit16.I_ext_model,
    D_ext: kit16.D_ext_model,
    n_items: kit16.text_n_model,
    n_positive: 0,
    n_negative: 0,
    n_neutral: 0,
  } : window

  return (
    <section className="analysis-page">
      <div className="panel analysis-hero">
        <div>
          <span className="eyebrow">STAGE 4 · MULTIMODAL FUSION</span>
          <h1>
            综合研判 <small>{meta.name || symbol} · {meta.code || ''}</small>
          </h1>
          <p>
            30 分钟 K 线 · 实时数据锚点 {anchorText(meta.anchor_ts)} · 回看 {meta.window_hours || 48} 小时 · {kit16 ? `K16 主判断快照 ${anchorText(kit16.used_anchor_ts)} · ` : ''}{meta.calendar_source || '交易日历'}
          </p>
          <form className="analysis-anchor-form" onSubmit={applyAnchor}>
            <label htmlFor="analysis-anchor">决策时点（留空 = 最近交易日 11:30）</label>
            <input
              id="analysis-anchor"
              value={anchorInput}
              onChange={event => setAnchorInput(event.target.value)}
              placeholder="例如 2026-12-18 11:30"
            />
            <button type="submit" className="ghost-button">应用锚点</button>
          </form>
        </div>
        <div className="analysis-hero-actions">
          <span className={`analysis-badge ${assertions.no_future_items_used ? 'ok' : 'warn'}`}>
            <ShieldCheck size={14} /> 无未来信息断言 {assertions.no_future_items_used ? '通过' : '未通过'}
          </span>
          {kit16 && (
            <span className="analysis-badge ok">
              <Sparkles size={14} /> K=16 快照已接入
            </span>
          )}
          <button className="ghost-button" type="button" onClick={() => load(true)} disabled={refreshing || loading}>
            <RefreshCw size={14} className={refreshing ? 'spin' : ''} />
            {refreshing ? '抓取并研判中…' : '抓取最新情报并研判'}
          </button>
          <small>需要更新场外情报时点击；会抓取三个来源并做时间对齐。</small>
        </div>
      </div>

      {error && (
        <div className="panel analysis-error">
          <AlertTriangle size={15} /> {error}
        </div>
      )}

      {loading && !data && (
        <div className="panel analysis-loading">
          <span className="loader-dot" /> 正在对齐 30 分钟行情、场外情报并生成研判…
        </div>
      )}

      {data && (
        <>
          <div className="analysis-summary-grid">
            <div className={`fusion-card primary ${kit16 ? (kit16.direction === '偏多' ? 'bull' : kit16.direction === '偏空' ? 'bear' : '') : (fusion.direction === '偏多' ? 'bull' : fusion.direction === '偏空' ? 'bear' : '')}`}>
              <span className="eyebrow">{kit16 ? 'KIT K=16 · PRIMARY FUSION' : 'COMPOSITE SENTIMENT INDEX'}</span>
              <div className="fusion-score">{kit16 ? num(kit16.p_fusion, 3) : num(fusion.csi, 1)}</div>
              <strong>{kit16 ? kit16.direction : (fusion.direction || '—')}</strong>
              <small>{kit16 ? `P_fusion · 校准后 ${num(kit16.p_calibrated, 3)}` : 'CSI 未校准，不是上涨概率'}</small>
            </div>
            <div className="metric-card">
              <span>整体情绪 S_ext {kit16 ? '（K16 快照）' : ''}</span>
              <strong className={toneClass(textView.S_ext)}>{signed(textView.S_ext, 3)}</strong>
              <small>加权平均极性（利好为正）</small>
            </div>
            <div className="metric-card">
              <span>事件影响 I_ext {kit16 ? '（K16 快照）' : ''}</span>
              <strong>{num(textView.I_ext, 3)}</strong>
              <small>加权平均影响强度</small>
            </div>
            <div className="metric-card">
              <span>多空分歧 D_ext {kit16 ? '（K16 快照）' : ''}</span>
              <strong>{num(textView.D_ext, 3)}</strong>
              <small>极性加权标准差</small>
            </div>
            <div className="metric-card">
              <span>{kit16 ? 'K16 文本条数' : '纳入情报'}</span>
              <strong>{textView.n_items ?? 0}</strong>
              <small>{kit16 ? 'K16 快照文本条数' : `利多 ${window.n_positive ?? 0} · 利空 ${window.n_negative ?? 0} · 中性 ${window.n_neutral ?? 0}`}</small>
            </div>
          </div>

          {kit16 && (
            <div className="panel analysis-verdict">
              <div>
                <span className="eyebrow">PRIMARY FUSION VERDICT · KIT K=16</span>
                <h2>K=16 主判断 <small>最新快照 {anchorText(kit16.used_anchor_ts)} · {kit16.is_exact ? '精确匹配锚点' : `最新可用快照（差 ${kit16.stale_days} 天）`}</small></h2>
                <p>
                  P_fusion {num(kit16.p_fusion, 3)}（校准 {num(kit16.p_calibrated, 3)}） · Z_in {signed(kit16.z_in, 3)} + Z_ext {signed(kit16.z_ext, 3)} · vol_gate {num(kit16.vol_gate, 3)}
                </p>
                <p className="analysis-small">
                  μ_ret {num(kit16.kit_ret_mean, 6)} · σ_vol {num(kit16.kit_realized_vol, 6)} · P_up {num(kit16.kit_p_up, 3)} · q25/q50/q75 {num(kit16.kit_q25, 4)} / {num(kit16.kit_q50, 4)} / {num(kit16.kit_q75, 4)}
                </p>
              </div>
              <p className="analysis-note">
                300 只完整思路一的离线 K=16 快照（K=16，steps=4，q25/q75）；{kit16.is_fallback ? '本股票属于 113 只 unknown fallback' : '本股票属于 187 只原生 KiT instrument'}。快照不参与上方实时规则保底版；仅供课程研究，不构成投资建议。
              </p>
            </div>
          )}

          <M1Panel symbol={symbol} />

          <div className="panel analysis-verdict">
            <div>
              <span className="eyebrow">RULE-V1 BASELINE · 实时保底参照</span>
              <h2>{fusion.direction} <small>{fusion.consistency}</small></h2>
              <p>
                Z_in {signed(fusion.z_in, 3)}（盘面状态代理） + Z_ext {signed(fusion.z_ext, 3)}（场外贡献） = Z {signed(fusion.z, 3)}
              </p>
            </div>
            <p className="analysis-note">{fusion.proxy_note} {fusion.disclaimer}</p>
          </div>

          <div className="analysis-two-col">
            <div className="panel analysis-card">
              <span className="eyebrow">TIME BOUNDARY</span>
              <h2><ShieldCheck size={16} /> 时间对齐与数据边界</h2>
              <ul className="analysis-checks">
                <li className={assertions.all_published_le_anchor ? 'ok' : 'bad'}>
                  {assertions.all_published_le_anchor ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />} published_at ≤ anchor
                </li>
                <li className={assertions.all_available_le_anchor ? 'ok' : 'bad'}>
                  {assertions.all_available_le_anchor ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />} available_at ≤ anchor
                </li>
                <li className={assertions.kline_all_closed_le_anchor ? 'ok' : 'bad'}>
                  {assertions.kline_all_closed_le_anchor ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />} K 线收盘 ≤ anchor
                </li>
              </ul>
              <p className="analysis-small">
                扫描库存 {counts.stored ?? 0} 条 → 时间可用 {counts.eligible_time ?? 0} 条 → 相关性过滤后 {(counts.eligible_time ?? 0) - (counts.irrelevant ?? 0)} 条 → 跨源去重后 {counts.used ?? 0} 条。
              </p>
              <p className="analysis-small">
                排除：晚于锚点 {counts.future_relative_to_anchor ?? 0} · 窗口外 {counts.outside_window ?? 0} · 时间缺失 {counts.missing_published_at ?? 0} · 相关性不足 {counts.irrelevant ?? 0} · 跨源重复 {counts.deduped ?? 0}
              </p>
              <p className="analysis-small">
                K 线：30 分钟 {meta.anchor_bar_count ?? 0} 根，最后 {anchorText(meta.kline_last_bar_ts)}；日线背景截至 {daily.as_of || '—'}。
              </p>
            </div>

            <div className="panel analysis-card">
              <span className="eyebrow">MARKET SNAPSHOT</span>
              <h2>场内盘面（截至 {anchorText(anchorBar.time)}）</h2>
              <div className="analysis-quote-row">
                <strong>{fmtPrice(anchorBar.close)}</strong>
                <span className={anchorBar.change_pct >= 0 ? 'up' : 'down'}>{fmtPct(anchorBar.change_pct)}</span>
                <span>开 {fmtPrice(anchorBar.open)} · 高 {fmtPrice(anchorBar.high)} · 低 {fmtPrice(anchorBar.low)}</span>
              </div>
              <p className="analysis-small">
                当日跳空 {fmtSigned(intraday.gap_pct, 2)}% · 相对昨收 {fmtSigned(intraday.morning_return_pct, 2)}% · 日内区间 {num(intraday.day_range_pct, 2)}% · 量比 {num(anchorBar.volume_ratio, 2)}
              </p>
              <p className="analysis-small">
                MA5 {num(indicators.ma5, 2)} · MA20 {num(indicators.ma20, 2)} · MA60 {num(indicators.ma60, 2)} · MACD DIF {num(indicators.dif, 4)} / DEA {num(indicators.dea, 4)} · RSI6 {num(indicators.rsi6, 2)}
              </p>
              <p className="analysis-small">
                日线：20 日收益 {fmtSigned(dailyFeatures.return_20d_pct, 2)}% · 20 日年化波动 {num(dailyFeatures.volatility_20d_annualized_pct, 2)}% · 上涨占比 {num(dailyFeatures.up_ratio_20d_pct, 1)}% · 60 日最大回撤 {fmtSigned(dailyFeatures.max_drawdown_60d_pct, 2)}%
              </p>
              <p className="analysis-small">
                盘面状态代理：μ_ret {num(dailyStats.mu_ret, 6)} · σ_vol {num(dailyStats.sigma_vol, 6)} · P_up {num(dailyStats.p_up, 3)} · Z_in {signed(dailyStats.z_in, 3)}（近 20 个交易日日线）
              </p>
              <div className="analysis-tags">
                {(market.signals || []).slice(0, 5).map(signal => (
                  <span key={signal.indicator + signal.label} className="analysis-tag">{signal.label}</span>
                ))}
              </div>
            </div>
          </div>

          <div className="panel analysis-evidence">
            <div className="analysis-section-head">
              <div>
                <span className="eyebrow">EVIDENCE CHAIN</span>
                <h2>场外情报证据（按权重排序）</h2>
              </div>
              {hasNews ? <span className="analysis-small">共 {items.length} 条纳入</span> : <span className="analysis-warning">窗口内暂无可用情报，请点击右上角“抓取最新情报并研判”</span>}
            </div>
            {items.length > 0 ? (
              <div className="evidence-list">
                {items.map((item, index) => (
                  <article className="evidence-item" key={item.content_hash || index}>
                    <div className="evidence-rank">{index + 1}</div>
                    <div className="evidence-main">
                      <a href={item.url} target="_blank" rel="noreferrer" className="evidence-title">
                        {item.title} <ExternalLink size={12} />
                      </a>
                      <div className="evidence-meta">
                        <span>{item.source}</span>
                        <span>发布 {fmtDateTime(item.published_at)}</span>
                        <span>可用 {fmtDateTime(item.available_at)}</span>
                        <span>{item.content_kind === 'full_text' ? '公告全文' : item.content_kind === 'summary' ? '新闻摘要' : '搜索片段'}</span>
                      </div>
                      <div className="evidence-tags">
                        <span className={`analysis-tag ${toneClass(item.polarity_score)}`}>{item.event_label}</span>
                        <span>极性 {signed(item.polarity_score, 2)}</span>
                        <span>强度 {num(item.impact_intensity, 2)}</span>
                        <span>置信 {num(item.confidence, 2)}</span>
                        <span>权重 {num(item.weight, 3)}</span>
                        <span>衰减 {num(item.decay, 2)}</span>
                      </div>
                      <blockquote className="evidence-span">{item.evidence_span}</blockquote>
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              <div className="analysis-empty">没有在时间窗口内通过相关性过滤与去重的情报。</div>
            )}
          </div>

          <div className="panel analysis-report-panel">
            <div className="analysis-section-head">
              <div>
                <span className="eyebrow">AUTO-GENERATED REPORT</span>
                <h2>系统自动生成 · 场内外综合分析</h2>
              </div>
              <button type="button" className="ghost-button" onClick={copyReport}>
                {copied ? <Check size={14} /> : <Copy size={14} />} {copied ? '已复制' : '复制报告'}
              </button>
            </div>
            <pre className="analysis-report">{data.report_md}</pre>
            <p className="analysis-small">
              snapshot：{meta.snapshot_hash} · 规则版本：{meta.methods?.quant} · 生成于 {fmtDateTime(meta.generated_at)}
            </p>
          </div>
        </>
      )}

      {!data && !loading && !error && (
        <div className="panel analysis-loading">
          <Sparkles size={16} /> 选择“综合研判”后会按最近交易日 11:30 自动生成分析。
        </div>
      )}
    </section>
  )
}
