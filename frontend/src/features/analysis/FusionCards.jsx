import React from 'react'
import { Badge, Details, KeyValue, Metric } from '../../components/ui'
import { EmptyBlock } from '../../components/StateBlock'
import { fmtAnchor, isNum } from '../../lib/format'
import { signalTone } from '../../lib/tone'

const fmt = (value, digits = 3) => (isNum(value) ? value.toFixed(digits) : '—')
const signed = (value, digits = 3) => (isNum(value) ? `${value > 0 ? '+' : ''}${value.toFixed(digits)}` : '—')
const directionTone = direction => (direction === '偏多' ? 'bull' : direction === '偏空' ? 'bear' : 'neutral')

/** Online primary fusion (KiT K=16 snapshot). */
export function K16Card({ kit16 }) {
  if (!kit16) {
    return (
      <article className="card">
        <header className="card-head">
          <div>
            <span className="kicker">线上主判断</span>
            <h2>K=16 融合</h2>
          </div>
        </header>
        <EmptyBlock>当前响应未包含 K=16 快照。</EmptyBlock>
      </article>
    )
  }

  return (
    <article className="card k16">
      <header className="card-head">
        <div>
          <span className="kicker">线上主判断</span>
          <h2>K=16 融合</h2>
        </div>
        <Badge tone={kit16.is_exact ? 'ok' : 'warn'}>
          {kit16.is_exact ? '精确匹配锚点' : `最新可用快照 · 差 ${kit16.stale_days} 天`}
        </Badge>
      </header>
      <div className={`verdict ${directionTone(kit16.direction)}`}>
        <div className="verdict-num">{fmt(kit16.p_fusion, 3)}</div>
        <div className="verdict-side">
          <strong>{kit16.direction || '—'}</strong>
          <small>P_fusion · 校准后 {fmt(kit16.p_calibrated, 3)}</small>
        </div>
      </div>
      <p className="card-note">
        快照 {fmtAnchor(kit16.used_anchor_ts)} ·{' '}
        {kit16.is_fallback ? '本股票属于 113 只 unknown fallback' : '本股票属于 187 只原生 KiT instrument'} · 快照不参与实时规则保底版。
      </p>
      <Details summary="参数明细">
        <KeyValue
          items={[
            ['Z_in', signed(kit16.z_in)],
            ['Z_ext', signed(kit16.z_ext)],
            ['vol_gate', fmt(kit16.vol_gate)],
            ['μ_ret', fmt(kit16.kit_ret_mean, 6)],
            ['σ_vol', fmt(kit16.kit_realized_vol, 6)],
            ['P_up', fmt(kit16.kit_p_up)],
            ['q25', fmt(kit16.kit_q25, 4)],
            ['q50', fmt(kit16.kit_q50, 4)],
            ['q75', fmt(kit16.kit_q75, 4)],
            ['S_ext', signed(kit16.S_ext_model)],
            ['I_ext', fmt(kit16.I_ext_model)],
            ['D_ext', fmt(kit16.D_ext_model)],
            ['文本条数', kit16.text_n_model ?? '—'],
          ]}
        />
      </Details>
    </article>
  )
}

/** Real-time rule-based baseline (rule-v1). */
export function RuleV1Card({ fusion }) {
  return (
    <article className="card rule">
      <header className="card-head">
        <div>
          <span className="kicker">实时保底参照</span>
          <h2>rule-v1 规则版</h2>
        </div>
      </header>
      <div className={`verdict ${directionTone(fusion.direction)}`}>
        <div className="verdict-num">{fmt(fusion.csi, 1)}</div>
        <div className="verdict-side">
          <strong>{fusion.direction || '—'}</strong>
          <small>CSI 未校准，不是上涨概率</small>
        </div>
      </div>
      <p className="card-note">
        {fusion.consistency} {fusion.proxy_note}
      </p>
      <Details summary="参数明细">
        <KeyValue
          items={[
            ['Z_in', signed(fusion.z_in)],
            ['Z_ext', signed(fusion.z_ext)],
            ['Z', signed(fusion.z)],
            ['盘面方向', fusion.market_direction || '—'],
            ['场外方向', fusion.news_direction || '—'],
          ]}
        />
        <p className="card-note">{fusion.disclaimer}</p>
      </Details>
    </article>
  )
}

/** Off-market text quantification for the current window. */
export function TextMetrics({ view, kit16 }) {
  return (
    <div className="text-metrics">
      <span className="kicker">场外文本量化 · {kit16 ? 'K16 快照' : 'rule-v1 窗口'}</span>
      <div className="text-metrics-grid">
        <Metric
          label={`整体情绪 S_ext${kit16 ? '（K16）' : ''}`}
          value={signed(view.S_ext, 3)}
          sub="加权平均极性（利好为正）"
          tone={signalTone(view.S_ext)}
          mono
        />
        <Metric label={`事件影响 I_ext${kit16 ? '（K16）' : ''}`} value={fmt(view.I_ext, 3)} sub="加权平均影响强度" mono />
        <Metric label={`多空分歧 D_ext${kit16 ? '（K16）' : ''}`} value={fmt(view.D_ext, 3)} sub="极性加权标准差" mono />
        <Metric
          label={kit16 ? 'K16 文本条数' : '纳入情报'}
          value={view.n_items ?? 0}
          sub={
            kit16
              ? 'K16 快照文本条数'
              : `利多 ${view.n_positive ?? 0} · 利空 ${view.n_negative ?? 0} · 中性 ${view.n_neutral ?? 0}`
          }
        />
      </div>
    </div>
  )
}
