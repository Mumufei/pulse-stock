import React, { useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Building2,
  Clock,
  Gauge,
  Globe2,
  Layers,
  MapPin,
} from 'lucide-react'
import { Panel } from '../../components/Panel'
import { Details, KeyValue, Segmented, Tag } from '../../components/ui'
import { BoundaryBlock, EmptyBlock, PanelContent } from '../../components/StateBlock'
import { fmtMoney, fmtPct, fmtPrice, fmtRatio, isNum } from '../../lib/format'
import { dirTone } from '../../lib/tone'
import MoneyFlowChart from './charts/MoneyFlowChart'
import CompareChart from './charts/CompareChart'

const COMPARE_RANGES = ['3M', '6M', '1Y', '2Y']
const SECTOR_TABS = [
  ['gainers', '涨幅领先'],
  ['inflow', '主力净流入'],
  ['losers', '领跌'],
]

export function TechnicalPanel({ resource }) {
  const { data, loading, error, reload } = resource
  const latest = data?.indicators?.latest
  const signals = data?.indicators?.signals || []
  const groups = latest
    ? [
        { title: '均线 MA', items: [['MA5', latest.ma5], ['MA10', latest.ma10], ['MA20', latest.ma20], ['MA60', latest.ma60]] },
        { title: '布林带 BOLL', items: [['上轨', latest.boll_upper], ['中轨', latest.boll_mid], ['下轨', latest.boll_lower]] },
        { title: 'MACD (12,26,9)', items: [['DIF', latest.dif], ['DEA', latest.dea], ['柱', latest.macd]] },
        { title: 'RSI', items: [['RSI6', latest.rsi6], ['RSI12', latest.rsi12], ['RSI24', latest.rsi24]] },
      ]
    : []

  return (
    <Panel
      title="技术指标"
      kicker="日线 · 近 6 个月"
      icon={Gauge}
      actions={data?.indicators?.as_of ? <Tag>{data.indicators.as_of}</Tag> : null}
      data-ready={latest ? 'technical' : undefined}
    >
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!latest} emptyText="暂无指标数据">
        <div className="ind-groups">
          {groups.map(group => (
            <div className="ind-group" key={group.title}>
              <span className="ind-title">{group.title}</span>
              <KeyValue items={group.items.map(([label, value]) => [label, fmtPrice(value, label.startsWith('RSI') ? 1 : 3)])} />
            </div>
          ))}
        </div>
        {signals.length > 0 && (
          <ul className="signals">
            {signals.map((signal, index) => (
              <li className={`signal tone-${signal.tone}`} key={`${signal.indicator}-${signal.label}-${index}`}>
                <span className="signal-dot" />
                <div>
                  <strong>{signal.label}</strong>
                  <small>
                    {signal.indicator} · {signal.detail}
                  </small>
                </div>
              </li>
            ))}
          </ul>
        )}
        <footer className="panel-foot">基于日线（近 6 个月）计算；MACD 柱按通达信口径 2 × (DIF − DEA)。</footer>
      </PanelContent>
    </Panel>
  )
}

export function FeaturePanel({ resource }) {
  const { data, loading, error, reload } = resource
  const features = data?.features
  const returnRows = features
    ? [
        ['近 1 日', features.return_1d_pct],
        ['近 5 日', features.return_5d_pct],
        ['近 20 日', features.return_20d_pct],
        ['近 60 日', features.return_60d_pct],
      ]
    : []
  const quantiles = features
    ? [features.price_q05, features.price_q25, features.price_median, features.price_q75, features.price_q95]
    : []
  const hasQuantiles = quantiles.every(isNum) && quantiles[4] > quantiles[0]
  const span = hasQuantiles ? quantiles[4] - quantiles[0] : 1

  return (
    <Panel
      title="盘面量化特征"
      kicker="历史统计 · 非预测"
      icon={BarChart3}
      actions={features ? <Tag>近 {features.bars} 根日线</Tag> : null}
    >
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!features} emptyText="暂无量化特征">
        {features && (
          <>
            <KeyValue
              items={returnRows.map(([label, value]) => [label, fmtPct(value), dirTone(value)])}
              className="feature-returns"
            />
            <KeyValue
              items={[
                ['20 日年化波动', fmtRatio(features.volatility_20d_annualized_pct)],
                ['20 日上涨占比', fmtRatio(features.up_ratio_20d_pct)],
                ['60 日最大回撤', fmtPct(features.max_drawdown_60d_pct), dirTone(features.max_drawdown_60d_pct)],
                ['5 日均换手率', fmtRatio(features.avg_turnover_5d_pct)],
              ]}
            />
            {hasQuantiles && (
              <div className="quantile">
                <div className="quantile-head">
                  <span>近 {features.price_window} 日价格分布</span>
                  <span>q05–q95</span>
                </div>
                <div className="quantile-track">
                  <span className="quantile-fill" />
                  <span
                    className="quantile-box"
                    style={{
                      left: `${((quantiles[1] - quantiles[0]) / span) * 100}%`,
                      width: `${((quantiles[3] - quantiles[1]) / span) * 100}%`,
                    }}
                  />
                  <span className="quantile-median" style={{ left: `${((quantiles[2] - quantiles[0]) / span) * 100}%` }} />
                </div>
                <div className="quantile-labels">
                  <span>{fmtPrice(quantiles[0])}</span>
                  <span>中位 {fmtPrice(quantiles[2])}</span>
                  <span>{fmtPrice(quantiles[4])}</span>
                </div>
              </div>
            )}
            <footer className="panel-foot">
              收益、波动、上涨占比、价格范围为历史统计特征，用于后续与场外文本对齐融合，不是未来预测。
            </footer>
          </>
        )}
      </PanelContent>
    </Panel>
  )
}

function anomalyIcon(type) {
  if (type === 'limit_up') return <ArrowUpRight size={14} />
  if (type === 'limit_down') return <ArrowDownRight size={14} />
  if (type === 'volume_spike') return <BarChart3 size={14} />
  return <AlertTriangle size={14} />
}

export function AnomalyPanel({ resource, onSelect }) {
  const { data, loading, error, reload } = resource
  const anomalies = [...(data?.anomalies || [])].reverse()
  const counts = anomalies.reduce((acc, item) => {
    const key = item.type.startsWith('gap')
      ? 'gap'
      : ['big_move', 'volume_spike'].includes(item.type)
        ? item.type
        : item.type
    acc[key] = (acc[key] || 0) + 1
    return acc
  }, {})

  return (
    <Panel title="异动与涨跌停标记" kicker="近 6 个月 · 自动规则" icon={Activity} actions={<Tag>{anomalies.length} 条信号</Tag>}>
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!data} emptyText="暂无异动数据">
        <div className="anomaly-legend">
          <span className="legend-pill">
            涨停/跌停 <b>{counts.limit_up || 0}/{counts.limit_down || 0}</b>
          </span>
          <span className="legend-pill">
            异常放量 <b>{counts.volume_spike || 0}</b>
          </span>
          <span className="legend-pill">
            跳空 <b>{counts.gap || 0}</b>
          </span>
          <span className="legend-pill">
            大幅波动 <b>{counts.big_move || 0}</b>
          </span>
        </div>
        {anomalies.length ? (
          <ul className="anomaly-list">
            {anomalies.slice(0, 40).map((item, index) => (
              <li key={`${item.time}-${item.type}-${index}`}>
                <button
                  type="button"
                  className="anomaly"
                  onClick={() => onSelect?.(item.time)}
                  title="点击在 K 线图上定位该交易日"
                >
                  <span className={`anomaly-icon ${item.type}`}>{anomalyIcon(item.type)}</span>
                  <span className="anomaly-main">
                    <strong>{item.label}</strong>
                    <small>
                      {item.time} · 收盘 {fmtPrice(item.close)}
                    </small>
                  </span>
                  <span className={`anomaly-change ${dirTone(item.change_pct)}`}>{fmtPct(item.change_pct)}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyBlock>近 6 个月未检测到涨停、跌停或异常放量信号。</EmptyBlock>
        )}
        <footer className="panel-foot">
          自动标记规则：异常放量 ≥ 2× 前 5 日均量；涨跌停按板块限制判断（主板 10%、创业板/科创板 20%、北交所 30%、ST 5%）。点击异动条目可自动切换到日 K 并定位。
        </footer>
      </PanelContent>
    </Panel>
  )
}

export function SectorPanel({ resource }) {
  const { data, loading, error, reload } = resource
  const [tab, setTab] = useState('gainers')
  const rows = data?.[tab] || []
  const inflowAvailable = (data?.inflow || []).length > 0

  return (
    <Panel
      title="行业板块"
      kicker="行业指数当日表现"
      icon={Layers}
      actions={data?.source ? <Tag>{data.source.replace(' · ', ' ')}</Tag> : null}
      data-ready={data ? 'sectors' : undefined}
    >
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!data} emptyText="暂无板块数据">
        {data && (
          <>
            <Segmented
              tabs
              label="板块榜单"
              value={tab}
              onChange={setTab}
              options={SECTOR_TABS.map(([value, label]) => ({
                value,
                label,
                disabled: value === 'inflow' && !inflowAvailable,
                title: value === 'inflow' && !inflowAvailable ? '当前备用源不提供板块资金流' : undefined,
              }))}
            />
            {rows.length ? (
              <ol className="sector-list">
                {rows.slice(0, 8).map((row, index) => (
                  <li className="sector-row" key={`${tab}-${row.code}-${row.name}`}>
                    <span className="sector-rank">{index + 1}</span>
                    <div className="sector-main">
                      <strong>{row.name}</strong>
                      <small>
                        {tab === 'inflow'
                          ? `主力净流入 ${fmtMoney(row.main_net_inflow)}`
                          : `${row.leader || '—'}${isNum(row.leader_change_pct) ? ` · ${fmtPct(row.leader_change_pct)}` : ''}`}
                      </small>
                    </div>
                    <div className="sector-right">
                      <strong className={dirTone(row.change_pct)}>{fmtPct(row.change_pct)}</strong>
                      {tab === 'inflow' && isNum(row.main_net_inflow_pct) && (
                        <small className={dirTone(row.main_net_inflow_pct)}>{fmtPct(row.main_net_inflow_pct)}</small>
                      )}
                    </div>
                  </li>
                ))}
              </ol>
            ) : (
              <EmptyBlock>{tab === 'inflow' ? '当前数据源不提供板块资金流排名（已切换新浪行业榜）。' : '暂无板块数据'}</EmptyBlock>
            )}
            {!!data.warnings?.length && <p className="panel-foot warn">{data.warnings.join('；')}</p>}
            <footer className="panel-foot">板块涨跌幅为行业指数当日表现；主力净流入为超大单与大单合计（元）。</footer>
          </>
        )}
      </PanelContent>
    </Panel>
  )
}

export function ProfilePanel({ resource }) {
  const { data, loading, error, reload } = resource
  const profile = data

  return (
    <Panel title="标的信息" kicker="公司资料" icon={Building2}>
      <PanelContent
        loading={loading && !data}
        error={error}
        onRetry={reload}
        empty={!profile?.available}
        emptyText={profile?.reason || '暂无标的信息'}
      >
        {profile?.available &&
          (profile.is_index ? (
            <BoundaryBlock icon={Globe2} title="指数标的">
              指数没有所属行业与个股资金流；行情与 K 线数据正常可用。
            </BoundaryBlock>
          ) : (
            <>
              <KeyValue
                items={[
                  ['所属行业', profile.industry || '—'],
                  ['上市日期', profile.listing_date || '—'],
                ]}
              />
              {profile.industry_path && <p className="profile-path">{profile.industry_path}</p>}
              {!!profile.boards?.length && (
                <div className="chip-row">
                  {profile.boards.slice(0, 5).map(board => (
                    <Tag key={board}>{board}</Tag>
                  ))}
                </div>
              )}
              <div className="profile-meta">
                <span>
                  <MapPin size={12} />
                  {profile.province || '—'}
                </span>
                <span>
                  <Clock size={12} />
                  {profile.security_type || '—'}
                </span>
              </div>
              {profile.company_name && <p className="profile-company">{profile.company_name}</p>}
              {profile.business && (
                <Details summary="主营业务">
                  <p>{profile.business}</p>
                </Details>
              )}
              <footer className="panel-foot">资料来自 {profile.source || '东方财富 F10'}；用于行业对比与后续文本融合。</footer>
            </>
          ))}
      </PanelContent>
    </Panel>
  )
}

export function MoneyFlowPanel({ resource }) {
  const { data, loading, error, reload } = resource
  return (
    <Panel title="资金流向" kicker="近 60 个交易日" icon={BarChart3} actions={data?.source ? <Tag>{data.source}</Tag> : null}>
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!data} emptyText="暂无资金流数据">
        {data?.is_stale && <Tag tone="warn">缓存快照</Tag>}
        <MoneyFlowChart data={data} />
      </PanelContent>
    </Panel>
  )
}

export function ComparePanel({ resource, range, onRange }) {
  const { data, loading, error, reload } = resource
  return (
    <Panel
      title="大盘 / 板块对比"
      kicker="归一化净值 · 起点 = 100"
      icon={Activity}
      actions={
        <Segmented options={COMPARE_RANGES.map(value => [value, value])} value={range} onChange={onRange} label="对比区间" />
      }
    >
      <PanelContent loading={loading && !data} error={error} onRetry={reload} empty={!data} emptyText="暂无对比数据">
        <CompareChart data={data} />
      </PanelContent>
    </Panel>
  )
}
