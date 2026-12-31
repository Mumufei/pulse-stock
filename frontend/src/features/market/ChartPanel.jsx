import React, { useState } from 'react'
import { LineChart } from 'lucide-react'
import { Panel } from '../../components/Panel'
import { Segmented, Tag } from '../../components/ui'
import { ErrorBlock, LoadingBlock } from '../../components/StateBlock'
import { fmtPrice, fmtVolume } from '../../lib/format'
import { SERIES } from '../../charts/theme'
import PriceChart from './charts/PriceChart'
import IntradayChart from './charts/IntradayChart'

const PERIOD_TABS = [
  ['intraday', '分时'],
  ['5d', '5日'],
  ['day', '日K'],
  ['week', '周K'],
  ['month', '月K'],
]
const RANGE_OPTIONS = ['1M', '3M', '6M', '1Y', '2Y']
const ADJUST_OPTIONS = [
  ['qfq', '前复权'],
  ['none', '不复权'],
  ['hfq', '后复权'],
]

function IntradayStrip({ data }) {
  return (
    <div className="intraday-strip">
      <span>分时日期 <b>{data.date}</b></span>
      <span>昨收 <b>{fmtPrice(data.prev_close)}</b></span>
      <span>均价 <b>{fmtPrice(data.summary?.avg_price)}</b></span>
      <span>最高 <b>{fmtPrice(data.summary?.high)}</b></span>
      <span>最低 <b>{fmtPrice(data.summary?.low)}</b></span>
      <span>成交量 <b>{fmtVolume(data.summary?.volume)}</b></span>
    </div>
  )
}

export default function ChartPanel({
  name,
  symbol,
  resource,
  period,
  onPeriod,
  rangeKey,
  onRange,
  adjust,
  onAdjust,
  isIndex,
  focusTime,
}) {
  const { data, loading, error, refreshing, reload } = resource
  const [showMA, setShowMA] = useState(true)
  const [showBOLL, setShowBOLL] = useState(false)
  const isIntraday = period === 'intraday'
  const showRange = ['day', 'week', 'month'].includes(period)
  const periodLabel = PERIOD_TABS.find(([id]) => id === period)?.[1] || '日K'

  return (
    <Panel
      className="chart-panel"
      kicker="价格走势"
      title={`${name || symbol} · ${periodLabel}`}
      icon={LineChart}
      actions={<Segmented tabs options={PERIOD_TABS} value={period} onChange={onPeriod} label="图表周期" />}
    >
      <div className="chart-toolbar">
        {showRange ? (
          <>
            <Segmented options={RANGE_OPTIONS.map(range => [range, range])} value={rangeKey} onChange={onRange} label="时间范围" />
            <label className="field">
              <span>复权</span>
              <select value={isIndex ? 'none' : adjust} disabled={isIndex} onChange={event => onAdjust(event.target.value)}>
                {isIndex ? (
                  <option value="none">指数不复权</option>
                ) : (
                  ADJUST_OPTIONS.map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))
                )}
              </select>
            </label>
            <div className="chart-toggles">
              <button type="button" className={`chip${showMA ? ' is-on' : ''}`} aria-pressed={showMA} onClick={() => setShowMA(value => !value)}>
                <i style={{ background: SERIES.ma5 }} />
                MA
              </button>
              <button type="button" className={`chip${showBOLL ? ' is-on' : ''}`} aria-pressed={showBOLL} onClick={() => setShowBOLL(value => !value)}>
                <i style={{ background: SERIES.boll }} />
                BOLL
              </button>
            </div>
          </>
        ) : (
          <span className="chart-mode">
            {isIntraday ? '当日分时 · 价格 / 均价 / 分钟成交量' : '最近 5 个交易日 · 5 分钟 K 线 · 不复权'}
          </span>
        )}
        <span className="chart-status">
          {data?.is_stale && <Tag tone="warn">缓存快照</Tag>}
          {(loading || refreshing) && data && (
            <span className="chart-updating">
              <span className="loader-dot" />
              更新中
            </span>
          )}
        </span>
      </div>

      {error && <ErrorBlock error={error} onRetry={reload} />}
      {!data && loading && <LoadingBlock rows={6} text="正在载入图表数据…" />}
      {data && isIntraday && <IntradayStrip data={data} />}
      {data && isIntraday && <IntradayChart data={data} />}
      {data && !isIntraday && <PriceChart data={data} focusTime={focusTime} showMA={showMA} showBOLL={showBOLL} />}
      {data && (
        <footer className="panel-foot chart-foot">
          <span>数据源：{data.source}</span>
          <span>
            {isIntraday
              ? `${data.points.length} 个分钟点 · ${data.date}`
              : `${data.meta?.bars || data.points.length} 根 K 线 · ${data.meta?.first_time || '—'} → ${data.meta?.last_time || '—'}`}
          </span>
          {data.meta?.indicator_note && <span>{data.meta.indicator_note}</span>}
        </footer>
      )}
    </Panel>
  )
}
