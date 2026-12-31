import { useEffect, useRef, useState } from 'react'
import { echarts } from '../chartSetup'

/**
 * Mount an ECharts instance on a container and keep it in sync with `option`.
 * The container is tracked with a callback ref, so a chart that mounts after
 * its data arrives still initialises.
 */
export function useEChart(option) {
  const [node, setNode] = useState(null)
  const chartRef = useRef(null)

  useEffect(() => {
    if (!node) return undefined
    const chart = echarts.init(node, null, { renderer: 'canvas' })
    chartRef.current = chart
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(node)
    return () => {
      observer.disconnect()
      chart.dispose()
      chartRef.current = null
    }
  }, [node])

  useEffect(() => {
    if (chartRef.current && option) chartRef.current.setOption(option, { notMerge: true })
  }, [option, node])

  return { containerRef: setNode, chartRef }
}
