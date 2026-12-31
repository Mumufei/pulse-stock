import { Suspense, lazy, useCallback, useState } from 'react'
import { Wifi } from 'lucide-react'
import TopBar from './components/TopBar'
import ErrorBoundary from './components/ErrorBoundary'
import { LoadingBlock } from './components/StateBlock'
import MarketView from './features/market/MarketView'
import { PreferencesProvider } from './context/PreferencesContext'
import { SymbolProvider } from './context/SymbolContext'
import { useUrlState } from './hooks/useUrlState'

const IntelView = lazy(() => import('./features/intel/IntelView'))
const AnalysisView = lazy(() => import('./features/analysis/AnalysisView'))

export default function App() {
  const [view, setView] = useUrlState('view', 'market', { allowed: ['market', 'intel', 'analysis'] })
  const [urlSymbol, setUrlSymbol] = useUrlState('symbol', 'SH600519')
  const [refreshToken, setRefreshToken] = useState(0)
  const [refreshing, setRefreshing] = useState(false)

  const refresh = useCallback(() => {
    setRefreshing(true)
    setRefreshToken(token => token + 1)
  }, [])
  const refreshEnd = useCallback(() => setRefreshing(false), [])

  return (
    <PreferencesProvider>
      <SymbolProvider initialSymbol={urlSymbol} onSymbolChange={setUrlSymbol}>
        <div className="app-shell">
          <TopBar view={view} onView={setView} onRefresh={refresh} refreshing={refreshing} />
          <main className="app-main">
            <ErrorBoundary key={view}>
              <Suspense
                fallback={
                  <div className="page">
                    <LoadingBlock rows={6} text="正在载入视图…" />
                  </div>
                }
              >
                {view === 'market' ? (
                  <MarketView refreshToken={refreshToken} onRefreshEnd={refreshEnd} />
                ) : view === 'intel' ? (
                  <IntelView />
                ) : (
                  <AnalysisView />
                )}
              </Suspense>
            </ErrorBoundary>
          </main>
          <footer className="page-footer">
            <span>© 2026 PULSE · A 股多源行情与场外情报系统（阶段 1–5）</span>
            <span>
              <Wifi size={12} /> 数据源：AkShare / 腾讯财经 / 新浪财经 / 东方财富
            </span>
            <span className="footer-spacer" />
            <span>仅供课程研究，不构成投资建议</span>
          </footer>
        </div>
      </SymbolProvider>
    </PreferencesProvider>
  )
}
