import React, { createContext, useContext, useEffect, useMemo, useState } from 'react'

const PreferencesContext = createContext(null)
const STORAGE_KEY = 'pulse.prefs.redUp'

function readRedUp() {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY)
    return stored === null ? true : stored === '1'
  } catch {
    return true
  }
}

/** Red-up / green-up preference. The class lives on <html> so CSS and charts share it. */
export function PreferencesProvider({ children }) {
  const [redUp, setRedUp] = useState(readRedUp)

  useEffect(() => {
    document.documentElement.classList.toggle('green-up', !redUp)
    try {
      window.localStorage.setItem(STORAGE_KEY, redUp ? '1' : '0')
    } catch {
      /* storage unavailable: preference lasts for this page view only */
    }
  }, [redUp])

  const value = useMemo(() => ({ redUp, toggleRedUp: () => setRedUp(current => !current) }), [redUp])
  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>
}

export const usePreferences = () => useContext(PreferencesContext)
