import React, { useSyncExternalStore } from 'react'

function readStoredTheme() {
  try {
    const saved = localStorage.getItem('brevora-theme')
    if (saved === 'dark' || saved === 'light') return saved
  } catch {
    // ignore storage errors
  }
  return document.documentElement.classList.contains('dark') ? 'dark' : 'light'
}

let currentTheme = readStoredTheme()
const listeners = new Set()

function applyThemeToDom(nextTheme) {
  const isDark = nextTheme === 'dark'
  document.documentElement.classList.toggle('dark', isDark)
  document.documentElement.style.colorScheme = isDark ? 'dark' : 'light'
  try {
    localStorage.setItem('brevora-theme', nextTheme)
  } catch {
    // ignore storage errors
  }
}

// Sync initial theme synchronously on module load
applyThemeToDom(currentTheme)

function subscribe(listener) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function getSnapshot() {
  return currentTheme
}

export function toggleGlobalTheme() {
  currentTheme = currentTheme === 'dark' ? 'light' : 'dark'
  applyThemeToDom(currentTheme)
  listeners.forEach((fn) => fn())
}

export function ThemeProvider({ children }) {
  return <>{children}</>
}

export function useTheme() {
  const theme = useSyncExternalStore(subscribe, getSnapshot, () => 'light')
  return {
    theme,
    isDark: theme === 'dark',
    toggleTheme: toggleGlobalTheme,
  }
}
