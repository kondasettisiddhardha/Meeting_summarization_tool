import React, { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import {
  AudioLines,
  History,
  Menu,
  MessageSquareText,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Sun,
  UploadCloud,
  X,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useTheme } from '@/lib/theme'

const navItems = [
  { to: '/', label: 'Upload', icon: UploadCloud, end: true },
  { to: '/history', label: 'History', icon: History, end: false },
  { to: '/ask', label: 'Ask', icon: MessageSquareText, end: false },
]

export function Layout() {
  const { isDark, toggleTheme } = useTheme()
  const [mobileOpen, setMobileOpen] = useState(false)
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem('brevora-sidebar-collapsed') === 'true'
    } catch {
      return false
    }
  })

  useEffect(() => {
    try {
      localStorage.setItem('brevora-sidebar-collapsed', String(collapsed))
    } catch {
      // ignore storage errors
    }
  }, [collapsed])

  function renderSidebar(isMobileDrawer = false) {
    const isMini = !isMobileDrawer && collapsed
    return (
      <div className="flex h-full flex-col justify-between border-r border-white/10 bg-navy text-white dark:bg-navy-dark">
        <div>
          <div
            className={cn(
              'flex items-center border-b border-white/10 py-5',
              isMini ? 'flex-col gap-3 px-3' : 'justify-between px-5'
            )}
          >
            <div className={cn('flex items-center gap-3', isMini && 'justify-center')}>
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-teal text-white shadow-sm">
                <AudioLines className="h-5 w-5" />
              </div>
              {!isMini && (
                <div className="min-w-0">
                  <span className="block truncate text-lg font-bold tracking-tight text-white">
                    Brevora
                  </span>
                  <span className="block truncate text-xs text-slate-300">
                    Meeting Intelligence
                  </span>
                </div>
              )}
            </div>

            {isMobileDrawer ? (
              <button
                type="button"
                className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 hover:text-white"
                onClick={() => setMobileOpen(false)}
                aria-label="Close sidebar"
              >
                <X className="h-5 w-5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setCollapsed((prev) => !prev)}
                className="hidden rounded-lg p-1.5 text-slate-300 transition-colors hover:bg-white/10 hover:text-white lg:inline-flex"
                aria-label={isMini ? 'Expand sidebar' : 'Collapse sidebar'}
                title={isMini ? 'Expand sidebar' : 'Collapse sidebar'}
              >
                {isMini ? (
                  <PanelLeftOpen className="h-4 w-4" />
                ) : (
                  <PanelLeftClose className="h-4 w-4" />
                )}
              </button>
            )}
          </div>

          <nav className="mt-6 space-y-1.5 px-3">
            {navItems.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  onClick={() => setMobileOpen(false)}
                  title={isMini ? item.label : undefined}
                  className={({ isActive }) =>
                    cn(
                      'flex items-center rounded-xl py-3 text-sm font-medium transition-all duration-150',
                      isMini ? 'justify-center px-2' : 'gap-3 px-4',
                      isActive
                        ? 'bg-teal text-white shadow-sm'
                        : 'text-slate-300 hover:bg-white/10 hover:text-white'
                    )
                  }
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  {!isMini && <span>{item.label}</span>}
                </NavLink>
              )
            })}
          </nav>
        </div>

        <div className="space-y-3 border-t border-white/10 p-3">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={
              isDark
                ? 'Dark Mode active (click to switch to Light Mode)'
                : 'Light Mode active (click to switch to Dark Mode)'
            }
            title={
              isDark
                ? 'Current: Dark Mode (switch to Light)'
                : 'Current: Light Mode (switch to Dark)'
            }
            className={cn(
              'flex w-full items-center rounded-xl border border-white/15 bg-white/5 py-2.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 hover:text-white',
              isMini ? 'justify-center px-2' : 'justify-between px-3.5'
            )}
          >
            <span className="flex items-center gap-2.5">
              {isDark ? (
                <Moon className="h-4 w-4 text-teal-light" />
              ) : (
                <Sun className="h-4 w-4 text-amber-300" />
              )}
              {!isMini && <span>{isDark ? 'Dark Mode' : 'Light Mode'}</span>}
            </span>
            {!isMini && (
              <span
                className={cn(
                  'inline-flex h-5 w-9 items-center rounded-full p-0.5 transition-colors',
                  isDark ? 'bg-teal' : 'bg-white/20'
                )}
              >
                <span
                  className={cn(
                    'h-4 w-4 rounded-full bg-white shadow transition-transform',
                    isDark ? 'translate-x-4' : 'translate-x-0'
                  )}
                />
              </span>
            )}
          </button>

          {!isMini && (
            <div className="rounded-xl bg-white/5 p-3.5 text-xs text-slate-300">
              <p className="font-semibold text-mint">Local ASR + Diarization</p>
              <p className="mt-1 leading-relaxed text-slate-400">
                Whisper speech-to-text, speaker clustering, structured MOM &amp; PDF/DOCX export.
              </p>
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="flex min-h-screen bg-slate-100 text-slate-900 dark:bg-[#07111E] dark:text-slate-100">
      {/* Desktop sidebar */}
      <aside
        className={cn(
          'hidden shrink-0 transition-all duration-200 lg:block',
          collapsed ? 'w-20' : 'w-64'
        )}
      >
        <div className="sticky top-0 h-screen">{renderSidebar(false)}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-navy/60 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-64 max-w-[80vw]">
            {renderSidebar(true)}
          </aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur-md dark:border-slate-800 dark:bg-slate-900/90 lg:hidden">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-navy text-white dark:bg-teal">
              <AudioLines className="h-4 w-4" />
            </div>
            <span className="font-bold text-navy dark:text-white">Brevora</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-lg border border-slate-200 p-2 text-navy hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              aria-label={isDark ? 'Dark Mode active' : 'Light Mode active'}
              title={isDark ? 'Current: Dark Mode' : 'Current: Light Mode'}
            >
              {isDark ? <Moon className="h-4 w-4 text-teal-light" /> : <Sun className="h-4 w-4 text-amber-500" />}
            </button>
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-navy hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 p-4 sm:p-6 lg:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
