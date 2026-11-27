import { FlaskConical, History, Inbox, SearchCheck, ShieldCheck } from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router'
import { USE_MOCK } from '../api/client'
import { useChecks } from '../hooks/useChecks'
import { cx } from '../lib/cx'

const NAV = [
  { to: '/', label: 'Check a message', short: 'Check', icon: SearchCheck, end: true },
  { to: '/review', label: 'Review queue', short: 'Review', icon: Inbox, end: false },
  { to: '/history', label: 'History', short: 'History', icon: History, end: false },
]

export function Layout() {
  const location = useLocation()
  const { runs } = useChecks(location.pathname)
  const waiting = runs?.filter((r) => r.status === 'needs_review').length ?? 0

  return (
    <div className="flex min-h-dvh flex-col">
      <a href="#main" className="sr-only rounded-lg bg-white px-3 py-2 focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50">
        Skip to content
      </a>
      <header className="sticky top-0 z-20 border-b border-stone-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-5xl items-center gap-3 px-4">
          <NavLink to="/" className="flex items-center gap-2 font-display text-xl font-bold text-stone-900">
            <span className="grid size-9 place-items-center rounded-xl bg-indigo-700 text-white">
              <ShieldCheck className="size-5.5" aria-hidden />
            </span>
            <span className="hidden sm:inline">IsThisReal</span>
          </NavLink>
          {USE_MOCK && (
            <span
              title="No backend: results come from recorded example runs (web/src/api/fixtures)."
              className="hidden items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-900 ring-1 ring-amber-600/30 ring-inset md:inline-flex"
            >
              <FlaskConical className="size-3.5" aria-hidden /> Demo data
            </span>
          )}
          <nav aria-label="Main" className="ml-auto flex items-center gap-1">
            {NAV.map(({ to, label, short, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cx(
                    'relative flex flex-col items-center gap-0.5 rounded-xl px-2.5 py-1.5 text-xs font-semibold transition-colors sm:flex-row sm:gap-2 sm:px-3 sm:py-2 sm:text-[0.95rem]',
                    isActive ? 'bg-indigo-50 text-indigo-800' : 'text-stone-600 hover:bg-stone-100 hover:text-stone-900',
                  )
                }
              >
                <Icon className="size-5" aria-hidden />
                <span className="hidden md:inline">{label}</span>
                <span className="md:hidden">{short}</span>
                {to === '/review' && waiting > 0 && (
                  <span
                    className="absolute -top-0.5 right-0.5 grid min-w-5 place-items-center rounded-full bg-amber-500 px-1.5 text-xs font-bold text-white sm:static"
                    aria-label={`${waiting} waiting`}
                  >
                    {waiting}
                  </span>
                )}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>

      <main id="main" className="mx-auto w-full max-w-3xl flex-1 px-4 py-8 sm:py-10">
        <Outlet />
      </main>

      <footer className="border-t border-stone-200 py-6 text-center text-sm text-stone-500">
        IsThisReal · a multi-agent fact-checker · INF 385T, Fall 2026
        <span className="mt-1 block">Always open the sources: AI can make mistakes.</span>
      </footer>
    </div>
  )
}
