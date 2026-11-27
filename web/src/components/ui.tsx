import { ChevronDown, LoaderCircle, type LucideIcon } from 'lucide-react'
import { useId, useState, type ButtonHTMLAttributes, type ReactNode } from 'react'
import { Link, type LinkProps } from 'react-router'
import { cx } from '../lib/cx'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'success'
type Size = 'sm' | 'md' | 'lg'

const VARIANT: Record<Variant, string> = {
  primary: 'bg-indigo-700 text-white shadow-sm hover:bg-indigo-800 disabled:bg-indigo-300',
  secondary:
    'bg-white text-stone-800 ring-1 ring-inset ring-stone-300 shadow-sm hover:bg-stone-50 disabled:text-stone-400',
  ghost: 'text-stone-700 hover:bg-stone-100 disabled:text-stone-400',
  danger: 'bg-white text-rose-700 ring-1 ring-inset ring-rose-300 hover:bg-rose-50 disabled:text-rose-300',
  success: 'bg-emerald-700 text-white shadow-sm hover:bg-emerald-800 disabled:bg-emerald-300',
}

const SIZE: Record<Size, string> = {
  sm: 'h-8 gap-1.5 rounded-lg px-3 text-sm',
  md: 'h-10 gap-2 rounded-xl px-4 text-[0.95rem]',
  lg: 'h-13 gap-2.5 rounded-xl px-6 text-lg',
}

function buttonClass(variant: Variant = 'secondary', size: Size = 'md', extra = '') {
  return cx(
    'inline-flex shrink-0 items-center justify-center font-semibold transition-colors disabled:cursor-not-allowed',
    VARIANT[variant],
    SIZE[size],
    extra,
  )
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant
  size?: Size
  icon?: LucideIcon
  loading?: boolean
}

export function Button({ variant, size, icon: Icon, loading, className, children, disabled, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      className={buttonClass(variant, size, className)}
      disabled={disabled || loading}
      {...rest}
    >
      {loading ? <LoaderCircle className="size-4.5 animate-spin" aria-hidden /> : Icon && <Icon className="size-4.5" aria-hidden />}
      {children}
    </button>
  )
}

export function ButtonLink({
  variant,
  size,
  icon: Icon,
  className,
  children,
  ...rest
}: LinkProps & { variant?: Variant; size?: Size; icon?: LucideIcon }) {
  return (
    <Link className={buttonClass(variant, size, className)} {...rest}>
      {Icon && <Icon className="size-4.5" aria-hidden />}
      {children}
    </Link>
  )
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <div className={cx('rounded-2xl border border-stone-200 bg-white shadow-sm shadow-stone-200/50', className)}>
      {children}
    </div>
  )
}

export function Pill({ className, children, title }: { className?: string; children: ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap ring-1 ring-inset',
        className ?? 'bg-stone-100 text-stone-700 ring-stone-500/20',
      )}
    >
      {children}
    </span>
  )
}

export function Spinner({ className }: { className?: string }) {
  return <LoaderCircle className={cx('animate-spin', className ?? 'size-5 text-indigo-600')} aria-hidden />
}

export function SectionTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-end justify-between gap-3">
      <h2 className="font-display text-xl font-semibold text-stone-900">{children}</h2>
      {aside}
    </div>
  )
}

export function Disclosure({
  title,
  subtitle,
  icon: Icon,
  defaultOpen = false,
  onOpen,
  children,
  className,
}: {
  title: ReactNode
  subtitle?: ReactNode
  icon?: LucideIcon
  defaultOpen?: boolean
  onOpen?: () => void
  children: ReactNode
  className?: string
}) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <div className={className}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => {
          if (!open) onOpen?.()
          setOpen(!open)
        }}
        className="flex w-full items-center gap-3 rounded-xl px-1 py-2 text-left hover:bg-stone-50"
      >
        {Icon && <Icon className="size-5 shrink-0 text-stone-500" aria-hidden />}
        <span className="min-w-0 flex-1">
          <span className="block font-semibold text-stone-800">{title}</span>
          {subtitle && <span className="block text-sm text-stone-500">{subtitle}</span>}
        </span>
        <ChevronDown className={cx('size-5 shrink-0 text-stone-400 transition-transform', open && 'rotate-180')} aria-hidden />
      </button>
      {open && (
        <div id={id} className="animate-fade-in pt-2 pb-1">
          {children}
        </div>
      )}
    </div>
  )
}

export function Tabs<K extends string>({
  tabs,
  value,
  onChange,
  label,
}: {
  tabs: { key: K; label: string; count?: number }[]
  value: K
  onChange: (key: K) => void
  label: string
}) {
  return (
    <div role="tablist" aria-label={label} className="flex gap-1 overflow-x-auto rounded-xl bg-stone-100 p-1">
      {tabs.map((t) => (
        <button
          key={t.key}
          role="tab"
          type="button"
          aria-selected={value === t.key}
          onClick={() => onChange(t.key)}
          className={cx(
            'flex-1 rounded-lg px-3 py-1.5 text-sm font-semibold whitespace-nowrap transition-colors',
            value === t.key
              ? 'bg-white text-indigo-800 shadow-sm ring-1 ring-stone-200'
              : 'text-stone-600 hover:bg-white/50 hover:text-stone-900',
          )}
        >
          {t.label}
          {t.count !== undefined && <span className="ml-1.5 font-normal text-stone-500">{t.count}</span>}
        </button>
      ))}
    </div>
  )
}

export function EmptyState({
  icon: Icon,
  title,
  children,
  action,
}: {
  icon: LucideIcon
  title: string
  children?: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center rounded-2xl border border-dashed border-stone-300 bg-white/60 px-6 py-12 text-center">
      <span className="mb-3 grid size-12 place-items-center rounded-full bg-stone-100 text-stone-500">
        <Icon className="size-6" aria-hidden />
      </span>
      <p className="font-display text-lg font-semibold text-stone-800">{title}</p>
      {children && <div className="mt-1 max-w-md text-stone-600">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}

/** A 0-100 bar, e.g. confidence. */
export function Meter({ value, className, label }: { value: number; className?: string; label: string }) {
  return (
    <span
      role="meter"
      aria-label={label}
      aria-valuenow={value}
      aria-valuemin={0}
      aria-valuemax={100}
      className="block h-2 w-full overflow-hidden rounded-full bg-stone-200"
    >
      <span className={cx('block h-full rounded-full', className ?? 'bg-indigo-500')} style={{ width: `${value}%` }} />
    </span>
  )
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-rose-800">
      {children}
    </div>
  )
}
