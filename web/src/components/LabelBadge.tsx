import type { OverallLabel, RunStatus } from '../api/types'
import { LABEL_INFO, STATUS_INFO, TONE } from '../lib/labels'
import { cx } from '../lib/cx'

const SIZES = {
  sm: 'gap-1 px-2 py-0.5 text-xs',
  md: 'gap-1.5 px-2.5 py-1 text-sm',
  lg: 'gap-2 px-3 py-1.5 text-base',
}
const ICON = { sm: 'size-3.5', md: 'size-4', lg: 'size-5' }

export function LabelBadge({ label, size = 'md', className }: { label: OverallLabel; size?: keyof typeof SIZES; className?: string }) {
  const info = LABEL_INFO[label]
  const Icon = info.icon
  return (
    <span
      title={`${label}: ${info.meaning}`}
      className={cx(
        'inline-flex items-center rounded-full font-semibold whitespace-nowrap ring-1 ring-inset',
        TONE[info.tone].badge,
        SIZES[size],
        className,
      )}
    >
      <Icon className={ICON[size]} aria-hidden />
      {info.short}
    </span>
  )
}

export function StatusBadge({ status }: { status: RunStatus }) {
  const info = STATUS_INFO[status]
  return (
    <span className={cx('inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap ring-1 ring-inset', info.className)}>
      {info.label}
    </span>
  )
}
