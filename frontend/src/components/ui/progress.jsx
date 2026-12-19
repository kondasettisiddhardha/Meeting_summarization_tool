import React from 'react'
import { cn } from '@/lib/utils'

export function Progress({ value = 0, className }) {
  const clamped = Math.max(0, Math.min(100, Number(value) || 0))
  return (
    <div
      className={cn(
        'h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800',
        className
      )}
    >
      <div
        className="h-full rounded-full bg-teal transition-all duration-500 ease-out"
        style={{ width: `${clamped}%` }}
      />
    </div>
  )
}
