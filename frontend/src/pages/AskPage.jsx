import React from 'react'
import { AskMeetingsPanel } from '@/components/AskMeetingsPanel'

export function AskPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-navy dark:text-white sm:text-3xl">
          Ask Your Meetings
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Query decisions, owners, deadlines, and discussions across all processed meeting transcripts.
        </p>
      </div>

      <AskMeetingsPanel />
    </div>
  )
}
