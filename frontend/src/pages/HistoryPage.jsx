import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertCircle,
  Calendar,
  Clock,
  ExternalLink,
  FolderOpen,
  Trash2,
  UploadCloud,
  Users,
} from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Dialog,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Skeleton } from '@/components/ui/skeleton'
import { deleteMeeting, listMeetings } from '@/lib/api'
import { getTextDir } from '@/lib/languages'
import { getMethodMeta } from '@/lib/methods'

function formatDate(iso) {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      timeZoneName: 'short',
    })
  } catch {
    return iso
  }
}

export function HistoryPage() {
  const [meetings, setMeetings] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [confirmTarget, setConfirmTarget] = useState(null)
  const [deleting, setDeleting] = useState(false)

  async function fetchMeetings() {
    setLoading(true)
    setError('')
    try {
      const items = await listMeetings()
      setMeetings(items)
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Could not fetch meeting history.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchMeetings()
  }, [])

  async function handleConfirmDelete() {
    if (!confirmTarget) return
    setDeleting(true)
    try {
      await deleteMeeting(confirmTarget.id)
      setMeetings((prev) => prev.filter((m) => m.id !== confirmTarget.id))
      toast.success(`Deleted "${confirmTarget.title}"`)
      setConfirmTarget(null)
    } catch (err) {
      toast.error(err?.response?.data?.detail || 'Failed to delete meeting.')
    } finally {
      setDeleting(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-navy dark:text-white sm:text-3xl">
            Meeting History
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Browse previously summarized recordings, inspect transcripts, or export MOM reports.
          </p>
        </div>
        <Link to="/">
          <Button>
            <UploadCloud className="h-4 w-4" />
            New Upload
          </Button>
        </Link>
      </div>

      {loading ? (
        <div className="grid gap-4 md:grid-cols-2">
          <Skeleton className="h-44" />
          <Skeleton className="h-44" />
          <Skeleton className="h-44" />
          <Skeleton className="h-44" />
        </div>
      ) : error ? (
        <Card className="p-8 text-center">
          <AlertCircle className="mx-auto mb-3 h-8 w-8 text-red-600 dark:text-red-400" />
          <p className="font-semibold text-navy dark:text-slate-100">Failed to load history</p>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{error}</p>
          <Button variant="navy" className="mt-4" onClick={fetchMeetings}>
            Retry
          </Button>
        </Card>
      ) : meetings.length === 0 ? (
        <Card className="border-dashed p-12 text-center">
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
            <FolderOpen className="h-7 w-7" />
          </div>
          <h2 className="text-lg font-semibold text-navy dark:text-slate-100">No meetings yet</h2>
          <p className="mx-auto mt-1 max-w-sm text-sm text-slate-500 dark:text-slate-400">
            Upload your first meeting recording to generate a transcript, speaker breakdown, and executive summary.
          </p>
          <div className="mt-5">
            <Link to="/">
              <Button>Upload Audio</Button>
            </Link>
          </div>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {meetings.map((m) => {
            const usedKey = m.used_method || m.summarization_method || 'llm'
            const reqKey = m.requested_method || usedKey
            const methodMeta = getMethodMeta(usedKey)
            const reqMeta = getMethodMeta(reqKey)
            return (
              <Card
                key={m.id}
                className="flex flex-col justify-between hover:-translate-y-0.5 hover:border-teal/40 hover:shadow-soft"
              >
                <CardHeader>
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <CardTitle className="truncate text-lg">{m.title}</CardTitle>
                      <CardDescription className="mt-1 truncate">
                        {m.filename}
                      </CardDescription>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <Badge
                        variant={methodMeta.badgeVariant}
                        title={
                          reqKey !== usedKey
                            ? `Requested: ${reqMeta.shortLabel}, used: ${methodMeta.shortLabel}`
                            : undefined
                        }
                      >
                        {reqKey !== usedKey
                          ? `${reqMeta.shortLabel} -> ${methodMeta.shortLabel}`
                          : methodMeta.shortLabel}
                      </Badge>
                      <Badge variant="default" className="uppercase">
                        {m.language}
                      </Badge>
                      {m.quality_level === 'Poor' && (
                        <Badge variant="outline" className="border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200">
                          Low Quality
                        </Badge>
                      )}
                    </div>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  {m.overview && (
                    <p
                      dir={getTextDir(m.overview, m.language)}
                      className="line-clamp-2 text-sm text-slate-600 dark:text-slate-300"
                    >
                      {m.overview}
                    </p>
                  )}

                  <div className="flex flex-wrap gap-3 text-xs text-slate-500 dark:text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Calendar className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                      {formatDate(m.created_at)}
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                      {Math.round(m.duration || 0)}s
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Users className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                      {m.speaker_count} speakers
                    </span>
                  </div>

                  <div className="flex items-center justify-between border-t border-slate-100 pt-3 dark:border-slate-800">
                    <Link to={`/meetings/${m.id}`}>
                      <Button size="sm" variant="navy">
                        <ExternalLink className="h-3.5 w-3.5" />
                        Open
                      </Button>
                    </Link>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="text-red-600 hover:bg-red-50 hover:text-red-700 dark:text-red-400 dark:hover:bg-red-950/40 dark:hover:text-red-300"
                      onClick={() => setConfirmTarget(m)}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Delete
                    </Button>
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

      {/* Confirmation Dialog */}
      <Dialog
        open={Boolean(confirmTarget)}
        onOpenChange={(open) => !open && setConfirmTarget(null)}
      >
        <DialogHeader>
          <DialogTitle>Delete meeting?</DialogTitle>
          <DialogDescription>
            This will permanently remove{' '}
            <strong className="text-navy dark:text-white">{confirmTarget?.title}</strong> from your
            meeting history. This action cannot be undone.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => setConfirmTarget(null)}
            disabled={deleting}
          >
            Cancel
          </Button>
          <Button
            variant="destructive"
            onClick={handleConfirmDelete}
            disabled={deleting}
          >
            {deleting ? 'Deleting...' : 'Delete Meeting'}
          </Button>
        </DialogFooter>
      </Dialog>
    </div>
  )
}
