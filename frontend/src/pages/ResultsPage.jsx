import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CheckSquare,
  ChevronDown,
  Clock,
  Download,
  FileText,
  Layers,
  ListChecks,
  Loader2,
  MessageSquareText,
  Pencil,
  RefreshCw,
  Save,
  Search,
  SlidersHorizontal,
  Sparkles,
  Square,
  Timer,
  Users,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { toast } from 'sonner'
import { FancySelect } from '@/components/FancySelect'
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
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import {
  cancelJob,
  getExportUrl,
  getJobStatus,
  getMeetingDetail,
  retranscribeMeeting,
  updateReferenceSummary,
  updateSpeakerNames,
} from '@/lib/api'
import {
  getLanguageName,
  getTextDir,
  RERUN_LANGUAGE_GROUPS,
} from '@/lib/languages'
import { getMethodMeta } from '@/lib/methods'
import { useTheme } from '@/lib/theme'
import { AskMeetingsPanel } from '@/components/AskMeetingsPanel'

const SPEAKER_COLORS = [
  { badge: 'bg-teal/15 text-teal-dark border-teal/30 dark:text-teal-light', bar: '#14B8A6' },
  { badge: 'bg-navy/10 text-navy border-navy/20 dark:bg-slate-700 dark:text-slate-100 dark:border-slate-600', bar: '#38BDF8' },
  { badge: 'bg-emerald-100 text-emerald-800 border-emerald-200 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-800', bar: '#059669' },
  { badge: 'bg-sky-100 text-sky-800 border-sky-200 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-800', bar: '#0284C7' },
  { badge: 'bg-amber-100 text-amber-800 border-amber-200 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-800', bar: '#D97706' },
]

function formatDuration(sec) {
  const total = Math.round(Number(sec) || 0)
  const m = Math.floor(total / 60)
  const s = total % 60
  if (m === 0) return `${s}s`
  return `${m}m ${s.toString().padStart(2, '0')}s`
}

function formatLocalDateTime(iso) {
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

export function ResultsPage() {
  const { id } = useParams()
  const [searchParams] = useSearchParams()
  const { isDark } = useTheme()
  const [meeting, setMeeting] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState(() =>
    searchParams.get('tab') === 'transcript' ? 'transcript' : 'summary'
  )
  const [compareTab, setCompareTab] = useState('llm')
  const [searchQuery, setSearchQuery] = useState('')
  const [referenceSummary, setReferenceSummary] = useState('')
  const [savingReference, setSavingReference] = useState(false)
  const [speakerNamesDraft, setSpeakerNamesDraft] = useState({})
  const [savingSpeakers, setSavingSpeakers] = useState(false)
  const [includeTranscript, setIncludeTranscript] = useState(false)
  const [includeTechnicalDetails, setIncludeTechnicalDetails] = useState(false)
  const [optionsOpen, setOptionsOpen] = useState(false)
  const [transcriptMenuOpen, setTranscriptMenuOpen] = useState(false)
  const [rerunLanguage, setRerunLanguage] = useState('hi')
  const [rerunning, setRerunning] = useState(false)
  const [rerunStatusText, setRerunStatusText] = useState('')
  const [rerunJobId, setRerunJobId] = useState(null)
  const [rerunStopOpen, setRerunStopOpen] = useState(false)
  const [rerunCancelling, setRerunCancelling] = useState(false)
  const [rerunSlowCancel, setRerunSlowCancel] = useState(false)
  const rerunCancelStartRef = useRef(null)
  const [highlightedSegIdx, setHighlightedSegIdx] = useState(null)
  const segmentRefs = useRef({})
  const rerunSectionRef = useRef(null)
  const rerunPollRef = useRef(null)
  const optionsPopoverRef = useRef(null)
  const transcriptPopoverRef = useRef(null)

  useEffect(() => {
    function handleOutsideClick(event) {
      if (optionsPopoverRef.current && !optionsPopoverRef.current.contains(event.target)) {
        setOptionsOpen(false)
      }
      if (transcriptPopoverRef.current && !transcriptPopoverRef.current.contains(event.target)) {
        setTranscriptMenuOpen(false)
      }
    }
    function handleEscape(event) {
      if (event.key === 'Escape') {
        setOptionsOpen(false)
        setTranscriptMenuOpen(false)
      }
    }
    document.addEventListener('mousedown', handleOutsideClick)
    document.addEventListener('keydown', handleEscape)
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick)
      document.removeEventListener('keydown', handleEscape)
      if (rerunPollRef.current) clearInterval(rerunPollRef.current)
    }
  }, [])

  useEffect(() => {
    if (!rerunCancelling) {
      rerunCancelStartRef.current = null
      setRerunSlowCancel(false)
      return undefined
    }
    if (!rerunCancelStartRef.current) {
      rerunCancelStartRef.current = Date.now()
    }
    const timer = setInterval(() => {
      if (rerunCancelStartRef.current && Date.now() - rerunCancelStartRef.current >= 10000) {
        setRerunSlowCancel(true)
      }
    }, 500)
    return () => clearInterval(timer)
  }, [rerunCancelling])

  async function handleConfirmRerunStop() {
    if (!rerunJobId) return
    setRerunStopOpen(false)
    setRerunCancelling(true)
    setRerunSlowCancel(false)
    rerunCancelStartRef.current = Date.now()
    setRerunStatusText('Stopping processing...')
    try {
      const res = await cancelJob(rerunJobId)
      if (res?.status === 'cancelled') {
        if (rerunPollRef.current) {
          clearInterval(rerunPollRef.current)
          rerunPollRef.current = null
        }
        setRerunning(false)
        setRerunJobId(null)
        setRerunCancelling(false)
        setRerunSlowCancel(false)
        setRerunStatusText('')
        toast.info('Processing stopped')
      }
    } catch (err) {
      setRerunCancelling(false)
      toast.error(err?.response?.data?.detail || 'Failed to stop re-transcription.')
    }
  }

  useEffect(() => {
    let cancelled = false
    async function load() {
      setLoading(true)
      setError('')
      try {
        const data = await getMeetingDetail(id)
        if (!cancelled) {
          setMeeting(data)
          setReferenceSummary(data?.reference_summary || '')
          setSpeakerNamesDraft(data?.speaker_names || {})
          if (data?.language && data.language !== 'hi') {
            setRerunLanguage('hi')
          } else {
            setRerunLanguage('en')
          }
          if (data?.summarization_method) {
            setCompareTab(data.summarization_method)
          }
        }
      } catch (err) {
        if (!cancelled) {
          const msg =
            err?.response?.data?.detail ||
            err?.message ||
            'Failed to load meeting results.'
          setError(msg)
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [id])

  const speakerColorMap = useMemo(() => {
    const map = {}
    const speakers = meeting?.speaker_talk_time || []
    speakers.forEach((s, idx) => {
      map[s.speaker] = SPEAKER_COLORS[idx % SPEAKER_COLORS.length]
    })
    return map
  }, [meeting])

  const savedSpeakerNames = meeting?.speaker_names || {}

  function resolveSpeakerName(rawLabel) {
    const clean = String(rawLabel || '').trim()
    if (!clean) return 'Speaker 1'
    const draftVal = speakerNamesDraft[clean]
    if (draftVal !== undefined) {
      return draftVal.trim() || clean
    }
    return savedSpeakerNames[clean]?.trim() || clean
  }

  const displayTalkTime = useMemo(
    () =>
      (meeting?.speaker_talk_time || []).map((s) => ({
        ...s,
        rawSpeaker: s.speaker,
        speaker:
          (speakerNamesDraft[s.speaker] ?? savedSpeakerNames[s.speaker] ?? '').trim() ||
          s.speaker,
      })),
    [meeting, speakerNamesDraft, savedSpeakerNames]
  )

  const filteredSegments = useMemo(() => {
    const segments = meeting?.segments || []
    const q = searchQuery.trim().toLowerCase()
    if (!q) return segments
    return segments.filter((seg) => {
      const displaySpk =
        (speakerNamesDraft[seg.speaker] ?? savedSpeakerNames[seg.speaker] ?? '').trim() ||
        seg.speaker ||
        ''
      return (
        seg.text?.toLowerCase().includes(q) ||
        seg.speaker?.toLowerCase().includes(q) ||
        displaySpk.toLowerCase().includes(q)
      )
    })
  }, [meeting, searchQuery, speakerNamesDraft, savedSpeakerNames])

  useEffect(() => {
    const requestedTab = searchParams.get('tab')
    if (requestedTab === 'transcript') {
      setActiveTab('transcript')
    }
  }, [searchParams])

  useEffect(() => {
    if (activeTab !== 'transcript' || !filteredSegments.length) return
    const targetStart = searchParams.get('start')
    const targetSecRaw = searchParams.get('sec')
    if (!targetStart && targetSecRaw === null) return

    let matchIdx = -1
    if (targetStart) {
      matchIdx = filteredSegments.findIndex(
        (seg) => seg.start_str === targetStart
      )
    }
    if (matchIdx === -1 && targetSecRaw !== null) {
      const targetSec = Number(targetSecRaw)
      if (!Number.isNaN(targetSec)) {
        let bestDiff = Infinity
        filteredSegments.forEach((seg, idx) => {
          const diff = Math.abs(Number(seg.start ?? 0) - targetSec)
          if (diff < bestDiff) {
            bestDiff = diff
            matchIdx = idx
          }
        })
      }
    }

    if (matchIdx >= 0) {
      setHighlightedSegIdx(matchIdx)
      const timer = setTimeout(() => {
        const el = segmentRefs.current[matchIdx]
        if (el) {
          el.scrollIntoView({ behavior: 'smooth', block: 'center' })
        }
      }, 100)
      return () => clearTimeout(timer)
    }
  }, [activeTab, filteredSegments, searchParams])

  function handleExport(format, reportType = 'mom') {
    const label =
      reportType === 'comparison'
        ? 'comparison report'
        : reportType === 'transcript'
        ? 'transcript'
        : 'MOM report'
    toast.success(`Downloading ${format.toUpperCase()} ${label}...`)
    const exportUrl = getExportUrl(id, format, reportType, {
      includeTranscript,
      includeTechnicalDetails,
    })
    window.open(exportUrl, '_blank', 'noopener,noreferrer')
    setTranscriptMenuOpen(false)
  }

  async function handleSaveSpeakerNames(e) {
    e?.preventDefault()
    setSavingSpeakers(true)
    try {
      const payload = {}
      ;(meeting?.speaker_talk_time || []).forEach((s) => {
        const val = (speakerNamesDraft[s.speaker] || '').trim()
        if (val && val !== s.speaker) {
          payload[s.speaker] = val
        }
      })
      const updated = await updateSpeakerNames(id, payload)
      setMeeting(updated)
      setSpeakerNamesDraft(updated?.speaker_names || {})
      toast.success('Speaker names saved for transcript and exports.')
    } catch (err) {
      toast.error(err?.response?.data?.detail || 'Failed to save speaker names.')
    } finally {
      setSavingSpeakers(false)
    }
  }

  async function handleSaveReferenceSummary(nextText) {
    setSavingReference(true)
    try {
      const updated = await updateReferenceSummary(id, nextText)
      setMeeting(updated)
      setReferenceSummary(updated?.reference_summary || '')
      toast.success(
        (nextText || '').trim()
          ? 'Reference summary saved and ROUGE scores updated.'
          : 'Reference summary cleared.'
      )
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Failed to save reference summary.'
      toast.error(msg)
    } finally {
      setSavingReference(false)
    }
  }

  const comparison = meeting?.comparison
  const comparisonKeys = comparison ? Object.keys(comparison) : []
  const validComparisonEntries = comparisonKeys
    .map((k) => comparison[k])
    .filter((item) => item && !item.error && !item.skipped)
  const hasSavedReference = Boolean(
    meeting?.reference_summary && meeting.reference_summary.trim()
  )
  const hasRougeScores =
    hasSavedReference &&
    validComparisonEntries.some(
      (item) => item.rouge_1 !== null && item.rouge_1 !== undefined
    )

  const bestMetrics = useMemo(() => {
    if (!validComparisonEntries.length) return {}
    const pickBest = (field, mode) => {
      const vals = validComparisonEntries
        .map((e) => e[field])
        .filter((v) => v !== null && v !== undefined && !Number.isNaN(Number(v)))
        .map(Number)
      if (!vals.length) return null
      return mode === 'min' ? Math.min(...vals) : Math.max(...vals)
    }
    return {
      processing_time_sec: pickBest('processing_time_sec', 'min'),
      summary_word_count: pickBest('summary_word_count', 'min'),
      compression_ratio: pickBest('compression_ratio', 'min'),
      rouge_1: hasRougeScores ? pickBest('rouge_1', 'max') : null,
      rouge_2: hasRougeScores ? pickBest('rouge_2', 'max') : null,
      rouge_l: hasRougeScores ? pickBest('rouge_l', 'max') : null,
    }
  }, [meeting, hasRougeScores])

  const estimatedTranscriptPages = useMemo(() => {
    const segs = meeting?.segments || []
    const wordCount =
      Number(meeting?.stats?.word_count) ||
      segs.reduce(
        (acc, s) => acc + String(s.text || '').trim().split(/\s+/).filter(Boolean).length,
        0
      )
    return Math.max(1, Math.ceil((wordCount || segs.length * 16) / 420))
  }, [meeting])

  if (loading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-10 w-64" />
        <div className="grid gap-4 sm:grid-cols-3">
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
        </div>
        <Skeleton className="h-64" />
        <Skeleton className="h-80" />
      </div>
    )
  }

  if (error || !meeting) {
    return (
      <Card className="p-8 text-center">
        <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-red-50 text-red-600 dark:bg-red-950/40 dark:text-red-400">
          <AlertCircle className="h-6 w-6" />
        </div>
        <h2 className="text-lg font-semibold text-navy dark:text-slate-100">Unable to load meeting</h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          {error || 'This meeting record could not be found.'}
        </p>
        <div className="mt-5">
          <Link to="/history">
            <Button variant="navy">Back to History</Button>
          </Link>
        </div>
      </Card>
    )
  }

  const stats = meeting.stats || {}
  const summary = meeting.summary || {}
  const keyPoints = summary.key_points || []
  const decisions = summary.decisions || []
  const actionItems = meeting.action_items || []
  const talkTime = meeting.speaker_talk_time || []
  const methodKey = meeting.used_method || meeting.summarization_method || 'llm'
  const requestedMethodKey = meeting.requested_method || methodKey
  const methodMeta = getMethodMeta(methodKey)
  const requestedMethodMeta = getMethodMeta(requestedMethodKey)
  const methodWasSwitched = requestedMethodKey !== methodKey

  const decisionsAvailable =
    summary.decisions_available ?? methodKey === 'llm'
  const actionsAvailable =
    summary.action_items_available ?? methodKey === 'llm'

  return (
    <div className="space-y-6">
      {/* Header & Exports */}
      <div className="flex flex-col gap-4 rounded-2xl bg-navy p-6 text-white shadow-soft sm:flex-row sm:items-center sm:justify-between">
        <div className="space-y-1.5">
          <Link
            to="/history"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-teal-light hover:underline"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            All Meetings
          </Link>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight">{meeting.title}</h1>
            <Badge variant="default" className="bg-mint text-navy">
              {methodMeta.shortLabel}
            </Badge>
            {methodWasSwitched && (
              <Badge
                variant="outline"
                className="border-amber-300/70 bg-amber-500/20 text-amber-100"
              >
                Requested: {requestedMethodMeta.shortLabel}, used: {methodMeta.shortLabel}
              </Badge>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
            <span>{meeting.filename}</span>
            {meeting.created_at && (
              <>
                <span>•</span>
                <span>{formatLocalDateTime(meeting.created_at)}</span>
              </>
            )}
            <span>•</span>
            <span>
              {getLanguageName(meeting.language)} ({String(meeting.language || 'en').toUpperCase()})
            </span>
            {meeting.language_confidence !== null &&
              meeting.language_confidence !== undefined && (
                <span className="rounded-full bg-white/10 px-2 py-0.5 text-[11px] font-medium text-teal-light">
                  {Math.round(Number(meeting.language_confidence) * 100)}% confidence
                  {(meeting.detection_mode === 'auto' || meeting.detection_mode === 'auto_majority') ? ' (auto)' : ''}
                </span>
              )}
            {meeting.quality_level && (
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  meeting.quality_level === 'Poor'
                    ? 'bg-amber-400/20 text-amber-200'
                    : meeting.quality_level === 'Fair'
                    ? 'bg-yellow-400/20 text-yellow-200'
                    : 'bg-emerald-400/20 text-emerald-200'
                }`}
              >
                Quality: {meeting.quality_level}
              </span>
            )}
            <span>•</span>
            <span>Whisper ({meeting.whisper_model})</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Button
            onClick={() => handleExport('pdf')}
            className="bg-teal text-white hover:bg-teal-dark"
          >
            <Download className="h-4 w-4" />
            Download PDF
          </Button>
          <Button
            variant="outline"
            onClick={() => handleExport('docx')}
            className="border-white/20 bg-white/10 text-white hover:bg-white/20 hover:text-white"
          >
            <FileText className="h-4 w-4" />
            Download DOCX
          </Button>

          {/* Export Options Popover */}
          <div className="relative" ref={optionsPopoverRef}>
            <Button
              type="button"
              variant="outline"
              aria-expanded={optionsOpen}
              aria-haspopup="true"
              onClick={() => {
                setOptionsOpen((o) => !o)
                setTranscriptMenuOpen(false)
              }}
              className="border-white/20 bg-white/10 text-white hover:bg-white/20 hover:text-white"
            >
              <SlidersHorizontal className="h-4 w-4" />
              Export Options
              {(includeTranscript || includeTechnicalDetails) && (
                <span className="ml-0.5 rounded-full bg-teal px-1.5 py-0.2 text-[10px] font-bold text-white">
                  {(includeTranscript ? 1 : 0) + (includeTechnicalDetails ? 1 : 0)}
                </span>
              )}
              <ChevronDown className="h-3.5 w-3.5 opacity-80" />
            </Button>

            {optionsOpen && (
              <div
                role="dialog"
                aria-label="Export options"
                className="absolute right-0 z-30 mt-2 w-72 rounded-xl border border-slate-200 bg-white p-4 text-left text-slate-800 shadow-xl dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  MOM Report Options
                </p>
                <div className="space-y-3">
                  <label className="flex cursor-pointer items-start gap-2.5 text-sm">
                    <input
                      type="checkbox"
                      checked={includeTranscript}
                      onChange={(e) => setIncludeTranscript(e.target.checked)}
                      className="mt-0.5 h-4 w-4 rounded border-slate-300 text-teal focus:ring-teal"
                    />
                    <span>
                      <span className="block font-medium">Include full transcript</span>
                      <span className="block text-xs text-slate-500 dark:text-slate-400">
                        Compact appendix on a new page (off by default)
                      </span>
                    </span>
                  </label>

                  {includeTranscript && (
                    <div className="rounded-lg border border-teal/30 bg-mint-soft px-3 py-2 text-xs font-medium text-navy dark:border-teal/40 dark:bg-teal/15 dark:text-mint">
                      +{estimatedTranscriptPages}{' '}
                      {estimatedTranscriptPages === 1 ? 'page' : 'pages'} expected when compact transcript appendix is included.
                    </div>
                  )}

                  <label className="flex cursor-pointer items-start gap-2.5 text-sm">
                    <input
                      type="checkbox"
                      checked={includeTechnicalDetails}
                      onChange={(e) => setIncludeTechnicalDetails(e.target.checked)}
                      className="mt-0.5 h-4 w-4 rounded border-slate-300 text-teal focus:ring-teal"
                    />
                    <span>
                      <span className="block font-medium">Include technical details</span>
                      <span className="block text-xs text-slate-500 dark:text-slate-400">
                        Whisper model, method &amp; processing time
                      </span>
                    </span>
                  </label>
                </div>
              </div>
            )}
          </div>

          {/* Standalone Download Transcript Dropdown */}
          <div className="relative" ref={transcriptPopoverRef}>
            <Button
              type="button"
              variant="outline"
              aria-expanded={transcriptMenuOpen}
              aria-haspopup="true"
              onClick={() => {
                setTranscriptMenuOpen((o) => !o)
                setOptionsOpen(false)
              }}
              className="border-teal-light/40 bg-teal/20 text-white hover:bg-teal/30 hover:text-white"
            >
              <MessageSquareText className="h-4 w-4" />
              Download transcript
              <ChevronDown className="h-3.5 w-3.5 opacity-80" />
            </Button>

            {transcriptMenuOpen && (
              <div
                role="menu"
                aria-label="Download transcript formats"
                className="absolute right-0 z-30 mt-2 w-48 rounded-xl border border-slate-200 bg-white p-1.5 text-left text-slate-800 shadow-xl dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport('pdf', 'transcript')}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium hover:bg-mint-soft hover:text-navy dark:hover:bg-teal/20 dark:hover:text-white"
                >
                  <Download className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                  Transcript PDF (.pdf)
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport('docx', 'transcript')}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium hover:bg-mint-soft hover:text-navy dark:hover:bg-teal/20 dark:hover:text-white"
                >
                  <FileText className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                  Transcript DOCX (.docx)
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExport('txt', 'transcript')}
                  className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium hover:bg-mint-soft hover:text-navy dark:hover:bg-teal/20 dark:hover:text-white"
                >
                  <MessageSquareText className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                  Transcript TXT (.txt)
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Low Transcript Quality Yellow Warning Banner */}
      {meeting.quality_level === 'Poor' && (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-2xl border border-amber-300 bg-amber-50 px-5 py-4 text-sm text-amber-950 shadow-sm dark:border-amber-700/80 dark:bg-amber-950/40 dark:text-amber-100 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
            <div>
              <p className="font-semibold">
                {summary.quality_warning ||
                  'Transcript quality is low. Results may be inaccurate. Try a larger Whisper model, a clear recording, or set the correct language.'}
              </p>
              {meeting.quality_metrics && (
                <p className="mt-1 text-xs opacity-85">
                  Unclear segments: {Math.round((meeting.quality_metrics.unclear_share || 0) * 100)}%
                  {' · '}Repetition: {Math.round((meeting.quality_metrics.repetition_ratio || 0) * 100)}%
                  {meeting.quality_metrics.avg_logprob !== null &&
                    meeting.quality_metrics.avg_logprob !== undefined && (
                      <> · Avg confidence (logprob): {meeting.quality_metrics.avg_logprob}</>
                    )}
                </p>
              )}
            </div>
          </div>
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() =>
              rerunSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
            }
            className="shrink-0 border-amber-400 bg-white text-amber-900 hover:bg-amber-100 dark:border-amber-700 dark:bg-amber-900/50 dark:text-amber-100 dark:hover:bg-amber-900"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Re-run
          </Button>
        </div>
      )}

      {/* Wrong Language? Re-run Control */}
      <div
        ref={rerunSectionRef}
        className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:flex-row sm:items-center sm:justify-between"
      >
        <div className="text-xs text-slate-600 dark:text-slate-300">
          <span className="font-semibold text-navy dark:text-slate-100">
            Wrong language? Re-run with a different language:
          </span>{' '}
          <span>
            {meeting.can_rerun
              ? 'Re-transcribes saved audio using your chosen script and refreshes the summary.'
              : 'Original audio is not stored for this older meeting — re-upload to re-run.'}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 sm:shrink-0">
          <div className="w-52">
            <FancySelect
              ariaLabel="Re-run Language"
              value={rerunLanguage}
              onValueChange={setRerunLanguage}
              groups={RERUN_LANGUAGE_GROUPS}
              searchable
              searchPlaceholder="Choose language..."
              disabled={rerunning || !meeting.can_rerun}
            />
          </div>
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={rerunning || !meeting.can_rerun}
            onClick={async () => {
              setRerunning(true)
              setRerunCancelling(false)
              setRerunSlowCancel(false)
              setRerunStatusText('Starting re-transcription...')
              try {
                const res = await retranscribeMeeting(meeting.id, {
                  language: rerunLanguage,
                })
                setRerunJobId(res.job_id)
                if (rerunPollRef.current) clearInterval(rerunPollRef.current)
                rerunPollRef.current = setInterval(async () => {
                  try {
                    const statusData = await getJobStatus(res.job_id)
                    const pct = statusData.progress ?? 0
                    const etaPart =
                      statusData.eta_seconds !== null &&
                      statusData.eta_seconds !== undefined &&
                      statusData.status !== 'done' &&
                      statusData.status !== 'failed' &&
                      statusData.status !== 'cancelled'
                        ? ` · ~${statusData.eta_seconds}s left`
                        : ''
                    setRerunStatusText(`${statusData.stage_label || 'Re-running...'} (${pct}%${etaPart})`)
                    if (statusData.status === 'done') {
                      clearInterval(rerunPollRef.current)
                      rerunPollRef.current = null
                      const updated = await getMeetingDetail(meeting.id)
                      setMeeting(updated)
                      setRerunning(false)
                      setRerunJobId(null)
                      setRerunCancelling(false)
                      setRerunSlowCancel(false)
                      setRerunStatusText('')
                      toast.success(`Re-transcribed in ${getLanguageName(rerunLanguage)}!`)
                    } else if (statusData.status === 'cancelled') {
                      clearInterval(rerunPollRef.current)
                      rerunPollRef.current = null
                      setRerunning(false)
                      setRerunJobId(null)
                      setRerunCancelling(false)
                      setRerunSlowCancel(false)
                      setRerunStopOpen(false)
                      setRerunStatusText('')
                      toast.info('Processing stopped')
                    } else if (statusData.status === 'failed') {
                      clearInterval(rerunPollRef.current)
                      rerunPollRef.current = null
                      setRerunning(false)
                      setRerunJobId(null)
                      setRerunCancelling(false)
                      setRerunSlowCancel(false)
                      setRerunStatusText('')
                      toast.error(statusData.error || 'Re-transcription failed.')
                    }
                  } catch (pollErr) {
                    clearInterval(rerunPollRef.current)
                    rerunPollRef.current = null
                    setRerunning(false)
                    setRerunJobId(null)
                    setRerunCancelling(false)
                    setRerunSlowCancel(false)
                    setRerunStatusText('')
                    toast.error(pollErr?.message || 'Lost connection while re-running.')
                  }
                }, 2000)
              } catch (err) {
                setRerunning(false)
                setRerunJobId(null)
                setRerunCancelling(false)
                setRerunSlowCancel(false)
                setRerunStatusText('')
                toast.error(
                  err?.response?.data?.detail || 'Failed to start re-transcription.'
                )
              }
            }}
          >
            {rerunning ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {rerunCancelling && rerunSlowCancel
                  ? 'Finishing the current step...'
                  : rerunStatusText || 'Re-running...'}
              </>
            ) : (
              <>
                <RefreshCw className="h-3.5 w-3.5" />
                Re-run
              </>
            )}
          </Button>
          {rerunning && rerunJobId && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={rerunCancelling}
              onClick={() => setRerunStopOpen(true)}
              className="border-red-300 text-red-600 hover:bg-red-50 hover:text-red-700 dark:border-red-800 dark:text-red-400 dark:hover:bg-red-950/60"
            >
              {rerunCancelling ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {rerunSlowCancel ? 'Finishing the current step...' : 'Stopping...'}
                </>
              ) : (
                <>
                  <Square className="h-3.5 w-3.5 fill-current" />
                  Stop
                </>
              )}
            </Button>
          )}
        </div>
      </div>

      <Dialog open={rerunStopOpen} onOpenChange={setRerunStopOpen}>
        <DialogHeader>
          <DialogTitle>Stop processing? Progress will be lost.</DialogTitle>
          <DialogDescription>
            The re-transcription run will stop and your existing meeting results will remain unchanged.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            onClick={() => setRerunStopOpen(false)}
          >
            Keep Running
          </Button>
          <Button
            type="button"
            variant="destructive"
            onClick={handleConfirmRerunStop}
          >
            Stop Processing
          </Button>
        </DialogFooter>
      </Dialog>

      {/* Stat Cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <Card className="border-teal/25 bg-mint-soft/70 hover:-translate-y-0.5 hover:shadow-soft dark:border-teal/30 dark:bg-slate-900">
          <CardContent className="flex items-center justify-between p-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Duration
              </p>
              <p className="mt-1 text-2xl font-bold text-navy dark:text-white">
                {formatDuration(stats.duration_sec)}
              </p>
            </div>
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
              <Clock className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>

        <Card className="border-teal/25 bg-mint-soft/70 hover:-translate-y-0.5 hover:shadow-soft dark:border-teal/30 dark:bg-slate-900">
          <CardContent className="flex items-center justify-between p-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Speakers
              </p>
              <p className="mt-1 text-2xl font-bold text-navy dark:text-white">
                {stats.speaker_count ?? 0}
              </p>
            </div>
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
              <Users className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>

        <Card className="border-teal/25 bg-mint-soft/70 hover:-translate-y-0.5 hover:shadow-soft dark:border-teal/30 dark:bg-slate-900">
          <CardContent className="flex items-center justify-between p-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Word Count
              </p>
              <p className="mt-1 text-2xl font-bold text-navy dark:text-white">
                {stats.word_count ?? 0}
              </p>
            </div>
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
              <MessageSquareText className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Speaker Talk-Time Chart & Editable Speaker Names */}
      <Card className="hover:shadow-soft">
        <CardHeader>
          <CardTitle>Speaker Talk-Time Distribution</CardTitle>
          <CardDescription>
            Speaking duration (seconds) and share across identified speakers. Rename any speaker below to update transcript &amp; exported MOM reports.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {displayTalkTime.length > 0 && (
            <form
              onSubmit={handleSaveSpeakerNames}
              className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50"
            >
              {displayTalkTime.map((s) => (
                <div key={s.rawSpeaker} className="min-w-[160px] flex-1">
                  <label
                    htmlFor={`spk-rename-${s.rawSpeaker}`}
                    className="mb-1 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-300"
                  >
                    <Pencil className="h-3 w-3 text-teal-dark dark:text-teal-light" />
                    {s.rawSpeaker}
                  </label>
                  <Input
                    id={`spk-rename-${s.rawSpeaker}`}
                    value={speakerNamesDraft[s.rawSpeaker] ?? ''}
                    onChange={(e) =>
                      setSpeakerNamesDraft((prev) => ({
                        ...prev,
                        [s.rawSpeaker]: e.target.value,
                      }))
                    }
                    placeholder={s.rawSpeaker}
                    className="h-8 text-xs"
                  />
                </div>
              ))}
              <Button
                type="submit"
                size="sm"
                variant="outline"
                disabled={savingSpeakers}
                className="shrink-0"
              >
                {savingSpeakers ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Save className="h-3.5 w-3.5" />
                )}
                Save Names
              </Button>
            </form>
          )}
          {displayTalkTime.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={displayTalkTime}
                  margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={isDark ? '#1E293B' : '#E2E8F0'} />
                  <XAxis dataKey="speaker" tick={{ fill: isDark ? '#CBD5E1' : '#0B1F3A', fontSize: 12 }} />
                  <YAxis
                    tick={{ fill: isDark ? '#94A3B8' : '#475569', fontSize: 12 }}
                    unit="s"
                  />
                  <Tooltip
                    formatter={(val, _name, props) => [
                      `${val}s (${props?.payload?.percentage ?? 0}%)`,
                      'Talk Time',
                    ]}
                    contentStyle={{
                      borderRadius: '12px',
                      backgroundColor: isDark ? '#0F172A' : '#FFFFFF',
                      borderColor: isDark ? '#334155' : '#E2E8F0',
                      color: isDark ? '#F1F5F9' : '#0F172A',
                    }}
                    itemStyle={{
                      color: isDark ? '#F1F5F9' : '#0F172A',
                    }}
                    labelStyle={{
                      color: isDark ? '#2DD4BF' : '#0B1F3A',
                      fontWeight: 600,
                    }}
                  />
                  <Bar dataKey="seconds" radius={[8, 8, 0, 0]} maxBarSize={64}>
                    {displayTalkTime.map((entry, index) => (
                      <Cell
                        key={entry.rawSpeaker}
                        fill={
                          SPEAKER_COLORS[index % SPEAKER_COLORS.length].bar
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-6 text-center text-sm text-slate-500">
              No speaker talk-time segments recorded for this file.
            </p>
          )}
        </CardContent>
      </Card>

      {/* Tabs: Summary / Transcript / Action Items */}
      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList>
          <TabsTrigger value="summary">
            <Sparkles className="h-4 w-4" />
            Summary
          </TabsTrigger>
          <TabsTrigger value="transcript">
            <MessageSquareText className="h-4 w-4" />
            Transcript
          </TabsTrigger>
          <TabsTrigger value="actions">
            <ListChecks className="h-4 w-4" />
            Action Items ({actionsAvailable ? actionItems.length : 'N/A'})
          </TabsTrigger>
        </TabsList>

        {/* TAB: Summary */}
        <TabsContent value="summary" className="space-y-4">
          <Card className="border-l-4 border-l-teal hover:shadow-soft">
            <CardHeader className="flex flex-row items-center justify-between gap-2">
              <CardTitle>Overview</CardTitle>
              <div className="flex flex-wrap items-center gap-2">
                {methodWasSwitched && (
                  <Badge variant="outline" className="border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
                    Requested: {requestedMethodMeta.shortLabel}, used: {methodMeta.shortLabel}
                  </Badge>
                )}
                <Badge variant={methodMeta.badgeVariant}>
                  {methodMeta.shortLabel}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {(methodWasSwitched || summary.note) && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                  <div>
                    {methodWasSwitched && (
                      <span className="font-semibold">
                        Requested: {requestedMethodMeta.shortLabel}, used: {methodMeta.shortLabel}.{' '}
                      </span>
                    )}
                    {summary.note && <span>{summary.note}</span>}
                  </div>
                </div>
              )}
              <p
                dir={getTextDir(summary.overview, meeting.language)}
                className="whitespace-pre-line text-sm leading-relaxed text-slate-700 dark:text-slate-200"
              >
                {summary.overview || 'No executive overview generated.'}
              </p>
            </CardContent>
          </Card>

          <div className="grid gap-4 md:grid-cols-2">
            <Card className="hover:shadow-soft">
              <CardHeader>
                <CardTitle>Key Points</CardTitle>
              </CardHeader>
              <CardContent>
                {keyPoints.length > 0 ? (
                  <ul className="space-y-2.5 text-sm text-slate-700 dark:text-slate-200">
                    {keyPoints.map((pt, i) => (
                      <li
                        key={i}
                        dir={getTextDir(pt, meeting.language)}
                        className="flex items-start gap-2.5"
                      >
                        <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-teal" />
                        <span>{pt}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-slate-500 dark:text-slate-400">
                    No key points extracted for this meeting.
                  </p>
                )}
              </CardContent>
            </Card>

            <Card className="bg-mint-soft/40 hover:shadow-soft dark:bg-slate-900/90">
              <CardHeader>
                <CardTitle>Decisions</CardTitle>
              </CardHeader>
              <CardContent>
                {!decisionsAvailable ? (
                  <p className="text-sm italic text-slate-500 dark:text-slate-400">
                    Not available for this method
                  </p>
                ) : decisions.length > 0 ? (
                  <ul className="space-y-2.5 text-sm text-slate-700 dark:text-slate-200">
                    {decisions.map((dec, i) => (
                      <li
                        key={i}
                        dir={getTextDir(dec, meeting.language)}
                        className="flex items-start gap-2.5"
                      >
                        <CheckSquare className="mt-0.5 h-4 w-4 shrink-0 text-teal-dark dark:text-teal-light" />
                        <span>{dec}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-slate-500 dark:text-slate-400">
                    No explicit decisions detected in the transcript.
                  </p>
                )}
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        {/* TAB: Transcript */}
        <TabsContent value="transcript">
          <Card>
            <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle>Speaker Timeline</CardTitle>
                <CardDescription>
                  {filteredSegments.length} of {meeting.segments?.length || 0} segments shown
                </CardDescription>
              </div>
              <div className="relative w-full sm:w-72">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <Input
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search transcript or speaker..."
                  className="pl-9"
                />
              </div>
            </CardHeader>
            <CardContent>
              {filteredSegments.length > 0 ? (
                <div className="max-h-[540px] space-y-3 overflow-y-auto pr-1">
                  {filteredSegments.map((seg, idx) => {
                    const colorStyle =
                      speakerColorMap[seg.speaker] || SPEAKER_COLORS[0]
                    const isHighlighted = highlightedSegIdx === idx
                    return (
                      <div
                        key={seg.id ?? idx}
                        ref={(el) => {
                          segmentRefs.current[idx] = el
                        }}
                        className={`rounded-xl border p-4 transition-colors ${
                          isHighlighted
                            ? 'border-teal bg-mint-soft/70 ring-2 ring-teal dark:bg-teal/15'
                            : 'border-slate-200 bg-slate-50/70 hover:border-teal/40 hover:bg-white dark:border-slate-800 dark:bg-slate-800/60 dark:hover:bg-slate-800'
                        }`}
                      >
                        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                          <span
                            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${colorStyle.badge}`}
                          >
                            {resolveSpeakerName(seg.speaker || 'Speaker 1')}
                          </span>
                          <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                            {seg.start_str || `${seg.start?.toFixed(1)}s`} &rarr;{' '}
                            {seg.end_str || `${seg.end?.toFixed(1)}s`}
                          </span>
                        </div>
                        <p
                          dir={getTextDir(seg.text, meeting.language)}
                          className="text-sm leading-relaxed text-slate-800 dark:text-slate-200"
                        >
                          {seg.text}
                        </p>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-200 py-10 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
                  {searchQuery
                    ? `No transcript segments match "${searchQuery}".`
                    : 'No transcript segments available.'}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* TAB: Action Items */}
        <TabsContent value="actions">
          <Card>
            <CardHeader>
              <CardTitle>Action Items</CardTitle>
              <CardDescription>
                Extracted deliverables, owners, and deadlines.
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!actionsAvailable ? (
                <div className="rounded-xl border border-dashed border-slate-200 py-10 text-center text-sm italic text-slate-500 dark:border-slate-700 dark:text-slate-400">
                  Not available for this method
                </div>
              ) : actionItems.length > 0 ? (
                <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-navy text-xs uppercase tracking-wider text-white dark:bg-slate-800">
                      <tr>
                        <th className="px-4 py-3 font-semibold">Task</th>
                        <th className="px-4 py-3 font-semibold">Owner</th>
                        <th className="px-4 py-3 font-semibold">Deadline</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 bg-white dark:divide-slate-800 dark:bg-slate-900">
                      {actionItems.map((item, idx) => (
                        <tr
                          key={idx}
                          className="transition-colors hover:bg-mint-soft/40 dark:hover:bg-slate-800/60"
                        >
                          <td className="px-4 py-3 font-medium text-slate-800 dark:text-slate-100">
                            {item.task}
                          </td>
                          <td className="px-4 py-3">
                            <Badge variant="teal">
                              {resolveSpeakerName(item.owner || item.assignee || 'Unassigned')}
                            </Badge>
                          </td>
                          <td className="px-4 py-3 text-slate-600 dark:text-slate-300">
                            {item.deadline || 'Not specified'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-200 py-10 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
                  No explicit action items were found in this meeting.
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>

      {/* Optional Compare All Methods Section */}
      {comparison && comparisonKeys.length > 0 && (
        <Card className="hover:shadow-soft">
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="flex items-center gap-2">
                <Layers className="h-5 w-5 text-teal-dark" />
                <CardTitle>Method Comparison (All Engines)</CardTitle>
              </div>
              <CardDescription>
                Side-by-side results and processing latency across LLM, BART, mT5 Multilingual, and Extractive (TextRank).
              </CardDescription>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => handleExport('pdf', 'comparison')}
              >
                <Download className="h-3.5 w-3.5" />
                Download comparison report
              </Button>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                onClick={() => handleExport('docx', 'comparison')}
              >
                <FileText className="h-3.5 w-3.5" />
                Comparison DOCX
              </Button>
            </div>
          </CardHeader>
          <CardContent>
            <Tabs value={compareTab} onValueChange={setCompareTab}>
              <TabsList className="flex-wrap">
                {comparisonKeys.map((mKey) => {
                  const item = comparison[mKey]
                  const meta = getMethodMeta(mKey)
                  return (
                    <TabsTrigger key={mKey} value={mKey}>
                      <span>{meta.shortLabel}</span>
                      <span className="ml-1 inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-navy dark:bg-slate-800 dark:text-slate-200">
                        <Timer className="h-3 w-3 text-teal-dark dark:text-teal-light" />
                        {item.skipped
                          ? 'Skipped'
                          : `${Number(item.processing_time_sec || 0).toFixed(2)}s`}
                      </span>
                    </TabsTrigger>
                  )
                })}
              </TabsList>

              {comparisonKeys.map((mKey) => {
                const item = comparison[mKey]
                return (
                  <TabsContent key={mKey} value={mKey} className="space-y-4">
                    {item.skipped ? (
                      <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-600 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300">
                        {item.note || 'Skipped for non-English audio (English-only model).'}
                      </div>
                    ) : item.error ? (
                      <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
                        {item.error}
                      </div>
                    ) : (
                      <>
                        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/60">
                          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                            <span className="text-xs font-semibold uppercase tracking-wider text-navy dark:text-slate-100">
                              Overview
                            </span>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <Badge variant="default">
                                {Number(item.processing_time_sec || 0).toFixed(2)}s
                              </Badge>
                              {item.compression_ratio !== null &&
                                item.compression_ratio !== undefined && (
                                  <Badge variant="outline" className="dark:border-slate-600 dark:text-slate-200">
                                    Compression: {Number(item.compression_ratio).toFixed(3)}
                                  </Badge>
                                )}
                              {hasRougeScores &&
                                item.rouge_l !== null &&
                                item.rouge_l !== undefined && (
                                  <Badge variant="teal">
                                    ROUGE-L: {Number(item.rouge_l).toFixed(4)}
                                  </Badge>
                                )}
                            </div>
                          </div>
                          <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700 dark:text-slate-200">
                            {item.overview || 'No summary text generated.'}
                          </p>
                        </div>

                        <div className="grid gap-4 md:grid-cols-2">
                          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                            <h4 className="mb-2 text-sm font-semibold text-navy dark:text-slate-100">
                              Key Points
                            </h4>
                            {item.key_points?.length > 0 ? (
                              <ul className="space-y-1.5 text-sm text-slate-700 dark:text-slate-200">
                                {item.key_points.map((pt, idx) => (
                                  <li key={idx} className="flex items-start gap-2">
                                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-teal" />
                                    <span>{pt}</span>
                                  </li>
                                ))}
                              </ul>
                            ) : (
                              <p className="text-sm text-slate-500 dark:text-slate-400">None</p>
                            )}
                          </div>

                          <div className="rounded-xl border border-slate-200 bg-mint-soft/40 p-4 dark:border-slate-800 dark:bg-slate-800/60">
                            <h4 className="mb-2 text-sm font-semibold text-navy dark:text-slate-100">
                              Decisions &amp; Action Items
                            </h4>
                            {!item.decisions_available && !item.action_items_available ? (
                              <p className="text-sm italic text-slate-500 dark:text-slate-400">
                                Not available for this method
                              </p>
                            ) : (
                              <div className="space-y-2 text-sm text-slate-700 dark:text-slate-200">
                                <p>
                                  <strong>Decisions:</strong>{' '}
                                  {item.decisions?.length || 0}
                                </p>
                                <p>
                                  <strong>Action Items:</strong>{' '}
                                  {item.action_items?.length || 0}
                                </p>
                              </div>
                            )}
                          </div>
                        </div>
                      </>
                    )}
                  </TabsContent>
                )
              })}
            </Tabs>

            {/* Optional Reference Summary & Evaluation Metrics Table */}
            <div className="mt-6 space-y-4 border-t border-slate-200 pt-5 dark:border-slate-800">
              <div className="space-y-2">
                <label
                  htmlFor="reference-summary-input"
                  className="block text-sm font-medium text-navy dark:text-slate-100"
                >
                  Reference summary (optional, used for ROUGE scores)
                </label>
                <div className="flex flex-col gap-2 sm:flex-row sm:items-start">
                  <textarea
                    id="reference-summary-input"
                    rows={2}
                    value={referenceSummary}
                    onChange={(e) => setReferenceSummary(e.target.value)}
                    placeholder="Paste a ground-truth summary here to compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores..."
                    className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-800 placeholder:text-slate-400 focus:border-teal focus:outline-none focus:ring-2 focus:ring-teal/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder:text-slate-500"
                  />
                  <div className="flex shrink-0 gap-2">
                    <Button
                      type="button"
                      variant="navy"
                      disabled={savingReference}
                      onClick={() => handleSaveReferenceSummary(referenceSummary)}
                    >
                      {savingReference ? 'Saving...' : 'Evaluate'}
                    </Button>
                    {(referenceSummary.trim() || hasSavedReference) && (
                      <Button
                        type="button"
                        variant="outline"
                        disabled={savingReference}
                        onClick={() => handleSaveReferenceSummary('')}
                      >
                        Clear
                      </Button>
                    )}
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
                <table className="w-full text-left text-sm">
                  <thead className="bg-navy text-xs uppercase tracking-wider text-white dark:bg-slate-800">
                    <tr>
                      <th className="px-4 py-2.5 font-semibold">Method</th>
                      <th className="px-4 py-2.5 font-semibold">Time</th>
                      <th className="px-4 py-2.5 font-semibold">Words</th>
                      <th className="px-4 py-2.5 font-semibold">Compression</th>
                      {hasRougeScores && (
                        <>
                          <th className="px-4 py-2.5 font-semibold">ROUGE-1</th>
                          <th className="px-4 py-2.5 font-semibold">ROUGE-2</th>
                          <th className="px-4 py-2.5 font-semibold">ROUGE-L</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 bg-white dark:divide-slate-800 dark:bg-slate-900">
                    {comparisonKeys.map((mKey) => {
                      const item = comparison[mKey]
                      const meta = getMethodMeta(mKey)
                      const isSkipped = Boolean(item?.skipped)
                      const isErr = Boolean(item?.error)
                      const isInactive = isErr || isSkipped
                      const isBest = (field) =>
                        !isInactive &&
                        item?.[field] !== null &&
                        item?.[field] !== undefined &&
                        bestMetrics[field] !== null &&
                        bestMetrics[field] !== undefined &&
                        Number(item[field]) === bestMetrics[field]

                      return (
                        <tr key={mKey} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                          <td className="px-4 py-2.5 font-medium text-navy dark:text-slate-100">
                            {item?.label || meta.shortLabel}
                          </td>
                          <td
                            className={`px-4 py-2.5 ${
                              isBest('processing_time_sec')
                                ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                : 'text-slate-700 dark:text-slate-300'
                            }`}
                          >
                            {isSkipped
                              ? 'Skipped'
                              : isErr
                              ? '—'
                              : `${Number(item.processing_time_sec || 0).toFixed(2)}s`}
                          </td>
                          <td
                            className={`px-4 py-2.5 ${
                              isBest('summary_word_count')
                                ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                : 'text-slate-700 dark:text-slate-300'
                            }`}
                          >
                            {isInactive ? '—' : item.summary_word_count ?? 0}
                          </td>
                          <td
                            className={`px-4 py-2.5 ${
                              isBest('compression_ratio')
                                ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                : 'text-slate-700 dark:text-slate-300'
                            }`}
                          >
                            {isInactive ||
                            item.compression_ratio === null ||
                            item.compression_ratio === undefined
                              ? '—'
                              : Number(item.compression_ratio).toFixed(3)}
                          </td>
                          {hasRougeScores && (
                            <>
                              <td
                                className={`px-4 py-2.5 ${
                                  isBest('rouge_1')
                                    ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                    : 'text-slate-700 dark:text-slate-300'
                                }`}
                              >
                                {isInactive ||
                                item.rouge_1 === null ||
                                item.rouge_1 === undefined
                                  ? '—'
                                  : Number(item.rouge_1).toFixed(4)}
                              </td>
                              <td
                                className={`px-4 py-2.5 ${
                                  isBest('rouge_2')
                                    ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                    : 'text-slate-700 dark:text-slate-300'
                                }`}
                              >
                                {isInactive ||
                                item.rouge_2 === null ||
                                item.rouge_2 === undefined
                                  ? '—'
                                  : Number(item.rouge_2).toFixed(4)}
                              </td>
                              <td
                                className={`px-4 py-2.5 ${
                                  isBest('rouge_l')
                                    ? 'bg-mint font-semibold text-navy dark:bg-teal/25 dark:text-mint'
                                    : 'text-slate-700 dark:text-slate-300'
                                }`}
                              >
                                {isInactive ||
                                item.rouge_l === null ||
                                item.rouge_l === undefined
                                  ? '—'
                                  : Number(item.rouge_l).toFixed(4)}
                              </td>
                            </>
                          )}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Ask About This Meeting (RAG Panel) */}
      <AskMeetingsPanel
        defaultMeetingId={id}
        meetingTitle={meeting.title}
        compact
      />
    </div>
  )
}
