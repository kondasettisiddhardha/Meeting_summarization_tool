import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileAudio,
  Globe,
  Languages,
  Layers,
  Loader2,
  Sparkles,
  Square,
  UploadCloud,
  X,
  Zap,
} from 'lucide-react'
import { toast } from 'sonner'
import { FancySelect } from '@/components/FancySelect'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import {
  Dialog,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Progress } from '@/components/ui/progress'
import { cancelJob, getHealthStatus, getJobStatus, uploadMeetingAudio } from '@/lib/api'
import {
  getLanguageName,
  isNonEnglishLanguage,
  LANGUAGE_GROUPS,
  OUTPUT_LANGUAGE_OPTIONS,
} from '@/lib/languages'
import { getMethodMeta, SUMMARIZATION_METHODS } from '@/lib/methods'
import { cn } from '@/lib/utils'

const STEPS = [
  { key: 'transcribing', label: 'Transcribing', desc: 'OpenAI Whisper ASR' },
  { key: 'diarizing', label: 'Identifying speakers', desc: 'Speaker clustering' },
  { key: 'summarizing', label: 'Summarizing', desc: 'Summary & insights' },
]

const STEP_ORDER = {
  transcribing: 0,
  diarizing: 1,
  summarizing: 2,
  done: 3,
}

const WHISPER_OPTIONS = [
  {
    value: 'tiny',
    label: 'Tiny',
    hint: 'Fastest, lowest accuracy',
  },
  {
    value: 'base',
    label: 'Base',
    hint: 'Balanced speed & accuracy',
    isDefault: true,
  },
  {
    value: 'small',
    label: 'Small',
    hint: 'Slower, more accurate',
  },
  {
    value: 'medium',
    label: 'Medium',
    hint: 'Slower, more accurate',
  },
  {
    value: 'large',
    label: 'Large',
    hint: 'Slower, more accurate (GPU required — not enabled on server)',
    disabled: true,
  },
]

const SPEAKER_SEGMENTS = [
  { value: 'auto', label: 'Auto' },
  { value: '1', label: '1' },
  { value: '2', label: '2' },
  { value: '3', label: '3' },
  { value: '4', label: '4' },
  { value: '5', label: '5+' },
]

function formatEta(seconds) {
  if (seconds === null || seconds === undefined) return null
  const sec = Math.max(0, Math.round(Number(seconds)))
  if (sec <= 1) return 'Wrapping up...'
  if (sec < 60) return `~${sec}s remaining`
  const m = Math.floor(sec / 60)
  const s = sec % 60
  return `~${m}m ${s}s remaining`
}

const METHOD_ICONS = {
  llm: Sparkles,
  bart: Cpu,
  mt5: Globe,
  extractive: Zap,
}

function formatBytes(bytes) {
  if (!bytes) return '0 KB'
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function UploadPage() {
  const navigate = useNavigate()
  const fileInputRef = useRef(null)
  const pollRef = useRef(null)

  const [file, setFile] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [title, setTitle] = useState('')
  const [whisperModel, setWhisperModel] = useState('base')
  const [numSpeakers, setNumSpeakers] = useState('auto')
  const [language, setLanguage] = useState('auto')
  const [outputLanguage, setOutputLanguage] = useState('same')
  const [summarizationMethod, setSummarizationMethod] = useState('llm')
  const [compareAll, setCompareAll] = useState(false)

  const [submitting, setSubmitting] = useState(false)
  const [job, setJob] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')
  const [methodSwitchNotice, setMethodSwitchNotice] = useState('')
  const [cudaAvailable, setCudaAvailable] = useState(null)
  const [stopDialogOpen, setStopDialogOpen] = useState(false)
  const [cancellingRequested, setCancellingRequested] = useState(false)
  const [slowCancelling, setSlowCancelling] = useState(false)
  const cancelStartRef = useRef(null)
  const notifiedSwitchJobRef = useRef(null)

  const isNonEnglish = isNonEnglishLanguage(language)
  const isLowModelForNonEnglish =
    isNonEnglish && (whisperModel === 'tiny' || whisperModel === 'base')

  useEffect(() => {
    let active = true
    getHealthStatus()
      .then((res) => {
        if (active && typeof res?.cuda_available === 'boolean') {
          setCudaAvailable(res.cuda_available)
        }
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  function handleLanguageChange(nextLang) {
    setLanguage(nextLang)
    if (isNonEnglishLanguage(nextLang) && summarizationMethod === 'bart') {
      setSummarizationMethod('llm')
      setMethodSwitchNotice(
        `BART is English-only. LLM (Groq) will be used for ${getLanguageName(nextLang)}.`
      )
    } else {
      setMethodSwitchNotice('')
    }
  }

  function handleMethodChange(nextMethod) {
    setSummarizationMethod(nextMethod)
    setMethodSwitchNotice('')
  }

  const methodOptions = useMemo(
    () =>
      SUMMARIZATION_METHODS.map((m) => {
        const disabledForLang = isNonEnglish && m.value === 'bart'
        return {
          value: m.value,
          label: m.title,
          description: disabledForLang
            ? 'English only — use LLM (Groq), Extractive, or mT5 for non-English transcripts'
            : m.description,
          badge: disabledForLang ? 'English only' : m.badgeText,
          badgeVariant: disabledForLang ? 'slate' : m.badgeVariant,
          icon: METHOD_ICONS[m.value] || Sparkles,
          disabled: disabledForLang,
        }
      }),
    [isNonEnglish]
  )

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [])

  const isJobRunning = Boolean(
    submitting &&
      job?.job_id &&
      !['done', 'failed', 'cancelled'].includes(job?.status)
  )
  const isCancelling = Boolean(
    isJobRunning && (cancellingRequested || job?.status === 'cancelling')
  )

  useEffect(() => {
    if (!isCancelling) {
      cancelStartRef.current = null
      setSlowCancelling(false)
      return undefined
    }
    if (!cancelStartRef.current) {
      cancelStartRef.current = Date.now()
    }
    const timer = setInterval(() => {
      if (cancelStartRef.current && Date.now() - cancelStartRef.current >= 10000) {
        setSlowCancelling(true)
      }
    }, 500)
    return () => clearInterval(timer)
  }, [isCancelling])

  async function handleConfirmStop() {
    if (!job?.job_id) return
    setStopDialogOpen(false)
    setCancellingRequested(true)
    setSlowCancelling(false)
    cancelStartRef.current = Date.now()
    setJob((prev) =>
      prev
        ? {
            ...prev,
            status: 'cancelling',
            stage_label: 'Stopping processing...',
            stage_detail: 'Waiting for the current step to finish safely...',
            eta_seconds: null,
          }
        : prev
    )
    try {
      const res = await cancelJob(job.job_id)
      if (res?.status && ['done', 'failed', 'cancelled'].includes(res.status)) {
        if (res.status === 'cancelled') {
          if (pollRef.current) {
            clearInterval(pollRef.current)
            pollRef.current = null
          }
          setCancellingRequested(false)
          setSlowCancelling(false)
          setSubmitting(false)
          setJob(null)
          toast.info('Processing stopped')
        }
      }
    } catch (err) {
      setCancellingRequested(false)
      toast.error(err?.response?.data?.detail || 'Failed to request cancellation.')
    }
  }

  function handleFileSelect(selected) {
    if (!selected) return
    const ext = selected.name.split('.').pop()?.toLowerCase()
    const allowed = ['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'mp4', 'mkv']
    if (!allowed.includes(ext)) {
      toast.error('Unsupported audio format. Please upload MP3, WAV, or M4A.')
      return
    }
    setFile(selected)
    setErrorMsg('')
  }

  function handleDrop(e) {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0])
    }
  }

  async function startPolling(jobId) {
    if (pollRef.current) clearInterval(pollRef.current)

    const pollOnce = async () => {
      try {
        const statusData = await getJobStatus(jobId)
        setJob(statusData)

        if (
          statusData.used_method &&
          statusData.requested_method &&
          statusData.used_method !== statusData.requested_method &&
          notifiedSwitchJobRef.current !== jobId
        ) {
          notifiedSwitchJobRef.current = jobId
          toast.warning(
            statusData.method_switch_reason ||
              `Requested ${getMethodMeta(statusData.requested_method).shortLabel}, used ${getMethodMeta(statusData.used_method).shortLabel} instead.`
          )
        }

        if (statusData.status === 'done') {
          clearInterval(pollRef.current)
          pollRef.current = null
          setSubmitting(false)
          setCancellingRequested(false)
          setSlowCancelling(false)
          toast.success('Meeting processed successfully!')
          navigate(`/meetings/${statusData.meeting_id}`)
        } else if (statusData.status === 'cancelled') {
          clearInterval(pollRef.current)
          pollRef.current = null
          setSubmitting(false)
          setCancellingRequested(false)
          setSlowCancelling(false)
          setStopDialogOpen(false)
          setJob(null)
          toast.info('Processing stopped')
        } else if (statusData.status === 'failed') {
          clearInterval(pollRef.current)
          pollRef.current = null
          setSubmitting(false)
          setCancellingRequested(false)
          setSlowCancelling(false)
          const msg = statusData.error || 'Processing failed. Please try again.'
          setErrorMsg(msg)
          toast.error(msg)
        }
      } catch (err) {
        clearInterval(pollRef.current)
        pollRef.current = null
        setSubmitting(false)
        const msg =
          err?.response?.data?.detail ||
          err?.message ||
          'Lost connection while checking job status.'
        setErrorMsg(msg)
        toast.error(msg)
      }
    }

    await pollOnce()
    pollRef.current = setInterval(pollOnce, 2000)
  }

  async function handleSubmit(e) {
    e.preventDefault()
    if (!file) {
      toast.error('Please select or drop an audio file first.')
      return
    }

    setErrorMsg('')
    setSubmitting(true)

    const formData = new FormData()
    formData.append('file', file)
    formData.append('whisper_model', whisperModel)
    formData.append('num_speakers', numSpeakers)
    formData.append('language', language)
    formData.append('output_language', outputLanguage)
    formData.append('summarization_method', summarizationMethod)
    formData.append('compare_all', compareAll ? 'true' : 'false')
    if (title.trim()) {
      formData.append('title', title.trim())
    }

    try {
      const res = await uploadMeetingAudio(formData)
      setJob({
        job_id: res.job_id,
        status: res.status || 'transcribing',
        progress: res.progress || 5,
        summarization_method: res.summarization_method || summarizationMethod,
        compare_all: Boolean(res.compare_all ?? compareAll),
        stage_label: 'Uploading complete. Starting faster-whisper transcription...',
      })
      toast.info('Audio uploaded. Processing started...')
      await startPolling(res.job_id)
    } catch (err) {
      setSubmitting(false)
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Failed to upload audio file.'
      setErrorMsg(msg)
      toast.error(msg)
    }
  }

  const activeIndex = job ? STEP_ORDER[job.status] ?? 0 : -1
  const activeMethodMeta = getMethodMeta(
    job?.summarization_method || summarizationMethod
  )
  const isCompareMode = job?.compare_all ?? compareAll

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-navy dark:text-white sm:text-3xl">
            Upload Meeting Audio
          </h1>
          <p className="mt-0.5 text-sm text-slate-600 dark:text-slate-300">
            Transcribe spoken dialogue, identify speakers, and generate structured Minutes of Meeting.
          </p>
        </div>
        <Badge variant="default" className="self-start px-3 py-1">
          MP3 • WAV • M4A supported
        </Badge>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2 hover:shadow-soft">
          <CardHeader className="pb-2">
            <CardTitle>Audio &amp; Pipeline Settings</CardTitle>
            <CardDescription>
              Drop a recording below and choose Whisper model, speakers, language, and summarization method.
            </CardDescription>
          </CardHeader>
          <CardContent className="pb-0">
            <form onSubmit={handleSubmit} className="space-y-4">
              {/* Drag and Drop Area */}
              <div
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragActive(true)
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => !submitting && fileInputRef.current?.click()}
                className={cn(
                  'group relative flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition-colors duration-200',
                  dragActive
                    ? 'border-teal bg-mint-soft dark:bg-teal/15'
                    : file
                    ? 'border-teal/60 bg-mint-soft/50 dark:bg-teal/10'
                    : 'border-slate-300 bg-slate-50/70 hover:border-teal hover:bg-mint-soft/40 dark:border-slate-700 dark:bg-slate-800/50 dark:hover:bg-teal/10',
                  submitting && 'pointer-events-none opacity-60'
                )}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".mp3,.wav,.m4a,.ogg,.flac,.aac,.mp4,.mkv"
                  className="hidden"
                  onChange={(e) => handleFileSelect(e.target.files?.[0])}
                />

                {!file ? (
                  <>
                    <div className="mb-2 flex h-11 w-11 items-center justify-center rounded-2xl bg-mint text-navy transition-transform group-hover:scale-105 dark:bg-teal/20 dark:text-teal-light">
                      <UploadCloud className="h-5 w-5 text-teal-dark dark:text-teal-light" />
                    </div>
                    <p className="text-sm font-semibold text-navy dark:text-slate-100">
                      Drag &amp; drop your meeting audio here
                    </p>
                    <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-300">
                      or click to browse (.mp3, .wav, .m4a)
                    </p>
                  </>
                ) : (
                  <div className="flex w-full max-w-md items-center justify-between gap-3 rounded-xl border border-teal/30 bg-white p-3 shadow-sm dark:bg-slate-900">
                    <div className="flex min-w-0 items-center gap-3 text-left">
                      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
                        <FileAudio className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-navy dark:text-slate-100">
                          {file.name}
                        </p>
                        <p className="text-xs text-slate-500 dark:text-slate-300">
                          {formatBytes(file.size)}
                        </p>
                      </div>
                    </div>
                    {!submitting && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation()
                          setFile(null)
                        }}
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"
                        aria-label="Remove file"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    )}
                  </div>
                )}
              </div>

              {/* Optional Title */}
              <div>
                <label
                  htmlFor="meeting-title-input"
                  className="mb-1 block text-sm font-medium text-navy dark:text-slate-100"
                >
                  Meeting Title{' '}
                  <span className="text-xs font-normal text-slate-500 dark:text-slate-300">
                    (optional)
                  </span>
                </label>
                <Input
                  id="meeting-title-input"
                  placeholder="e.g., Q4 Architecture Sync"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  disabled={submitting}
                />
              </div>

              {/* Settings 2x2 Responsive Grid */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="whisper-model-trigger"
                    className="mb-1.5 block text-sm font-medium text-navy dark:text-slate-100"
                  >
                    Whisper Model Size
                  </label>
                  <FancySelect
                    triggerId="whisper-model-trigger"
                    ariaLabel="Whisper Model Size"
                    value={whisperModel}
                    onValueChange={setWhisperModel}
                    options={WHISPER_OPTIONS}
                    disabled={submitting}
                  />
                  {isLowModelForNonEnglish ? (
                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/80 px-2.5 py-1.5 text-xs text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200">
                      <span>For non-English audio, use Small or Medium for best accuracy.</span>
                      <button
                        type="button"
                        onClick={() => setWhisperModel('small')}
                        className="font-semibold text-teal-dark underline hover:text-teal dark:text-teal-light"
                      >
                        Use Small
                      </button>
                    </div>
                  ) : (
                    language === 'auto' &&
                    (whisperModel === 'tiny' || whisperModel === 'base') && (
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-300">
                        For non-English audio, use Small or Medium.
                      </p>
                    )
                  )}
                </div>

                <div>
                  <span className="mb-1.5 block text-sm font-medium text-navy dark:text-slate-100">
                    Number of Speakers
                  </span>
                  <div
                    role="group"
                    aria-label="Number of Speakers"
                    className="grid h-10 grid-cols-6 gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1 dark:border-slate-700 dark:bg-slate-950"
                  >
                    {SPEAKER_SEGMENTS.map((seg) => {
                      const active = numSpeakers === seg.value
                      return (
                        <button
                          key={seg.value}
                          type="button"
                          disabled={submitting}
                          aria-pressed={active}
                          onClick={() => setNumSpeakers(seg.value)}
                          className={cn(
                            'rounded-lg text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal',
                            active
                              ? 'bg-navy text-white shadow-sm dark:bg-teal dark:text-white'
                              : 'text-slate-600 hover:bg-white/80 hover:text-navy dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white'
                          )}
                        >
                          {seg.label}
                        </button>
                      )
                    })}
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="language-trigger"
                    className="mb-1.5 block text-sm font-medium text-navy dark:text-slate-100"
                  >
                    Language
                  </label>
                  <FancySelect
                    triggerId="language-trigger"
                    ariaLabel="Language"
                    value={language}
                    onValueChange={handleLanguageChange}
                    groups={LANGUAGE_GROUPS}
                    searchable
                    searchPlaceholder="Search language..."
                    disabled={submitting}
                  />
                </div>

                <div>
                  <label
                    htmlFor="summarization-method-trigger"
                    className="mb-1.5 block text-sm font-medium text-navy dark:text-slate-100"
                  >
                    Summarization Method
                  </label>
                  <FancySelect
                    triggerId="summarization-method-trigger"
                    ariaLabel="Summarization Method"
                    value={summarizationMethod}
                    onValueChange={handleMethodChange}
                    options={methodOptions}
                    disabled={submitting || compareAll}
                    title={
                      compareAll
                        ? isNonEnglish
                          ? 'LLM, mT5, and Extractive will run (BART skipped)'
                          : 'All four methods will run'
                        : isNonEnglish
                        ? 'BART is English only; LLM, Extractive, and mT5 are available'
                        : undefined
                    }
                  />
                  {compareAll ? (
                    <p className="mt-1 text-xs font-medium text-teal-dark dark:text-teal-light">
                      {isNonEnglish
                        ? 'LLM, mT5 Multilingual, and Extractive will run (BART skipped — English only).'
                        : 'All four methods will run'}
                    </p>
                  ) : methodSwitchNotice ? (
                    <div className="mt-1.5 flex items-start gap-1.5 rounded-lg border border-amber-300 bg-amber-50/90 px-2.5 py-1.5 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                      <span>{methodSwitchNotice}</span>
                    </div>
                  ) : isNonEnglish ? (
                    <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                      BART is disabled (English only). LLM (default), Extractive, and mT5 work for {getLanguageName(language)}.
                    </p>
                  ) : null}
                  {cudaAvailable === false && (compareAll || summarizationMethod === 'mt5') && (
                    <div className="mt-1.5 flex items-start gap-1.5 rounded-lg border border-amber-200 bg-amber-50/70 px-2.5 py-1.5 text-xs text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-200">
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                      <span>
                        Running mT5 Multilingual on CPU: typically takes ~30–90s (first run also downloads ~1.2 GB weights).
                      </span>
                    </div>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="output-language-trigger"
                    className="mb-1.5 flex items-center gap-1.5 text-sm font-medium text-navy dark:text-slate-100"
                  >
                    <Languages className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                    Output Language
                  </label>
                  <FancySelect
                    triggerId="output-language-trigger"
                    ariaLabel="Output Language"
                    value={outputLanguage}
                    onValueChange={setOutputLanguage}
                    options={OUTPUT_LANGUAGE_OPTIONS}
                    disabled={submitting}
                  />
                </div>
              </div>

              {/* Optional Compare All Methods Checkbox */}
              <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3 transition-colors hover:border-teal/50 hover:bg-mint-soft/40 dark:border-slate-700 dark:bg-slate-800/60 dark:hover:bg-teal/10">
                <input
                  type="checkbox"
                  checked={compareAll}
                  onChange={(e) => setCompareAll(e.target.checked)}
                  disabled={submitting}
                  className="mt-0.5 h-4 w-4 rounded border-slate-300 text-teal focus:ring-teal"
                />
                <div className="text-sm">
                  <span className="flex items-center gap-1.5 font-semibold text-navy dark:text-slate-100">
                    <Layers className="h-4 w-4 text-teal-dark dark:text-teal-light" />
                    Compare all methods
                  </span>
                  <span className="mt-0.5 block text-xs text-slate-600 dark:text-slate-300">
                    {isNonEnglish
                      ? 'Run LLM, mT5 Multilingual, and Extractive (TextRank) — BART is skipped for non-English.'
                      : 'Run LLM, BART, mT5 Multilingual, and Extractive (TextRank) on the same transcript and compare metrics in tabs.'}
                  </span>
                </div>
              </label>

              {errorMsg && (
                <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-3.5 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200">
                  <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600 dark:text-red-400" />
                  <div>
                    <p className="font-semibold">Processing Error</p>
                    <p className="mt-0.5 text-red-700 dark:text-red-300">{errorMsg}</p>
                  </div>
                </div>
              )}

              {/* Sticky Action Bar */}
              <div className="sticky bottom-0 z-10 -mx-6 flex flex-col items-end gap-1 rounded-b-2xl border-t border-slate-200/80 bg-white/95 px-6 py-3 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95">
                <Button
                  type="submit"
                  size="lg"
                  disabled={!file || submitting}
                  className="w-full sm:w-auto"
                >
                  {submitting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Processing Audio...
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-4 w-4" />
                      Generate Summary
                    </>
                  )}
                </Button>
                {!file && !submitting && (
                  <p className="text-xs text-slate-500 dark:text-slate-300">
                    Upload an audio file to continue
                  </p>
                )}
              </div>
            </form>
          </CardContent>
        </Card>

        {/* Live Stepper & Progress Panel */}
        <Card className="bg-white hover:shadow-soft dark:bg-slate-900">
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Pipeline Status</CardTitle>
              <div className="flex items-center gap-2">
                <Badge variant={isCompareMode ? 'default' : activeMethodMeta.badgeVariant}>
                  {isCompareMode ? 'All 3 Methods' : activeMethodMeta.shortLabel}
                </Badge>
                {isJobRunning && (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={isCancelling}
                    onClick={() => setStopDialogOpen(true)}
                    className="border-red-300 text-red-600 hover:bg-red-50 hover:text-red-700 dark:border-red-800 dark:text-red-400 dark:hover:bg-red-950/60"
                  >
                    {isCancelling ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        {slowCancelling ? 'Finishing the current step...' : 'Stopping...'}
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
            <CardDescription>
              Polls backend progress every 2 seconds during processing.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {job ? (
              <>
                <div className="rounded-xl border border-teal/20 bg-mint-soft p-4 dark:bg-teal/15">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-navy dark:text-slate-100">
                    <span>
                      {isCancelling && slowCancelling
                        ? 'Finishing the current step...'
                        : job.stage_label || 'Running pipeline...'}
                    </span>
                    <span className="shrink-0 tabular-nums">{job.progress || 0}%</span>
                  </div>
                  <Progress value={job.progress || 0} className="mt-2.5" />
                  {(job.stage_detail || (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status !== 'done' && job.status !== 'failed')) && (
                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-300">
                      <span>{job.stage_detail || 'Processing segments...'}</span>
                      {job.eta_seconds !== null &&
                        job.eta_seconds !== undefined &&
                        job.status !== 'done' &&
                        job.status !== 'failed' && (
                          <span className="font-medium text-teal-dark dark:text-teal-light tabular-nums">
                            {formatEta(job.eta_seconds)}
                          </span>
                        )}
                    </div>
                  )}
                  {job.detected_language && (
                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-xs text-navy dark:text-mint">
                      <Globe className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                      <span>
                        Detected Language:{' '}
                        <strong>
                          {getLanguageName(job.detected_language)} (
                          {String(job.detected_language).toUpperCase()})
                        </strong>
                      </span>
                      {job.language_confidence !== null &&
                        job.language_confidence !== undefined && (
                          <Badge variant="default" className="px-1.5 py-0 text-[10px]">
                            {Math.round(Number(job.language_confidence) * 100)}% confidence
                          </Badge>
                        )}
                    </div>
                  )}
                  {job.used_method &&
                    job.requested_method &&
                    job.used_method !== job.requested_method && (
                      <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50/90 px-2.5 py-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                        <div>
                          <p className="font-semibold">
                            Requested: {getMethodMeta(job.requested_method).shortLabel}, used:{' '}
                            {getMethodMeta(job.used_method).shortLabel}
                          </p>
                          {job.method_switch_reason && (
                            <p className="mt-0.5 opacity-90">{job.method_switch_reason}</p>
                          )}
                        </div>
                      </div>
                    )}
                </div>

                <div className="space-y-3">
                  {STEPS.map((step, idx) => {
                    const isCompleted =
                      job.status === 'done' || activeIndex > idx
                    const isCurrent =
                      job.status !== 'done' &&
                      job.status !== 'failed' &&
                      activeIndex === idx

                    return (
                      <div
                        key={step.key}
                        className={cn(
                          'flex items-center gap-3 rounded-xl border p-3.5 transition-colors',
                          isCurrent
                            ? 'border-teal bg-mint-soft/70 shadow-sm dark:bg-teal/15'
                            : isCompleted
                            ? 'border-emerald-200 bg-emerald-50/60 dark:border-emerald-800 dark:bg-emerald-950/30'
                            : 'border-slate-200 bg-slate-50/50 opacity-75 dark:border-slate-800 dark:bg-slate-800/40'
                        )}
                      >
                        <div className="shrink-0">
                          {isCompleted ? (
                            <CheckCircle2 className="h-5 w-5 text-teal-dark dark:text-teal-light" />
                          ) : isCurrent ? (
                            <Loader2 className="h-5 w-5 animate-spin text-teal" />
                          ) : (
                            <span className="flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 text-xs font-semibold text-slate-500 dark:border-slate-600 dark:text-slate-300">
                              {idx + 1}
                            </span>
                          )}
                        </div>
                        <div>
                          <p className="text-sm font-semibold text-navy dark:text-slate-100">
                            {step.label}
                          </p>
                          <p className="text-xs text-slate-500 dark:text-slate-300">
                            {step.desc}
                          </p>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </>
            ) : (
              <div className="rounded-2xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center dark:border-slate-700 dark:bg-slate-800/40">
                <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
                  <Sparkles className="h-5 w-5" />
                </div>
                <p className="text-sm font-semibold text-navy dark:text-slate-100">
                  Ready to process
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  Upload an audio recording and click <strong>Generate Summary</strong> to start live pipeline tracking.
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      <Dialog open={stopDialogOpen} onOpenChange={setStopDialogOpen}>
        <DialogHeader>
          <DialogTitle>Stop processing? Progress will be lost.</DialogTitle>
          <DialogDescription>
            Any in-flight transcription, speaker identification, or summarization work for this audio file will be discarded cleanly.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            type="button"
            variant="outline"
            onClick={() => setStopDialogOpen(false)}
          >
            Keep Running
          </Button>
          <Button
            type="button"
            variant="destructive"
            onClick={handleConfirmStop}
          >
            Stop Processing
          </Button>
        </DialogFooter>
      </Dialog>
    </div>
  )
}
