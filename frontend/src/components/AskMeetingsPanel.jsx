import React, { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  Bot,
  Clock,
  Database,
  FileText,
  FolderSearch,
  Loader2,
  RefreshCw,
  Send,
  Sparkles,
  Square,
  User,
} from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { askMeetings, getRagStatus, indexExistingMeetings } from '@/lib/api'
import { getTextDir } from '@/lib/languages'
import { cn } from '@/lib/utils'

const EXAMPLE_QUESTIONS = [
  'What action items were assigned?',
  'What key decisions were made?',
  'What deadlines or dates were mentioned?',
  'What risks or blockers were discussed?',
]

export function AskMeetingsPanel({
  defaultMeetingId = null,
  meetingTitle = '',
  compact = false,
}) {
  const navigate = useNavigate()
  const [scope, setScope] = useState(defaultMeetingId ? 'this' : 'all')
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState([])
  const [asking, setAsking] = useState(false)
  const [ragStatus, setRagStatus] = useState(null)
  const [loadingStatus, setLoadingStatus] = useState(true)
  const [indexing, setIndexing] = useState(false)
  const abortControllerRef = useRef(null)

  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort()
      }
    }
  }, [])

  useEffect(() => {
    setScope(defaultMeetingId ? 'this' : 'all')
  }, [defaultMeetingId])

  async function refreshStatus() {
    setLoadingStatus(true)
    try {
      const stats = await getRagStatus()
      setRagStatus(stats)
    } catch {
      setRagStatus(null)
    } finally {
      setLoadingStatus(false)
    }
  }

  useEffect(() => {
    refreshStatus()
  }, [defaultMeetingId])

  async function handleIndexExisting() {
    setIndexing(true)
    try {
      const res = await indexExistingMeetings()
      toast.success(
        `Indexed ${res.indexed_meetings} meeting(s) (${res.total_chunks_added} chunks added).`
      )
      await refreshStatus()
    } catch (err) {
      toast.error(err?.response?.data?.detail || 'Failed to index meetings.')
    } finally {
      setIndexing(false)
    }
  }

  function handleStopAsking() {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setAsking(false)
    toast.info('Question cancelled')
  }

  async function submitQuestion(text) {
    const clean = (text || '').trim()
    if (!clean || asking) return

    const targetMeetingId =
      scope === 'this' && defaultMeetingId ? defaultMeetingId : null

    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    const controller = new AbortController()
    abortControllerRef.current = controller

    const userMsg = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: clean,
      scope: targetMeetingId ? 'This meeting' : 'All meetings',
    }
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setAsking(true)

    try {
      const res = await askMeetings(clean, targetMeetingId, controller.signal)
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: res.answer,
          sources: res.sources || [],
        },
      ])
    } catch (err) {
      if (
        err?.name === 'CanceledError' ||
        err?.name === 'AbortError' ||
        err?.code === 'ERR_CANCELED'
      ) {
        return
      }
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Failed to retrieve answer from meetings.'
      toast.error(msg)
      setMessages((prev) => [
        ...prev,
        {
          id: `e_${Date.now()}`,
          role: 'assistant',
          text: msg,
          sources: [],
          isError: true,
        },
      ])
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null
      }
      setAsking(false)
    }
  }

  function handleSourceClick(src) {
    const params = new URLSearchParams()
    params.set('tab', 'transcript')
    if (src.start_time) params.set('start', src.start_time)
    if (src.start_sec !== undefined && src.start_sec !== null) {
      params.set('sec', String(src.start_sec))
    }
    navigate(`/meetings/${src.meeting_id}?${params.toString()}`)
  }

  const indexedCount = ragStatus?.indexed_meetings_count ?? 0
  const unindexedCount = ragStatus?.unindexed_count ?? 0
  const totalChunks = ragStatus?.total_chunks ?? 0
  const reindexNeeded = Boolean(ragStatus?.reindex_needed)
  const embeddingModel = ragStatus?.embedding_model || 'paraphrase-multilingual-MiniLM-L12-v2'
  const currentScopeHasIndex =
    scope === 'this' && defaultMeetingId
      ? (ragStatus?.indexed_meeting_ids || []).includes(defaultMeetingId)
      : indexedCount > 0

  return (
    <Card className="hover:shadow-soft">
      <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-teal-dark dark:text-teal-light" />
            <CardTitle>
              {defaultMeetingId ? 'Ask about this meeting' : 'Ask Your Meetings'}
            </CardTitle>
          </div>
          <CardDescription className="mt-1">
            {defaultMeetingId && scope === 'this'
              ? `Searching excerpts from "${meetingTitle || 'this meeting'}".`
              : 'Semantic + keyword search grounded strictly in your indexed meeting transcripts.'}
          </CardDescription>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {defaultMeetingId && (
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1 dark:border-slate-700 dark:bg-slate-800">
              <button
                type="button"
                onClick={() => setScope('this')}
                className={cn(
                  'rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors',
                  scope === 'this'
                    ? 'bg-navy text-white shadow-sm dark:bg-teal'
                    : 'text-slate-600 hover:text-navy dark:text-slate-300 dark:hover:text-white'
                )}
              >
                This meeting
              </button>
              <button
                type="button"
                onClick={() => setScope('all')}
                className={cn(
                  'rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors',
                  scope === 'all'
                    ? 'bg-navy text-white shadow-sm dark:bg-teal'
                    : 'text-slate-600 hover:text-navy dark:text-slate-300 dark:hover:text-white'
                )}
              >
                All meetings
              </button>
            </div>
          )}

          {(unindexedCount > 0 || reindexNeeded) && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={indexing}
              onClick={handleIndexExisting}
            >
              <RefreshCw className={cn('h-3.5 w-3.5', indexing && 'animate-spin')} />
              {indexing
                ? 'Indexing...'
                : reindexNeeded
                ? 'Re-index for Multilingual Search'
                : `Index ${unindexedCount} meeting${unindexedCount > 1 ? 's' : ''}`}
            </Button>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {loadingStatus ? (
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-teal" />
            Checking vector index status...
          </div>
        ) : indexedCount === 0 || !currentScopeHasIndex ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50/70 p-8 text-center dark:border-slate-700 dark:bg-slate-800/40">
            <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-mint text-teal-dark dark:bg-teal/20 dark:text-teal-light">
              <Database className="h-6 w-6" />
            </div>
            <h3 className="text-base font-semibold text-navy dark:text-slate-100">
              {indexedCount === 0
                ? 'No meetings indexed yet'
                : 'This meeting is not indexed yet'}
            </h3>
            <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              {unindexedCount > 0
                ? `You have ${unindexedCount} saved meeting(s) in history ready to embed into ChromaDB.`
                : 'Upload an audio recording first to automatically index transcript chunks for Q&A.'}
            </p>
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {unindexedCount > 0 ? (
                <Button onClick={handleIndexExisting} disabled={indexing}>
                  <RefreshCw className={cn('h-4 w-4', indexing && 'animate-spin')} />
                  {indexing ? 'Indexing Meetings...' : 'Index Existing Meetings'}
                </Button>
              ) : (
                <Link to="/">
                  <Button>Upload Audio</Button>
                </Link>
              )}
            </div>
          </div>
        ) : (
          <>
            {/* Status strip + Multilingual embedder note + Example chips */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <FolderSearch className="h-3.5 w-3.5 text-teal-dark dark:text-teal-light" />
                {indexedCount} meeting{indexedCount !== 1 ? 's' : ''} indexed ({totalChunks} chunks)
              </span>
              <Badge variant="outline" className="text-[10px] dark:border-slate-700 dark:text-slate-300">
                {embeddingModel}
              </Badge>
            </div>

            {reindexNeeded && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200">
                <span>
                  Multilingual search ({embeddingModel}) is enabled. Re-index existing meetings so Hindi, Urdu &amp; English queries work seamlessly.
                </span>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={indexing}
                  onClick={handleIndexExisting}
                >
                  {indexing ? 'Re-indexing...' : 'Re-index now'}
                </Button>
              </div>
            )}

            <div className="flex flex-wrap gap-2">
              {EXAMPLE_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={asking}
                  onClick={() => submitQuestion(q)}
                  className="rounded-full border border-teal/30 bg-mint-soft px-3 py-1 text-xs font-medium text-navy transition-colors hover:border-teal hover:bg-mint disabled:opacity-50 dark:border-teal/40 dark:bg-teal/15 dark:text-mint dark:hover:bg-teal/25"
                >
                  {q}
                </button>
              ))}
            </div>

            {/* Chat message list */}
            <div
              className={cn(
                'space-y-4 overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/60',
                compact ? 'max-h-[380px] min-h-[180px]' : 'max-h-[480px] min-h-[260px]'
              )}
            >
              {messages.length === 0 ? (
                <div className="flex h-full min-h-[140px] flex-col items-center justify-center text-center text-sm text-slate-500 dark:text-slate-400">
                  <Bot className="mb-2 h-6 w-6 text-teal-dark dark:text-teal-light" />
                  <p>Ask a question below or pick an example prompt above.</p>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={cn(
                      'flex flex-col gap-2',
                      msg.role === 'user' ? 'items-end' : 'items-start'
                    )}
                  >
                    <div
                      className={cn(
                        'max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm',
                        msg.role === 'user'
                          ? 'bg-navy text-white dark:bg-teal dark:text-white'
                          : msg.isError
                          ? 'border border-red-200 bg-red-50 text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200'
                          : 'border border-slate-200 bg-white text-slate-800 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-100'
                      )}
                    >
                      <div className="mb-1 flex items-center gap-1.5 text-[11px] font-semibold opacity-75">
                        {msg.role === 'user' ? (
                          <>
                            <User className="h-3 w-3" />
                            <span>You ({msg.scope})</span>
                          </>
                        ) : (
                          <>
                            <Bot className="h-3 w-3 text-teal-dark dark:text-teal-light" />
                            <span>Brevora RAG</span>
                          </>
                        )}
                      </div>
                      <p dir={getTextDir(msg.text)} className="whitespace-pre-line">
                        {msg.text}
                      </p>
                    </div>

                    {/* Source Cards */}
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="grid w-full max-w-[92%] gap-2 sm:grid-cols-2">
                        {msg.sources.map((src, sIdx) => (
                          <button
                            key={`${msg.id}_src_${sIdx}`}
                            type="button"
                            onClick={() => handleSourceClick(src)}
                            className="group rounded-xl border border-slate-200 bg-white p-3 text-left transition-all hover:border-teal hover:bg-mint-soft/40 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-teal dark:hover:bg-teal/10"
                          >
                            <div className="mb-1 flex flex-wrap items-center justify-between gap-1.5">
                              <span className="inline-flex items-center gap-1 truncate text-xs font-semibold text-navy group-hover:text-teal-dark dark:text-slate-100 dark:group-hover:text-teal-light">
                                <FileText className="h-3 w-3 shrink-0" />
                                <span className="truncate">{src.title}</span>
                              </span>
                              <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                                <Clock className="h-3 w-3" />
                                {src.start_time}
                              </span>
                            </div>
                            <div className="mb-1.5">
                              <Badge variant="teal" className="text-[10px]">
                                {src.speaker}
                              </Badge>
                            </div>
                            <p
                              dir={getTextDir(src.text)}
                              className="line-clamp-2 text-xs text-slate-600 dark:text-slate-300"
                            >
                              {src.text}
                            </p>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))
              )}

              {asking && (
                <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
                  <Loader2 className="h-4 w-4 animate-spin text-teal" />
                  Searching transcripts &amp; synthesizing grounded answer...
                </div>
              )}
            </div>

            {/* Input Form */}
            <form
              onSubmit={(e) => {
                e.preventDefault()
                submitQuestion(input)
              }}
              className="flex gap-2"
            >
              <Input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                disabled={asking}
                placeholder={
                  scope === 'this' && defaultMeetingId
                    ? 'Ask a question about this meeting...'
                    : 'Ask across all your meetings...'
                }
              />
              {asking ? (
                <Button
                  type="button"
                  variant="outline"
                  onClick={handleStopAsking}
                  className="border-red-300 text-red-600 hover:bg-red-50 hover:text-red-700 dark:border-red-800 dark:text-red-400 dark:hover:bg-red-950/60"
                >
                  <Square className="h-4 w-4 fill-current" />
                  Stop
                </Button>
              ) : (
                <Button type="submit" disabled={!input.trim()}>
                  <Send className="h-4 w-4" />
                  Ask
                </Button>
              )}
            </form>
          </>
        )}
      </CardContent>
    </Card>
  )
}
