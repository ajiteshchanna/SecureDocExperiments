import { useEffect, useRef, useState } from 'react'
import { Loader2, Send, Square, Wifi } from 'lucide-react'
import toast from 'react-hot-toast'
import { api } from '../api/client'
import type { QueryResponse, SystemStatus } from '../api/types'
import { useApiResource } from '../hooks/useApiResource'

function answerText(answer: QueryResponse['answer']): string {
  return typeof answer === 'string'
    ? answer
    : Object.entries(answer).map(([model, text]) => `${model}: ${text}`).join('\n\n')
}

export default function Chat() {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [requestError, setRequestError] = useState<string | null>(null)
  const [controller, setController] = useState<AbortController | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const { data: status, loading: statusLoading } = useApiResource<SystemStatus>(api.getStatus)

  useEffect(() => {
    textareaRef.current?.focus()
  }, [])

  const handleQuery = async () => {
    if (!question.trim() || loading) return
    if (status && !status.index_ready) {
      setRequestError('No active index. Upload and process documents before starting a chat.')
      return
    }

    const nextController = new AbortController()
    setLoading(true)
    setResult(null)
    setRequestError(null)
    setController(nextController)
    try {
      const response = await api.query(question.trim(), nextController.signal)
      setResult(response)
      setQuestion('')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      const message = error instanceof Error ? error.message : 'Query failed.'
      setRequestError(message)
      toast.error(message)
    } finally {
      setLoading(false)
      setController(null)
    }
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void handleQuery()
    }
  }

  return (
    <section className="flex min-h-[calc(100vh-7rem)] flex-col gap-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="border-l-4 border-[#D99F24] py-1 pl-4 font-wakanda text-2xl uppercase tracking-widest text-white">
          Document Intelligence Chat
        </h1>
        <div className="flex items-center gap-2 font-mono text-xs text-[#D99F24]/80">
          <span className="h-2 w-2 rounded-full bg-emerald-400" />
          Active Index: {statusLoading ? 'Loading…' : `${status?.documents_indexed ?? 0} Docs`}
        </div>
      </header>

      <div className="mx-auto flex min-h-[600px] w-full max-w-4xl flex-1 flex-col justify-between rounded-2xl border border-[#D99F24]/20 bg-[#0D0D10]/60 p-6 shadow-2xl">
        <div className="flex flex-1 flex-col justify-end gap-5 overflow-y-auto pb-6">
          {!result && !loading && (
            <div className="flex flex-1 items-center justify-center text-center">
              <p className="max-w-md font-sans text-sm leading-7 text-slate-500">
                Ask anything about your processed documents. SecureDoc AI will search the active index and cite the relevant source material.
              </p>
            </div>
          )}

          {result && (
            <>
              <div className="ml-auto max-w-2xl rounded-xl border border-[#D99F24]/20 bg-[#17171B] p-4 font-sans text-slate-100">
                {result.question}
              </div>
              <div className="mr-auto max-w-3xl rounded-xl border border-[#D99F24]/40 bg-[#08080A]/80 p-5 font-sans text-slate-200 shadow-[0_0_15px_rgba(217,159,36,0.1)]">
                <p className="whitespace-pre-wrap leading-7">{answerText(result.answer)}</p>
                {result.sources.length > 0 && (
                  <div className="mt-5 flex flex-wrap gap-2">
                    {result.sources.map((source, index) => (
                      <button
                        key={`${source.source}-${source.page}-${index}`}
                        type="button"
                        className="cursor-pointer rounded-md border border-[#D99F24]/40 bg-[#D99F24]/10 px-2.5 py-1 font-mono text-xs text-[#D99F24] transition-all hover:bg-[#D99F24]/20"
                        title={`Similarity score ${source.score.toFixed(3)}`}
                      >
                        {source.source} · Page {source.page}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}

          {loading && (
            <div className="mr-auto flex items-center gap-3 rounded-xl border border-[#D99F24]/30 bg-[#08080A]/80 p-5 text-sm text-[#D99F24]">
              <Loader2 className="h-4 w-4 animate-spin" />
              Searching the active index and preparing a response…
            </div>
          )}
          {requestError && !loading && (
            <p className="rounded-lg border border-red-500/30 bg-red-500/5 p-3 text-sm text-red-300" role="alert">
              {requestError}
            </p>
          )}
        </div>

        <div className="flex items-center gap-3 rounded-xl border border-[#D99F24]/30 bg-[#08080A] p-2 transition-all focus-within:border-[#D99F24]">
          <textarea
            ref={textareaRef}
            value={question}
            onChange={event => setQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            rows={2}
            disabled={loading}
            placeholder="Ask anything about your processed documents…"
            className="min-h-12 flex-1 resize-none bg-transparent px-2 py-2 font-sans text-sm leading-6 text-slate-100 outline-none placeholder:text-slate-600"
          />
          {loading ? (
            <button type="button" onClick={() => controller?.abort()} className="rounded-lg border border-[#D99F24]/40 p-3 text-[#D99F24] transition-all hover:bg-[#D99F24]/10" aria-label="Cancel query">
              <Square className="h-4 w-4 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void handleQuery()}
              disabled={!question.trim() || statusLoading || Boolean(status && !status.index_ready)}
              className="flex items-center gap-2 rounded-lg bg-[#D99F24] px-6 py-2.5 font-wakanda font-extrabold uppercase tracking-wider text-black shadow-gold-glow transition-all hover:bg-[#E9B13A] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Send <Send className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      <div className="flex items-center justify-center gap-2 font-mono text-[10px] uppercase tracking-widest text-slate-600">
        <Wifi className="h-3 w-3 text-emerald-400" /> Local, private, indexed retrieval
      </div>
    </section>
  )
}
