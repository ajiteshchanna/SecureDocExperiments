import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import {
  ChevronDown, ExternalLink, FileText, Send, Sparkles, Square,
  Trash2, UserRound, Wifi,
} from 'lucide-react'
import toast from 'react-hot-toast'
import { api } from '../api/client'
import PipelineLoader from '../components/chat/PipelineLoader'
import type { QueryResponse, SystemStatus } from '../api/types'
import { useApiResource } from '../hooks/useApiResource'

const EXPERIMENT_OPTIONS = [
  ['E1', 'Baseline RAG (Standard)'],
  ['E2', 'Semantic Chunking & Overlap'],
  ['E3', 'Hybrid BM25 + Vector Search'],
  ['E4', 'Cross-Encoder Reranking'],
  ['E5', 'SLM Context Compression'],
  ['E6', 'FAISS In-Memory Vector Store'],
  ['E7', 'Qdrant Production Index'],
] as const

export interface ChatMessage {
  id: string
  sender: 'user' | 'assistant'
  text: string
  timestamp: string
  sources?: Array<{ title: string; page?: number; snippet?: string }>
}

const SESSION_STORAGE_KEY = 'securedoc_active_chat_messages'

function answerText(answer: QueryResponse['answer']): string {
  return typeof answer === 'string'
    ? answer
    : Object.entries(answer).map(([model, text]) => `${model}: ${text}`).join('\n\n')
}

export default function Chat() {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      const saved = sessionStorage.getItem(SESSION_STORAGE_KEY)
      return saved ? JSON.parse(saved) as ChatMessage[] : []
    } catch (error) {
      console.error('Failed to load chat history from storage:', error)
      return []
    }
  })
  const [loading, setLoading] = useState(false)
  const [requestError, setRequestError] = useState<string | null>(null)
  const [controller, setController] = useState<AbortController | null>(null)
  const [selectedConfig, setSelectedConfig] = useState<string>(() => {
    const stored = localStorage.getItem('active_experiment_config')
    return EXPERIMENT_OPTIONS.some(([id]) => id === stored) ? stored! : 'E1'
  })
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const messagesContainerRef = useRef<HTMLDivElement>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const isAtBottomRef = useRef(true)
  const shouldScrollToLatestRef = useRef(false)
  const [showNewMessages, setShowNewMessages] = useState(false)
  const { data: status, loading: statusLoading } = useApiResource<SystemStatus>(api.getStatus)

  useEffect(() => {
    textareaRef.current?.focus()
  }, [])

  useEffect(() => {
    try {
      sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(messages))
    } catch (error) {
      console.error('Failed to save chat history to storage:', error)
    }
  }, [messages])

  useEffect(() => {
    const container = messagesContainerRef.current
    if (!container) return

    if (!isAtBottomRef.current && !shouldScrollToLatestRef.current) {
      setShowNewMessages(true)
      return
    }

    shouldScrollToLatestRef.current = false
    container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' })
    setShowNewMessages(false)
  }, [messages, loading])

  useEffect(() => {
    const container = messagesContainerRef.current
    if (!container) return

    const handleScroll = () => {
      const distanceFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight
      const atBottom = distanceFromBottom <= 32
      isAtBottomRef.current = atBottom
      if (atBottom) setShowNewMessages(false)
    }

    container.addEventListener('scroll', handleScroll, { passive: true })
    handleScroll()
    return () => container.removeEventListener('scroll', handleScroll)
  }, [])

  useEffect(() => {
    void api.setExperiment(selectedConfig).catch(error => {
      const message = error instanceof Error ? error.message : 'Unable to activate pipeline configuration.'
      toast.error(message)
    })
  }, [selectedConfig])

  const handleConfigChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const configId = event.target.value
    setSelectedConfig(configId)
    localStorage.setItem('active_experiment_config', configId)
  }

  const handleQuery = async () => {
    if (!question.trim() || loading) return
    if (status && !status.index_ready) {
      setRequestError('No active index. Upload and process documents before starting a chat.')
      return
    }

    const submittedQuestion = question.trim()
    const nextController = new AbortController()
    shouldScrollToLatestRef.current = true
    isAtBottomRef.current = true
    setLoading(true)
    setRequestError(null)
    setController(nextController)
    setMessages(previous => [...previous, {
      id: `${Date.now()}-user`,
      sender: 'user',
      text: submittedQuestion,
      timestamp: new Date().toISOString(),
    }])
    try {
      const response = await api.query(submittedQuestion, nextController.signal)
      setMessages(previous => [...previous, {
        id: `${Date.now()}-assistant`,
        sender: 'assistant',
        text: answerText(response.answer),
        timestamp: new Date().toISOString(),
        sources: response.sources.map(source => ({
          title: source.source,
          page: typeof source.page === 'number' ? source.page : Number(source.page) || undefined,
          snippet: source.chunk_preview,
        })),
      }])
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

  const handleClearChat = () => {
    shouldScrollToLatestRef.current = true
    isAtBottomRef.current = true
    setMessages([])
    setShowNewMessages(false)
    sessionStorage.removeItem(SESSION_STORAGE_KEY)
  }

  const handleJumpToLatest = () => {
    const container = messagesContainerRef.current
    if (!container) return
    shouldScrollToLatestRef.current = true
    isAtBottomRef.current = true
    container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' })
    setShowNewMessages(false)
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void handleQuery()
    }
  }

  return (
    <section className="flex h-[calc(100vh-180px)] min-h-0 flex-col gap-6 overflow-x-hidden">
      <header className="flex flex-wrap items-center justify-between gap-4 px-1">
        <h1 className="flex items-center gap-3 border-l-4 border-[#D99F24] py-1 pl-4 font-wakanda text-xl uppercase tracking-[0.16em] text-white sm:text-2xl">
          <FileText className="h-6 w-6 flex-shrink-0 text-[#D99F24]" strokeWidth={1.6} />
          <span>Document Intelligence <span className="text-[#D99F24]">Chat</span></span>
        </h1>
        <div className="flex flex-wrap items-center gap-2">
          <div className="group relative">
            <select
              aria-label="Active pipeline configuration"
              value={selectedConfig}
              onChange={handleConfigChange}
              className="appearance-none cursor-pointer rounded-xl border border-[#D99F24]/60 bg-[#0D0D11] px-3 py-2 pr-9 font-mono text-xs font-bold tracking-wider text-[#D99F24] shadow-[0_0_15px_rgba(217,159,36,0.25)] outline-none transition-all duration-300 hover:border-[#D99F24] hover:shadow-[0_0_25px_rgba(217,159,36,0.4)] focus:border-[#D99F24]"
            >
              {EXPERIMENT_OPTIONS.map(([id, label]) => (
                <option key={id} value={id} className="bg-[#0D0D11] text-[#D99F24]">
                  {id} - {label}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute right-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#D99F24]" />
            <span className="pointer-events-none absolute inset-x-2 bottom-0 h-px origin-left scale-x-0 bg-gradient-to-r from-transparent via-white/60 to-transparent transition-transform duration-500 group-hover:scale-x-100" />
          </div>
          <div className="flex items-center gap-2 rounded-xl border border-[#D99F24]/20 bg-[#0D0D11] px-3 py-1.5 font-mono text-xs text-[#D99F24]">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Active Index: {statusLoading ? 'Loading…' : `${status?.documents_indexed ?? 0} Docs`}
          </div>
          <button
            type="button"
            onClick={handleClearChat}
            className="flex cursor-pointer items-center gap-1.5 rounded-xl border border-[#D99F24]/20 bg-[#0D0D11] px-3 py-1.5 font-mono text-xs uppercase text-slate-400 transition-all hover:border-red-500/40 hover:bg-red-950/20 hover:text-red-400"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Chat
          </button>
        </div>
      </header>

      <div className="chat-workspace mx-auto flex min-h-0 w-full max-w-5xl flex-1 flex-col overflow-hidden rounded-2xl p-5 sm:p-6">
        <div ref={messagesContainerRef} className="gold-scrollbar relative flex min-h-0 flex-1 flex-col gap-6 overflow-x-hidden overflow-y-auto scroll-smooth p-1 pr-3 sm:p-5 sm:pr-5">
          {messages.length === 0 && !loading && (
            <div className="flex flex-1 items-center justify-center text-center">
              <p className="max-w-md font-sans text-sm leading-7 text-slate-500">
                Ask anything about your processed documents. SecureDoc AI will search the active index and cite the relevant source material.
              </p>
            </div>
          )}

          {messages.map(message => (
            <div
              key={message.id}
              className={message.sender === 'user'
                ? 'chat-message-user ml-auto max-w-2xl rounded-xl p-4 font-sans text-slate-100'
                : 'chat-message-assistant mr-auto max-w-4xl rounded-xl p-5 font-sans text-slate-200'}
            >
              <div className="mb-3 flex items-center gap-2 text-xs font-mono uppercase tracking-wider">
                {message.sender === 'user' ? (
                  <>
                    <UserRound className="h-4 w-4 text-slate-400" />
                    <span className="text-slate-500">You</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4 text-[#D99F24]" />
                    <span className="text-[#D99F24]">SecureDoc AI</span>
                  </>
                )}
              </div>
              <p className="whitespace-pre-wrap leading-7">{message.text}</p>
              {message.sender === 'assistant' && message.sources && message.sources.length > 0 && (
                <div className="mt-5 flex flex-wrap gap-2.5 border-t border-[#D99F24]/15 pt-4">
                  {message.sources.map((source, index) => (
                      <button
                        key={`${source.title}-${source.page}-${index}`}
                        type="button"
                        className="group flex max-w-full items-center gap-2 rounded-xl border border-[#D99F24]/50 bg-[#D99F24]/[0.06] px-3 py-2 font-mono text-xs text-[#D99F24] transition-all hover:border-[#F5D76E] hover:bg-[#D99F24]/15"
                        title={source.snippet || source.title}
                      >
                        <FileText className="h-3.5 w-3.5 flex-shrink-0 text-red-400" />
                        <span className="truncate">{source.title}{source.page ? ` · Page ${source.page}` : ''}</span>
                        <ExternalLink className="h-3 w-3 flex-shrink-0 text-[#D99F24]/70 transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
                      </button>
                  ))}
                </div>
              )}
            </div>
          ))}

          {loading && <PipelineLoader />}
          {requestError && !loading && (
            <p className="rounded-lg border border-red-500/30 bg-red-500/5 p-3 text-sm text-red-300" role="alert">
              {requestError}
            </p>
          )}
          <div ref={messagesEndRef} />
        </div>

        {showNewMessages && (
          <button
            type="button"
            onClick={handleJumpToLatest}
            className="mx-auto my-2 flex-shrink-0 rounded-full border border-[#D99F24]/50 bg-[#0D0D11] px-3 py-1 font-mono text-[10px] uppercase tracking-wider text-[#F5D76E] shadow-[0_0_12px_rgba(212,175,55,0.12)] transition-colors hover:bg-[#D99F24]/10"
          >
            New messages
          </button>
        )}

        <div className="chat-composer mt-2 flex flex-shrink-0 items-center gap-3 rounded-xl p-2 transition-all focus-within:border-[#D99F24]">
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
