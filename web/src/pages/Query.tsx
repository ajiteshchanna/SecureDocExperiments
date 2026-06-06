import { useState, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Send, ChevronDown, ChevronUp, FileText, Cpu, ShieldCheck,
         AlertCircle, Loader2, Zap } from 'lucide-react'
import toast from 'react-hot-toast'
import PipelineViz from '../components/PipelineViz'
import ExperimentBadge from '../components/ExperimentBadge'

interface Source {
  source: string
  page:   string | number
  score:  number
  chunk:  number
}

interface QueryResult {
  question:             string
  answer:               string
  sources:              Source[]
  retrieved:            number
  final:                number
  latency:              number
  experiment:           string
  experiment_name:      string
  confidence?:          number
  confidence_percentage?: number
  confidence_level?:    string
}

const STAGES = ['embed', 'faiss', 'bm25', 'merge', 'rerank', 'generate', 'done']

const STAGE_LABELS: Record<string, string> = {
  embed:    'Embedding query…',
  faiss:    'Semantic search (FAISS)…',
  bm25:     'Keyword search (BM25)…',
  merge:    'Merging & deduplicating…',
  rerank:   'Re-ranking chunks…',
  generate: 'Generating answer…',
  done:     'Complete',
}

function ConfidenceBadge({ level, pct }: { level: string; pct: number }) {
  const color = level === 'HIGH' ? 'text-accent-green border-accent-green/30 bg-accent-green/10'
              : level === 'MEDIUM' ? 'text-accent-yellow border-accent-yellow/30 bg-accent-yellow/10'
              : 'text-accent-red border-accent-red/30 bg-accent-red/10'
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold ${color}`}>
      <ShieldCheck className="w-3 h-3" />
      {level} · {pct}%
    </span>
  )
}

function SourceCard({ source, idx }: { source: Source; idx: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: idx * 0.05 }}
      className="flex items-start gap-3 px-4 py-3 rounded-xl bg-bg-elevated
                 border border-border-subtle hover:border-accent-sky/20 transition-all"
    >
      <div className="w-6 h-6 rounded-full bg-accent-sky/10 border border-accent-sky/20
                      flex items-center justify-center flex-shrink-0 mt-0.5">
        <span className="text-[10px] font-bold text-accent-sky">{idx + 1}</span>
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-xs font-medium text-white/80 truncate">{source.source}</p>
        <p className="text-[11px] text-white/35 mt-0.5">
          Page {source.page} · Score {source.score.toFixed(3)}
        </p>
      </div>
    </motion.div>
  )
}

export default function Query() {
  const [question, setQuestion] = useState('')
  const [loading, setLoading]   = useState(false)
  const [result, setResult]     = useState<QueryResult | null>(null)
  const [activeStage, setActiveStage] = useState<string | undefined>()
  const [showSources, setShowSources] = useState(true)
  const [currentExp, setCurrentExp]   = useState('E1')
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Simulate pipeline stage progression during loading
  const animateStages = async () => {
    for (const stage of STAGES.slice(0, -1)) {
      setActiveStage(stage)
      await new Promise(r => setTimeout(r, 600))
    }
  }

  const handleQuery = async () => {
    if (!question.trim()) return
    setLoading(true)
    setResult(null)
    setActiveStage(undefined)

    try {
      // Start animation concurrently
      animateStages()
      const res = await fetch('/api/query', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ question }),
      })
      const data = await res.json()
      if (!res.ok) {
        toast.error(data.detail || 'Query failed')
      } else {
        setResult(data)
        setCurrentExp(data.experiment || 'E1')
        setActiveStage('done')
      }
    } catch {
      toast.error('Cannot reach API — is api_server.py running?')
    } finally {
      setLoading(false)
    }
  }

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleQuery()
    }
  }

  return (
    <div className="p-6 md:p-8 min-h-screen flex flex-col">
      {/* Header */}
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="mb-8">
        <p className="section-title">RAG Interface</p>
        <h2 className="text-2xl font-bold text-white">Query</h2>
      </motion.div>

      {/* Pipeline live view */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="card p-5 mb-6"
      >
        <div className="flex items-center justify-between mb-4">
          <p className="text-xs font-semibold text-white/40 uppercase tracking-widest">
            {loading && activeStage ? STAGE_LABELS[activeStage] : 'Pipeline'}
          </p>
          <ExperimentBadge exp={currentExp} />
        </div>
        <PipelineViz
          experiment={currentExp}
          activeStage={loading ? activeStage : undefined}
          status={loading ? 'running' : result ? 'done' : 'idle'}
        />
      </motion.div>

      {/* Query Input */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2 }}
        className="card p-4 mb-6"
      >
        <div className="flex gap-3 items-end">
          <textarea
            ref={textareaRef}
            id="query-input"
            value={question}
            onChange={e => setQuestion(e.target.value)}
            onKeyDown={handleKey}
            placeholder="Ask a question about your documents… (Enter to send)"
            rows={3}
            className="input-dark resize-none flex-1 font-sans text-sm leading-relaxed"
            disabled={loading}
          />
          <motion.button
            id="query-submit-btn"
            whileTap={{ scale: 0.95 }}
            onClick={handleQuery}
            disabled={loading || !question.trim()}
            className="btn-primary flex items-center gap-2 px-5 py-3 self-stretch
                       disabled:opacity-40 disabled:cursor-not-allowed flex-shrink-0"
          >
            {loading
              ? <Loader2 className="w-4 h-4 animate-spin" />
              : <Send className="w-4 h-4" />
            }
          </motion.button>
        </div>

        {loading && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="mt-3 flex items-center gap-2 text-xs text-accent-sky/70"
          >
            <Zap className="w-3 h-3 animate-pulse" />
            {activeStage ? STAGE_LABELS[activeStage] : 'Processing…'}
          </motion.div>
        )}
      </motion.div>

      {/* Results */}
      <AnimatePresence mode="wait">
        {result && (
          <motion.div
            key="results"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="space-y-4"
          >
            {/* Meta bar */}
            <div className="flex flex-wrap items-center gap-3 px-1">
              <ExperimentBadge exp={result.experiment} />
              <span className="badge badge-sky">
                <Zap className="w-3 h-3" />{result.latency}s
              </span>
              <span className="badge border border-border-subtle text-white/40">
                {result.retrieved} retrieved → {result.final} final
              </span>
              {result.confidence_level && result.confidence_percentage !== undefined && (
                <ConfidenceBadge level={result.confidence_level} pct={result.confidence_percentage} />
              )}
            </div>

            {/* Answer Card */}
            <div className="card p-6 border-l-2 border-accent-sky">
              <div className="flex items-center gap-2 mb-4">
                <Cpu className="w-4 h-4 text-accent-sky" />
                <span className="text-xs font-semibold text-accent-sky uppercase tracking-widest">Answer</span>
              </div>
              <p className="text-white/85 leading-relaxed text-sm whitespace-pre-wrap">
                {result.answer}
              </p>
            </div>

            {/* Sources */}
            <div className="card overflow-hidden">
              <button
                onClick={() => setShowSources(v => !v)}
                className="w-full flex items-center justify-between px-6 py-4
                           hover:bg-bg-elevated transition-colors duration-200"
              >
                <div className="flex items-center gap-2">
                  <FileText className="w-4 h-4 text-white/40" />
                  <span className="text-sm font-semibold text-white/70">
                    Sources ({result.sources.length})
                  </span>
                </div>
                {showSources
                  ? <ChevronUp className="w-4 h-4 text-white/30" />
                  : <ChevronDown className="w-4 h-4 text-white/30" />
                }
              </button>

              <AnimatePresence>
                {showSources && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.25 }}
                    className="overflow-hidden"
                  >
                    <div className="px-6 pb-5 grid gap-2">
                      {result.sources.length === 0 ? (
                        <p className="text-xs text-white/30 py-4 text-center">No sources available</p>
                      ) : result.sources.map((src, i) => (
                        <SourceCard key={i} source={src} idx={i} />
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Empty state */}
      {!result && !loading && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.4 }}
          className="flex-1 flex flex-col items-center justify-center gap-4 text-white/20 py-16"
        >
          <div className="w-16 h-16 rounded-full border border-border-subtle flex items-center justify-center">
            <Send className="w-6 h-6" />
          </div>
          <p className="text-sm">Ask a question to see results here</p>
        </motion.div>
      )}
    </div>
  )
}
