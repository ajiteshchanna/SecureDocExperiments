import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { FlaskConical, Play, ChevronDown, ChevronUp, Download,
         CheckCircle2, Loader2, Clock, AlertCircle, Zap, BarChart2 } from 'lucide-react'
import toast from 'react-hot-toast'
import ExperimentBadge from '../components/ExperimentBadge'
import PipelineViz from '../components/PipelineViz'

interface ExpConfig {
  name:           string
  description:    string
  USE_BM25:       boolean
  USE_RERANKER:   boolean
  USE_CONFIDENCE: boolean
  USE_MISTRAL:    boolean
  ACTIVE_MODEL:   string
  RERANKER_TYPE?: string
  VECTOR_DB?:     string
}

interface ExpResult {
  experiment:          string
  experiment_name:     string
  answer:              string
  sources:             any[]
  latency:             number
  confidence?:         number
  confidence_percentage?: number
  confidence_level?:   string
  config:              any
  error?:              string
}

const EXP_IDS = ['E1','E2','E3','E4','E5','E6','E7']

type RunStatus = 'idle' | 'running' | 'done' | 'error'

interface ExpRunState {
  status:  RunStatus
  result?: ExpResult
}

export default function Experiments() {
  const [experiments, setExperiments]     = useState<Record<string, ExpConfig>>({})
  const [currentExp, setCurrentExp]       = useState('E1')
  const [question, setQuestion]           = useState('')
  const [singleResult, setSingleResult]   = useState<ExpResult | null>(null)
  const [singleLoading, setSingleLoading] = useState(false)
  const [allMode, setAllMode]             = useState(false)
  const [allQuestion, setAllQuestion]     = useState('')
  const [runStates, setRunStates]         = useState<Record<string, ExpRunState>>({})
  const [allDone, setAllDone]             = useState(false)
  const [allResults, setAllResults]       = useState<ExpResult[]>([])
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({})
  const [activeRunExp, setActiveRunExp]   = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/experiments')
      .then(r => r.json())
      .then(d => {
        setExperiments(d.experiments || {})
        setCurrentExp(d.current || 'E1')
      })
      .catch(() => {})
  }, [])

  const switchExperiment = async (exp: string) => {
    setCurrentExp(exp)
    try {
      await fetch(`/api/set-experiment/${exp}`, { method: 'POST' })
    } catch { /* offline */ }
  }

  const runSingle = async () => {
    if (!question.trim()) return
    setSingleLoading(true)
    setSingleResult(null)
    try {
      const res = await fetch(`/api/run-experiment/${currentExp}`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ question }),
      })
      const data = await res.json()
      if (!res.ok) toast.error(data.detail || 'Run failed')
      else setSingleResult(data)
    } catch {
      toast.error('Cannot reach API server')
    }
    setSingleLoading(false)
  }

  const runAll = async () => {
    if (!allQuestion.trim()) return
    setAllDone(false)
    setAllResults([])
    setActiveRunExp(null)
    const init: Record<string, ExpRunState> = {}
    EXP_IDS.forEach(e => { init[e] = { status: 'idle' } })
    setRunStates(init)

    try {
      const res = await fetch('/api/run-all-experiments', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ question: allQuestion }),
      })
      if (!res.body) return

      const reader  = res.body.getReader()
      const decoder = new TextDecoder()
      let   buf     = ''

      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })

        const lines = buf.split('\n\n')
        buf = lines.pop() || ''

        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('data: ')) continue
          try {
            const msg = JSON.parse(trimmed.slice(6))

            if (msg.type === 'running') {
              setActiveRunExp(msg.experiment)
              setRunStates(prev => ({
                ...prev,
                [msg.experiment]: { status: 'running' }
              }))
            } else if (msg.type === 'result') {
              setRunStates(prev => ({
                ...prev,
                [msg.experiment]: { status: 'done', result: msg.result }
              }))
            } else if (msg.type === 'error') {
              setRunStates(prev => ({
                ...prev,
                [msg.experiment]: { status: 'error' }
              }))
            } else if (msg.type === 'complete') {
              setAllResults(msg.results || [])
              setAllDone(true)
              setActiveRunExp(null)
            }
          } catch { /* parse error */ }
        }
      }
    } catch {
      toast.error('Streaming failed — is the API server running?')
    }
  }

  const toggleCard = (exp: string) =>
    setExpandedCards(prev => ({ ...prev, [exp]: !prev[exp] }))

  const exportResults = (fmt: string) => {
    const runId = Object.values(runStates).find(s => s.result)?.result?.experiment
    if (!runId) return
    // Use most recent benchmark from history
    window.open(`/api/export/latest?format=${fmt}`, '_blank')
  }

  const isRunning = Object.values(runStates).some(s => s.status === 'running')

  const cfg = experiments[currentExp]
  const flags = cfg ? [
    { k: 'BM25',       v: cfg.USE_BM25       },
    { k: 'Reranker',   v: cfg.USE_RERANKER   },
    { k: 'EBCS',       v: cfg.USE_CONFIDENCE },
    { k: 'Mistral',    v: cfg.USE_MISTRAL    },
  ] : []

  return (
    <div className="p-6 md:p-8 min-h-screen">
      {/* Header */}
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="mb-8">
        <p className="section-title">Research</p>
        <h2 className="text-2xl font-bold text-white">Experiments</h2>
      </motion.div>

      {/* Mode Toggle */}
      <div className="flex gap-2 mb-6">
        {(['single','all'] as const).map(mode => (
          <button
            key={mode}
            onClick={() => setAllMode(mode === 'all')}
            className={`px-5 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 ${
              (mode === 'all') === allMode
                ? 'bg-accent-sky/15 border border-accent-sky/30 text-accent-sky'
                : 'border border-border-subtle text-white/40 hover:text-white hover:bg-bg-elevated'
            }`}
          >
            {mode === 'single' ? 'Single Experiment' : 'ALL Mode (E1–E7)'}
          </button>
        ))}
      </div>

      {/* ── SINGLE MODE ── */}
      <AnimatePresence mode="wait">
        {!allMode && (
          <motion.div
            key="single"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="space-y-5"
          >
            {/* Experiment Selector */}
            <div className="card p-5">
              <p className="section-title">Select Experiment</p>
              <div className="grid grid-cols-4 md:grid-cols-7 gap-2 mb-5">
                {EXP_IDS.map(exp => (
                  <motion.button
                    key={exp}
                    whileTap={{ scale: 0.95 }}
                    onClick={() => switchExperiment(exp)}
                    className={`py-3 px-2 rounded-xl border text-center transition-all duration-200 ${
                      currentExp === exp
                        ? 'border-accent-sky/40 bg-accent-sky/10 shadow-glow-sky'
                        : 'border-border-subtle bg-bg-elevated hover:border-accent-sky/20'
                    }`}
                  >
                    <p className={`text-sm font-bold font-mono ${currentExp === exp ? 'text-accent-sky' : 'text-white/50'}`}>
                      {exp}
                    </p>
                  </motion.button>
                ))}
              </div>

              {/* Config display */}
              {cfg && (
                <div className="bg-bg-elevated rounded-xl p-4 border border-border-subtle">
                  <p className="text-sm font-semibold text-white mb-1">{cfg.name}</p>
                  <p className="text-xs text-white/40 mb-3">{cfg.description}</p>
                  <div className="flex flex-wrap gap-2">
                    {flags.map(({ k, v }) => (
                      <span key={k} className={`badge ${v ? 'badge-sky' : 'border border-border-subtle text-white/25'}`}>
                        {k}: {v ? 'ON' : 'OFF'}
                      </span>
                    ))}
                    {cfg.VECTOR_DB && (
                      <span className="badge badge-yellow">DB: {cfg.VECTOR_DB}</span>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Pipeline preview */}
            <div className="card p-5">
              <p className="section-title">Pipeline Preview</p>
              <PipelineViz experiment={currentExp} status={singleLoading ? 'running' : 'idle'} />
            </div>

            {/* Query */}
            <div className="card p-5">
              <p className="section-title">Query</p>
              <div className="flex gap-3">
                <input
                  id="single-exp-query"
                  type="text"
                  value={question}
                  onChange={e => setQuestion(e.target.value)}
                  onKeyDown={e => e.key === 'Enter' && runSingle()}
                  placeholder={`Run ${currentExp} pipeline…`}
                  className="input-dark flex-1"
                  disabled={singleLoading}
                />
                <motion.button
                  whileTap={{ scale: 0.97 }}
                  onClick={runSingle}
                  disabled={singleLoading || !question.trim()}
                  className="btn-primary flex items-center gap-2 disabled:opacity-40"
                >
                  {singleLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                  Run {currentExp}
                </motion.button>
              </div>
            </div>

            {/* Single Result */}
            <AnimatePresence>
              {singleResult && (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="card p-5 border-l-2 border-accent-sky"
                >
                  <div className="flex flex-wrap items-center gap-2 mb-4">
                    <ExperimentBadge exp={singleResult.experiment} active />
                    <span className="badge badge-sky"><Zap className="w-3 h-3" />{singleResult.latency}s</span>
                    {singleResult.confidence_level && (
                      <span className="badge badge-yellow">
                        {singleResult.confidence_level} · {singleResult.confidence_percentage}%
                      </span>
                    )}
                  </div>
                  <p className="text-sm text-white/80 leading-relaxed whitespace-pre-wrap">
                    {singleResult.answer}
                  </p>
                  {singleResult.sources.length > 0 && (
                    <div className="mt-4 text-xs text-white/30">
                      {singleResult.sources.length} source(s) · Model: {singleResult.config?.ACTIVE_MODEL}
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
        )}

        {/* ── ALL MODE ── */}
        {allMode && (
          <motion.div
            key="all"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="space-y-5"
          >
            {/* Query input */}
            <div className="card p-5">
              <p className="section-title">Benchmark Query</p>
              <div className="flex gap-3">
                <input
                  id="all-exp-query"
                  type="text"
                  value={allQuestion}
                  onChange={e => setAllQuestion(e.target.value)}
                  onKeyDown={e => e.key === 'Enter' && !isRunning && runAll()}
                  placeholder="Enter a question to benchmark across all experiments…"
                  className="input-dark flex-1"
                  disabled={isRunning}
                />
                <motion.button
                  whileTap={{ scale: 0.97 }}
                  onClick={runAll}
                  disabled={isRunning || !allQuestion.trim()}
                  className="btn-primary flex items-center gap-2 disabled:opacity-40"
                >
                  {isRunning
                    ? <><Loader2 className="w-4 h-4 animate-spin" /> Running…</>
                    : <><BarChart2 className="w-4 h-4" /> Run All</>
                  }
                </motion.button>
              </div>
            </div>

            {/* Experiment Progress Track */}
            <div className="card p-5">
              <p className="section-title">Progress</p>
              <div className="grid grid-cols-7 gap-2">
                {EXP_IDS.map(exp => {
                  const s = runStates[exp]
                  const st = s?.status || 'idle'
                  return (
                    <div key={exp} className="flex flex-col items-center gap-2">
                      <motion.div
                        animate={st === 'running'
                          ? { boxShadow: ['0 0 0 0 #38BDF840','0 0 0 8px #38BDF800'], scale: [1, 1.05, 1] }
                          : {}
                        }
                        transition={{ duration: 1, repeat: Infinity }}
                        className={`w-10 h-10 rounded-xl border flex items-center justify-center transition-all duration-300 ${
                          st === 'done'    ? 'border-accent-sky/40 bg-accent-sky/15'    :
                          st === 'running' ? 'border-accent-yellow/60 bg-accent-yellow/10' :
                          st === 'error'   ? 'border-accent-red/40 bg-accent-red/10'   :
                          'border-border-subtle bg-bg-elevated'
                        }`}
                      >
                        {st === 'done'    ? <CheckCircle2 className="w-4 h-4 text-accent-sky" />      :
                         st === 'running' ? <Loader2 className="w-4 h-4 text-accent-yellow animate-spin" /> :
                         st === 'error'   ? <AlertCircle className="w-4 h-4 text-accent-red" />        :
                         <Clock className="w-4 h-4 text-white/20" />
                        }
                      </motion.div>
                      <span className={`text-[11px] font-mono font-semibold ${
                        st === 'done' ? 'text-accent-sky' : st === 'running' ? 'text-accent-yellow' : 'text-white/25'
                      }`}>{exp}</span>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Results Cards */}
            {allDone && allResults.length > 0 && (
              <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                {/* Comparison Table */}
                <div className="card mb-5 overflow-hidden">
                  <div className="flex items-center justify-between px-5 py-4 border-b border-border-subtle">
                    <p className="text-sm font-semibold text-white">Benchmark Summary</p>
                    <div className="flex gap-2">
                      {(['json','csv','markdown'] as const).map(fmt => (
                        <a
                          key={fmt}
                          href={`/api/export/latest?format=${fmt}`}
                          target="_blank"
                          rel="noreferrer"
                          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border
                                     border-border-subtle text-xs text-white/50 hover:text-white
                                     hover:border-accent-sky/30 transition-all duration-200"
                        >
                          <Download className="w-3 h-3" />
                          {fmt.toUpperCase()}
                        </a>
                      ))}
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="border-b border-border-subtle">
                          {['Exp','Name','Latency','Confidence','Model','Reranker','Vector DB'].map(h => (
                            <th key={h} className="px-4 py-3 text-left text-white/30 font-medium">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {allResults.map((r, i) => (
                          <motion.tr
                            key={r.experiment}
                            initial={{ opacity: 0, x: -10 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: i * 0.06 }}
                            className="border-b border-border-subtle/50 hover:bg-bg-elevated transition-colors"
                          >
                            <td className="px-4 py-3">
                              <ExperimentBadge exp={r.experiment} size="sm" />
                            </td>
                            <td className="px-4 py-3 text-white/60 max-w-[140px] truncate">{r.experiment_name}</td>
                            <td className="px-4 py-3">
                              <span className="text-accent-sky font-mono">{r.latency}s</span>
                            </td>
                            <td className="px-4 py-3">
                              {r.confidence_percentage !== undefined
                                ? <span className="text-accent-yellow">{r.confidence_percentage}%</span>
                                : <span className="text-white/20">N/A</span>}
                            </td>
                            <td className="px-4 py-3 text-white/50 font-mono">{r.config?.ACTIVE_MODEL || '—'}</td>
                            <td className="px-4 py-3 text-white/50 font-mono">{r.config?.RERANKER_TYPE || '—'}</td>
                            <td className="px-4 py-3 text-white/50 font-mono">{r.config?.VECTOR_DB || '—'}</td>
                          </motion.tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Individual result cards */}
                <div className="space-y-3">
                  {allResults.map((r, i) => (
                    <motion.div
                      key={r.experiment}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: i * 0.05 }}
                      className="card overflow-hidden"
                    >
                      <button
                        onClick={() => toggleCard(r.experiment)}
                        className="w-full flex items-center justify-between px-5 py-4
                                   hover:bg-bg-elevated transition-colors"
                      >
                        <div className="flex items-center gap-3">
                          <ExperimentBadge exp={r.experiment} />
                          <span className="text-sm text-white/60">{r.experiment_name}</span>
                          <span className="badge badge-sky text-[10px]">{r.latency}s</span>
                          {r.confidence_percentage !== undefined && (
                            <span className="badge badge-yellow text-[10px]">{r.confidence_percentage}%</span>
                          )}
                        </div>
                        {expandedCards[r.experiment]
                          ? <ChevronUp className="w-4 h-4 text-white/30" />
                          : <ChevronDown className="w-4 h-4 text-white/30" />
                        }
                      </button>
                      <AnimatePresence>
                        {expandedCards[r.experiment] && (
                          <motion.div
                            initial={{ height: 0, opacity: 0 }}
                            animate={{ height: 'auto', opacity: 1 }}
                            exit={{ height: 0, opacity: 0 }}
                            className="overflow-hidden"
                          >
                            <div className="px-5 pb-5 border-t border-border-subtle">
                              <p className="text-sm text-white/75 leading-relaxed mt-4 whitespace-pre-wrap">
                                {r.error ? (
                                  <span className="text-accent-red">Error: {r.error}</span>
                                ) : r.answer}
                              </p>
                            </div>
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </motion.div>
                  ))}
                </div>
              </motion.div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
