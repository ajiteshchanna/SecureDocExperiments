import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Loader2, Play, Zap, FlaskConical } from 'lucide-react'
import toast from 'react-hot-toast'
import ExperimentBadge from '../components/ExperimentBadge'
import PipelineViz from '../components/PipelineViz'
import { api } from '../api/client'
import type { ExperimentConfig, ExperimentResult } from '../api/types'

const EXP_IDS = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7']

function answerText(answer: ExperimentResult['answer']): string {
  return typeof answer === 'string'
    ? answer
    : Object.entries(answer).map(([model, text]) => `${model}: ${text}`).join('\n\n')
}

export default function Experiments() {
  const [experiments, setExperiments] = useState<Record<string, ExperimentConfig>>({})
  const [currentExp, setCurrentExp] = useState('E1')
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<ExperimentResult | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    void api.getExperiments().then(data => {
      setExperiments(data.experiments)
      setCurrentExp(data.current)
    }).catch(() => toast.error('Unable to load experiment configuration'))
  }, [])

  const switchExperiment = async (experiment: string) => {
    setCurrentExp(experiment)
    try {
      await api.setExperiment(experiment)
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'Unable to switch experiment')
    }
  }

  const runSingle = async () => {
    if (!question.trim()) return
    setLoading(true)
    setResult(null)
    try {
      setResult(await api.runExperiment(currentExp, question))
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'Experiment run failed.')
    } finally {
      setLoading(false)
    }
  }

  const cfg = experiments[currentExp]
  const flags = cfg ? [
    { key: 'BM25',     value: cfg.USE_BM25 },
    { key: 'Reranker', value: cfg.USE_RERANKER },
    { key: 'EBCS',     value: cfg.USE_CONFIDENCE },
    { key: 'Mistral',  value: cfg.USE_MISTRAL },
  ] : []

  return (
    <div className="w-full space-y-6">

      {/* ── Page Header ── */}
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="flex items-center gap-4">
        <div className="w-1 h-8 rounded-full bg-gradient-to-b from-red-500 to-red-700 shadow-red-glow flex-shrink-0" />
        <div>
          <p className="text-xs font-bold text-[#D99F24] uppercase tracking-widest font-mono">Research</p>
          <h2 className="text-2xl font-extrabold text-white tracking-tight">Experiments</h2>
          <div className="h-px w-28 bg-gradient-to-r from-[#D99F24]/50 to-transparent mt-1" />
        </div>
      </motion.div>

      {/* ── Experiment Selector ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08 }}
        className="card p-6"
      >
        <p className="section-title">Select Experiment</p>
        <div className="grid grid-cols-4 md:grid-cols-7 gap-2 mb-5">
          {EXP_IDS.map(experiment => (
            <motion.button
              key={experiment}
              whileTap={{ scale: 0.95 }}
              onClick={() => void switchExperiment(experiment)}
              className={`py-3 px-2 rounded-xl border text-center transition-all duration-200 ${
                currentExp === experiment
                  ? 'border-red-400/60 bg-red-950/30 shadow-red-glow'
                  : 'border-red-600/15 bg-white/[0.02] hover:border-red-500/30 hover:bg-red-950/10'
              }`}
            >
              <div className="flex flex-col items-center gap-1.5">
                {currentExp === experiment && (
                  <div className="w-1.5 h-1.5 rounded-full bg-[#D99F24] shadow-gold-glow" />
                )}
                <p className={`text-sm font-bold font-mono ${
                  currentExp === experiment ? 'text-[#D99F24]' : 'text-white/40'
                }`}>
                  {experiment}
                </p>
              </div>
            </motion.button>
          ))}
        </div>

        {cfg && (
          <div className="bg-[#111318] rounded-xl p-4 border border-red-600/15">
            <div className="flex items-center gap-2 mb-2">
              <FlaskConical className="w-4 h-4 text-[#D99F24]" />
              <p className="text-sm font-semibold text-white">{cfg.name}</p>
            </div>
            <p className="text-xs text-white/40 mb-3">{cfg.description}</p>
            <div className="flex flex-wrap gap-2">
              {flags.map(({ key, value }) => (
                <span
                  key={key}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                    value
                      ? 'bg-[#D99F24]/10 text-[#D99F24] border-[#D99F24]/30'
                      : 'border-white/5 text-white/20'
                  }`}
                >
                  {key}: {value ? 'ON' : 'OFF'}
                </span>
              ))}
              {cfg.VECTOR_DB && (
                <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium border border-amber-500/20 bg-amber-500/10 text-amber-400">
                  DB: {cfg.VECTOR_DB}
                </span>
              )}
            </div>
          </div>
        )}
      </motion.div>

      {/* ── Pipeline Preview ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.15 }}
        className="card p-5"
      >
        <p className="section-title">Pipeline Preview</p>
        <PipelineViz experiment={currentExp} status={loading ? 'running' : 'idle'} />
      </motion.div>

      {/* ── Benchmark Query ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.22 }}
        className="card p-5"
      >
        <p className="section-title">Benchmark Query</p>
        <div className="flex gap-3">
          <input
            id="single-exp-query"
            type="text"
            value={question}
            onChange={event => setQuestion(event.target.value)}
            onKeyDown={event => { if (event.key === 'Enter') void runSingle() }}
            placeholder={`Run ${currentExp} pipeline…`}
            className="input-dark flex-1"
            disabled={loading}
          />
          <motion.button
            whileTap={{ scale: 0.97 }}
            onClick={() => void runSingle()}
            disabled={loading || !question.trim()}
            className="bg-gradient-to-r from-red-700 to-red-900 border border-red-400/60 text-white font-bold shadow-red-glow rounded-xl px-6 py-2.5 flex items-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed hover:shadow-red-glow-lg transition-all"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            Run {currentExp}
          </motion.button>
        </div>
      </motion.div>

      {/* ── Results ── */}
      <AnimatePresence>
        {result && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className="card p-5 border-l-2 border-red-500/60"
          >
            <div className="flex flex-wrap items-center gap-2 mb-5">
              <ExperimentBadge exp={result.experiment} active />
              <span className="badge badge-sky">
                <Zap className="w-3 h-3" />{result.latency}s
              </span>
              {result.confidence_level && (
                <span className="badge badge-sky">
                  {result.confidence_level} · {result.confidence_percentage}%
                </span>
              )}
            </div>

            {/* Metrics matrix */}
            {result.sources.length > 0 && (
              <div className="mb-4 overflow-hidden rounded-xl border border-red-600/20">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="bg-red-950/20 border-b border-red-600/20">
                      <th className="px-4 py-2.5 text-left text-[#D99F24] font-bold uppercase tracking-wider">Source</th>
                      <th className="px-4 py-2.5 text-right text-[#D99F24] font-bold uppercase tracking-wider border-l border-red-600/20">Page</th>
                      <th className="px-4 py-2.5 text-right text-[#D99F24] font-bold uppercase tracking-wider border-l border-red-600/20">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.sources.slice(0, 5).map((src, i) => (
                      <tr key={i} className="border-b border-red-600/10 hover:bg-red-950/10 transition-colors">
                        <td className="px-4 py-2.5 text-white/70 truncate max-w-[200px]">{src.source}</td>
                        <td className="px-4 py-2.5 text-right font-mono text-white/50 border-l border-red-600/10">{src.page}</td>
                        <td className="px-4 py-2.5 text-right font-mono text-[#D99F24] border-l border-red-600/10">{src.score.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <p className="text-sm text-white/80 leading-relaxed whitespace-pre-wrap">
              {answerText(result.answer)}
            </p>
            {result.sources.length > 0 && (
              <div className="mt-4 text-xs text-white/30 font-mono border-t border-red-600/10 pt-3">
                {result.sources.length} source(s) · Model: <span className="text-[#D99F24]">{result.config?.ACTIVE_MODEL}</span>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
