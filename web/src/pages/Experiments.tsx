import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Loader2, Play, Zap } from 'lucide-react'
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
    { key: 'BM25', value: cfg.USE_BM25 },
    { key: 'Reranker', value: cfg.USE_RERANKER },
    { key: 'EBCS', value: cfg.USE_CONFIDENCE },
    { key: 'Mistral', value: cfg.USE_MISTRAL },
  ] : []

  return (
    <div className="p-6 md:p-8 min-h-screen">
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="mb-8">
        <p className="section-title">Research</p>
        <h2 className="text-2xl font-bold text-white">Experiments</h2>
      </motion.div>

      <div className="space-y-5">
        <div className="card p-5">
          <p className="section-title">Select Experiment</p>
          <div className="grid grid-cols-4 md:grid-cols-7 gap-2 mb-5">
            {EXP_IDS.map(experiment => (
              <motion.button
                key={experiment}
                whileTap={{ scale: 0.95 }}
                onClick={() => void switchExperiment(experiment)}
                className={`py-3 px-2 rounded-xl border text-center transition-all duration-200 ${
                  currentExp === experiment
                    ? 'border-accent-sky/40 bg-accent-sky/10 shadow-glow-sky'
                    : 'border-border-subtle bg-bg-elevated hover:border-accent-sky/20'
                }`}
              >
                <p className={`text-sm font-bold font-mono ${currentExp === experiment ? 'text-accent-sky' : 'text-white/50'}`}>
                  {experiment}
                </p>
              </motion.button>
            ))}
          </div>

          {cfg && (
            <div className="bg-bg-elevated rounded-xl p-4 border border-border-subtle">
              <p className="text-sm font-semibold text-white mb-1">{cfg.name}</p>
              <p className="text-xs text-white/40 mb-3">{cfg.description}</p>
              <div className="flex flex-wrap gap-2">
                {flags.map(({ key, value }) => (
                  <span key={key} className={`badge ${value ? 'badge-sky' : 'border border-border-subtle text-white/25'}`}>
                    {key}: {value ? 'ON' : 'OFF'}
                  </span>
                ))}
                {cfg.VECTOR_DB && <span className="badge badge-yellow">DB: {cfg.VECTOR_DB}</span>}
              </div>
            </div>
          )}
        </div>

        <div className="card p-5">
          <p className="section-title">Pipeline Preview</p>
          <PipelineViz experiment={currentExp} status={loading ? 'running' : 'idle'} />
        </div>

        <div className="card p-5">
          <p className="section-title">Query</p>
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
              className="btn-primary flex items-center gap-2 disabled:opacity-40"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Run {currentExp}
            </motion.button>
          </div>
        </div>

        <AnimatePresence>
          {result && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="card p-5 border-l-2 border-accent-sky"
            >
              <div className="flex flex-wrap items-center gap-2 mb-4">
                <ExperimentBadge exp={result.experiment} active />
                <span className="badge badge-sky"><Zap className="w-3 h-3" />{result.latency}s</span>
                {result.confidence_level && (
                  <span className="badge badge-yellow">
                    {result.confidence_level} · {result.confidence_percentage}%
                  </span>
                )}
              </div>
              <p className="text-sm text-white/80 leading-relaxed whitespace-pre-wrap">
                {answerText(result.answer)}
              </p>
              {result.sources.length > 0 && (
                <div className="mt-4 text-xs text-white/30">
                  {result.sources.length} source(s) · Model: {result.config?.ACTIVE_MODEL}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
