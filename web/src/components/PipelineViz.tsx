import { motion } from 'framer-motion'

interface PipelineStage {
  id:    string
  label: string
  sub?:  string
}

interface PipelineVizProps {
  experiment?: string
  activeStage?: string
  status?: 'idle' | 'running' | 'done'
}

const PIPELINES: Record<string, PipelineStage[]> = {
  E1: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'embed',    label: 'Embed',    sub: 'MiniLM' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'context',  label: 'Context',  sub: 'Builder' },
    { id: 'phi3',     label: 'Phi3',     sub: 'Ollama' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E2: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'embed',    label: 'Embed',    sub: 'MiniLM' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'merge',    label: 'Merge',    sub: 'Dedup' },
    { id: 'phi3',     label: 'Phi3',     sub: 'Ollama' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E3: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'merge',    label: 'Merge',    sub: 'Dedup' },
    { id: 'rerank',   label: 'Rerank',   sub: 'CrossEncoder' },
    { id: 'phi3',     label: 'Phi3',     sub: 'Primary' },
    { id: 'mistral',  label: 'Mistral',  sub: 'Secondary' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E4: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'rerank',   label: 'Rerank',   sub: 'CrossEncoder' },
    { id: 'phi3',     label: 'Phi3+Mistral', sub: 'Dual' },
    { id: 'conf',     label: 'EBCS',     sub: 'Confidence' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E5: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'rerank',   label: 'BGE',      sub: 'Reranker' },
    { id: 'phi3',     label: 'Phi3+Mistral', sub: 'Dual' },
    { id: 'conf',     label: 'EBCS',     sub: 'Confidence' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E6: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'faiss',    label: 'FAISS',    sub: 'Semantic' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'phi3',     label: 'Phi3+Mistral', sub: 'Dual' },
    { id: 'conf',     label: 'EBCS',     sub: 'Confidence' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
  E7: [
    { id: 'query',    label: 'Query',    sub: 'User Input' },
    { id: 'qdrant',   label: 'Qdrant',   sub: 'Vector DB' },
    { id: 'bm25',     label: 'BM25',     sub: 'Keyword' },
    { id: 'rerank',   label: 'Rerank',   sub: 'CrossEncoder' },
    { id: 'phi3',     label: 'Phi3+Mistral', sub: 'Dual' },
    { id: 'conf',     label: 'EBCS',     sub: 'Confidence' },
    { id: 'output',   label: 'Output',   sub: 'JSON' },
  ],
}

export default function PipelineViz({ experiment = 'E1', activeStage, status = 'idle' }: PipelineVizProps) {
  const stages = PIPELINES[experiment] || PIPELINES.E1

  const getNodeColor = (stage: PipelineStage, idx: number) => {
    if (activeStage === stage.id) return { dot: 'bg-accent-yellow border-accent-yellow', label: 'text-accent-yellow' }
    if (!activeStage || status === 'idle') return { dot: 'bg-accent-sky/60 border-accent-sky', label: 'text-white/60' }
    const activeIdx = stages.findIndex(s => s.id === activeStage)
    if (idx < activeIdx) return { dot: 'bg-accent-sky border-accent-sky', label: 'text-accent-sky' }
    return { dot: 'bg-bg-elevated border-border-subtle', label: 'text-white/20' }
  }

  const getLineColor = (idx: number) => {
    if (!activeStage || status === 'idle') return 'bg-accent-sky/30'
    const activeIdx = stages.findIndex(s => s.id === activeStage)
    if (idx < activeIdx) return 'bg-accent-sky'
    if (idx === activeIdx) return 'bg-gradient-to-r from-accent-sky to-bg-elevated'
    return 'bg-border-subtle'
  }

  return (
    <div className="w-full overflow-x-auto pb-2">
      <div className="flex items-center min-w-max gap-0">
        {stages.map((stage, idx) => (
          <div key={stage.id} className="flex items-center">
            {/* Node */}
            <motion.div
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: idx * 0.06, duration: 0.3 }}
              className="pipeline-node px-2"
            >
              <div className="flex flex-col items-center gap-1.5">
                {/* Dot */}
                <div className="relative">
                  <div className={`w-3 h-3 rounded-full border-2 transition-all duration-500 ${getNodeColor(stage, idx).dot}`} />
                  {activeStage === stage.id && (
                    <motion.div
                      animate={{ scale: [1, 1.8, 1], opacity: [0.6, 0, 0.6] }}
                      transition={{ duration: 1.5, repeat: Infinity }}
                      className="absolute inset-0 rounded-full bg-accent-yellow"
                    />
                  )}
                </div>
                {/* Label */}
                <div className="text-center">
                  <p className={`text-[11px] font-semibold whitespace-nowrap transition-colors duration-300 ${getNodeColor(stage, idx).label}`}>
                    {stage.label}
                  </p>
                  {stage.sub && (
                    <p className="text-[9px] text-white/25 whitespace-nowrap">{stage.sub}</p>
                  )}
                </div>
              </div>
            </motion.div>

            {/* Connector line */}
            {idx < stages.length - 1 && (
              <div className="relative w-12 h-px mx-1 overflow-hidden">
                <div className={`absolute inset-0 h-px transition-all duration-700 ${getLineColor(idx)}`} />
                {status === 'running' && (
                  <motion.div
                    animate={{ x: ['-100%', '200%'] }}
                    transition={{ duration: 1.5, repeat: Infinity, ease: 'linear' }}
                    className="absolute top-0 w-4 h-px bg-white/60 rounded-full"
                  />
                )}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
