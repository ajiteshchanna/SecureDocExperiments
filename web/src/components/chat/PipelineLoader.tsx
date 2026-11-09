import { useEffect, useState } from 'react'

const PIPELINE_STAGES = [
  { id: 1, label: 'EMBEDDING', detail: 'Vectorizing user query string...' },
  { id: 2, label: 'RETRIEVAL', detail: 'Querying vector index & fetching context chunks...' },
  { id: 3, label: 'RERANKING', detail: 'Cross-encoder scoring & ranking top-k references...' },
  { id: 4, label: 'GENERATION', detail: 'Synthesizing grounded answer via local SLM...' },
]

export default function PipelineLoader() {
  const [currentStage, setCurrentStage] = useState(0)

  useEffect(() => {
    const interval = window.setInterval(() => {
      setCurrentStage(previous => Math.min(previous + 1, PIPELINE_STAGES.length - 1))
    }, 800)

    return () => window.clearInterval(interval)
  }, [])

  const progressPercentage = ((currentStage + 1) / PIPELINE_STAGES.length) * 100

  return (
    <div className="relative my-4 mr-auto max-w-2xl space-y-5 overflow-hidden rounded-2xl border border-[#D99F24]/30 bg-[#0B0C10] p-6 shadow-[0_0_25px_rgba(217,159,36,0.15)] animate-fade-in">
      <div className="pointer-events-none absolute left-0 top-0 h-px w-full bg-gradient-to-r from-[#D99F24]/50 via-[#D99F24]/10 to-transparent" />
      <div className="pointer-events-none absolute bottom-0 right-0 h-px w-1/2 bg-gradient-to-r from-transparent to-red-500/40" />

      <div className="flex items-center justify-between border-b border-white/10 pb-3">
        <div className="flex items-center gap-2.5">
          <span className="h-3 w-3 animate-pulse rounded-full bg-[#D99F24] shadow-[0_0_10px_rgba(217,159,36,0.8)]" />
          <h4 className="font-wakanda text-sm uppercase tracking-widest text-white">
            RAG PIPELINE <span className="text-[#D99F24]">PROGRESSION</span>
          </h4>
        </div>
        <div className="flex items-center gap-2 font-mono text-xs text-slate-400">
          <span>&lt;</span>
          <span>
            Stage <strong className="font-bold text-[#D99F24]">{currentStage + 1}</strong> of {PIPELINE_STAGES.length}
          </span>
          <span>&gt;</span>
        </div>
      </div>

      <div className="h-3 w-full overflow-hidden rounded-full border border-[#D99F24]/15 bg-[#08080A] p-0.5">
        <div
          className="h-full rounded-full bg-gradient-to-r from-amber-600 via-[#D99F24] to-[#F7CB1A] shadow-[0_0_12px_rgba(217,159,36,0.8)] transition-all duration-500 ease-out"
          style={{ width: `${progressPercentage}%` }}
        />
      </div>

      <div className="my-1 grid grid-cols-4 gap-2.5">
        {PIPELINE_STAGES.map((stage, index) => {
          const isDone = index < currentStage
          const isActive = index === currentStage

          return (
            <div
              key={stage.id}
              className={`flex items-center justify-center gap-1.5 rounded-full px-3 py-2 text-[11px] font-mono transition-all duration-300 ${
                isDone
                  ? 'border border-white/10 bg-white/5 text-slate-300'
                  : isActive
                    ? 'animate-pulse border border-[#D99F24] bg-[#D99F24]/10 font-bold text-[#F7CB1A] shadow-[0_0_15px_rgba(217,159,36,0.3)]'
                    : 'border border-transparent bg-white/5 text-slate-600 opacity-50'
              }`}
            >
              {isDone ? (
                <span className="font-bold text-emerald-400">✓</span>
              ) : isActive ? (
                <span className="h-2 w-2 animate-ping rounded-full bg-[#D99F24]" />
              ) : (
                <span className="text-slate-600">○</span>
              )}
              <span className="truncate uppercase tracking-wider">{stage.label}</span>
            </div>
          )
        })}
      </div>

      <div className="flex items-center justify-between rounded-xl border border-[#D99F24]/15 bg-black/60 px-4 py-3 font-mono text-xs shadow-inner shadow-[inset_0_-2px_10px_rgba(239,68,68,0.2)]">
        <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          <span className="text-[#D99F24]">▼</span>
          <span>Stage Reference</span>
          <span className="text-white/20">|</span>
        </div>
        <div className="max-w-md truncate text-[11px] italic text-slate-400">
          {PIPELINE_STAGES[currentStage].detail}
        </div>
      </div>
    </div>
  )
}
