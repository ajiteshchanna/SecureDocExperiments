import { motion } from 'framer-motion'
import { clsx } from 'clsx'

const EXP_LABELS: Record<string, string> = {
  E1: 'Baseline',
  E2: 'Hybrid',
  E3: 'Dual+Rerank',
  E4: 'Full EBCS',
  E5: 'BGE Reranker',
  E6: 'No Reranker',
  E7: 'Qdrant',
}

const EXP_COLORS: Record<string, string> = {
  E1: 'border-white/20 text-white/60 bg-white/5',
  E2: 'border-accent-sky/30 text-accent-sky bg-accent-sky/10',
  E3: 'border-accent-yellow/30 text-accent-yellow bg-accent-yellow/10',
  E4: 'border-accent-green/30 text-accent-green bg-accent-green/10',
  E5: 'border-purple-400/30 text-purple-400 bg-purple-400/10',
  E6: 'border-orange-400/30 text-orange-400 bg-orange-400/10',
  E7: 'border-pink-400/30 text-pink-400 bg-pink-400/10',
}

interface ExperimentBadgeProps {
  exp:     string
  active?: boolean
  size?:   'sm' | 'md' | 'lg'
}

export default function ExperimentBadge({ exp, active, size = 'md' }: ExperimentBadgeProps) {
  const sizeClass = {
    sm: 'text-[10px] px-1.5 py-0.5',
    md: 'text-xs px-2.5 py-1',
    lg: 'text-sm px-3 py-1.5',
  }[size]

  return (
    <motion.span
      initial={{ scale: 0.9, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full border font-semibold font-mono',
        sizeClass,
        EXP_COLORS[exp] || EXP_COLORS.E1,
        active && 'ring-2 ring-offset-1 ring-offset-bg-primary ring-current',
      )}
    >
      <span>{exp}</span>
      {size !== 'sm' && (
        <span className="opacity-60 font-sans font-normal text-[10px]">
          {EXP_LABELS[exp] || ''}
        </span>
      )}
    </motion.span>
  )
}
