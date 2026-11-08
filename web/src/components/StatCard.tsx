import { motion, useMotionValue, useTransform, animate } from 'framer-motion'
import { useEffect, ReactNode } from 'react'
import { clsx } from 'clsx'

interface StatCardProps {
  title:     string
  value:     number | string
  icon:      ReactNode
  suffix?:   string
  accent?:   'sky' | 'yellow' | 'red' | 'green' | 'blue' | 'indigo'
  animate?:  boolean
  delay?:    number
  sub?:      string
}

export default function StatCard({
  title, value, icon, suffix = '', accent = 'blue',
  animate: doAnim = true, delay = 0, sub,
}: StatCardProps) {
  const mv      = useMotionValue(0)
  const rounded = useTransform(mv, v => Math.round(v))

  const iconStyles: Record<string, string> = {
    sky:    'text-[#D99F24]  bg-[#D99F24]/10  border-[#D99F24]/20',
    yellow: 'text-amber-400  bg-amber-500/10  border-amber-500/20',
    red:    'text-red-400    bg-red-500/10    border-red-500/20',
    green:  'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    blue:   'text-blue-400   bg-blue-500/10   border-blue-500/20',
    indigo: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20',
  }
  const textStyles: Record<string, string> = {
    sky:    'text-[#D99F24]',
    yellow: 'text-amber-400',
    red:    'text-red-400',
    green:  'text-emerald-400',
    blue:   'text-blue-400',
    indigo: 'text-indigo-400',
  }

  useEffect(() => {
    if (!doAnim || typeof value !== 'number') return
    const controls = animate(mv, value, { duration: 1.5, delay, ease: [0.16, 1, 0.3, 1] })
    return controls.stop
  }, [value, doAnim, delay, mv])

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay }}
      whileHover={{ y: -2, transition: { duration: 0.2 } }}
      className="card p-5 group cursor-default"
    >
      <div className="flex items-start justify-between mb-4">
        <p className="text-xs font-medium text-white/40 uppercase tracking-widest">{title}</p>
        <div className={clsx('w-9 h-9 rounded-xl border flex items-center justify-center flex-shrink-0', iconStyles[accent])}>
          {icon}
        </div>
      </div>

      <div className="flex items-end gap-1.5">
        {doAnim && typeof value === 'number' ? (
          <motion.span className={clsx('text-3xl font-bold leading-none', textStyles[accent])}>{rounded}</motion.span>
        ) : (
          <span className={clsx('text-2xl font-bold leading-none', textStyles[accent])}>{value}</span>
        )}
        {suffix && <span className="text-sm text-white/30 mb-0.5">{suffix}</span>}
      </div>

      {sub && <p className="mt-2 text-xs text-white/30 truncate">{sub}</p>}

      <div className={clsx(
        'mt-4 h-px w-0 group-hover:w-full transition-all duration-500 rounded-full opacity-0 group-hover:opacity-100',
        accent === 'blue'   && 'bg-blue-500',
        accent === 'indigo' && 'bg-indigo-500',
        accent === 'sky'    && 'bg-[#D99F24]',
        accent === 'yellow' && 'bg-amber-400',
        accent === 'red'    && 'bg-red-400',
        accent === 'green'  && 'bg-emerald-400',
      )} />
    </motion.div>
  )
}

