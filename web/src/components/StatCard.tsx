import { motion, useMotionValue, useTransform, animate } from 'framer-motion'
import { useEffect, ReactNode } from 'react'
import { clsx } from 'clsx'

interface StatCardProps {
  title:     string
  value:     number | string
  icon:      ReactNode
  suffix?:   string
  accent?:   'sky' | 'yellow' | 'red' | 'green'
  animate?:  boolean
  delay?:    number
  sub?:      string
}

export default function StatCard({
  title, value, icon, suffix = '', accent = 'sky',
  animate: doAnim = true, delay = 0, sub,
}: StatCardProps) {
  const mv     = useMotionValue(0)
  const rounded = useTransform(mv, (v) => Math.round(v))

  const accentStyles = {
    sky:    'text-accent-sky border-accent-sky/20 bg-accent-sky/10',
    yellow: 'text-accent-yellow border-accent-yellow/20 bg-accent-yellow/10',
    red:    'text-accent-red border-accent-red/20 bg-accent-red/10',
    green:  'text-accent-green border-accent-green/20 bg-accent-green/10',
  }

  const accentText = {
    sky:    'text-accent-sky',
    yellow: 'text-accent-yellow',
    red:    'text-accent-red',
    green:  'text-accent-green',
  }

  useEffect(() => {
    if (!doAnim || typeof value !== 'number') return
    const controls = animate(mv, value, {
      duration: 1.5,
      delay,
      ease: [0.16, 1, 0.3, 1],
    })
    return controls.stop
  }, [value, doAnim, delay, mv])

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay }}
      whileHover={{ y: -2, transition: { duration: 0.2 } }}
      className="card card-hover p-5 group cursor-default"
    >
      <div className="flex items-start justify-between mb-4">
        <p className="text-xs font-medium text-white/40 uppercase tracking-widest">{title}</p>
        <div className={clsx(
          'w-8 h-8 rounded-lg border flex items-center justify-center flex-shrink-0',
          accentStyles[accent]
        )}>
          {icon}
        </div>
      </div>

      <div className="flex items-end gap-1.5">
        {doAnim && typeof value === 'number' ? (
          <motion.span className={clsx('text-3xl font-bold leading-none', accentText[accent])}>
            {rounded}
          </motion.span>
        ) : (
          <span className={clsx('text-2xl font-bold leading-none', accentText[accent])}>
            {value}
          </span>
        )}
        {suffix && <span className="text-sm text-white/30 mb-0.5">{suffix}</span>}
      </div>

      {sub && (
        <p className="mt-2 text-xs text-white/30 truncate">{sub}</p>
      )}

      {/* Bottom glow line */}
      <div className={clsx(
        'mt-4 h-px w-0 group-hover:w-full transition-all duration-500 rounded-full opacity-30',
        accent === 'sky'    && 'bg-accent-sky',
        accent === 'yellow' && 'bg-accent-yellow',
        accent === 'red'    && 'bg-accent-red',
        accent === 'green'  && 'bg-accent-green',
      )} />
    </motion.div>
  )
}
