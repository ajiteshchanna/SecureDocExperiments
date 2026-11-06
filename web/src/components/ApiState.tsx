import { AlertCircle, Loader2, WifiOff } from 'lucide-react'
import type { ReactNode } from 'react'
import { ApiError } from '../api/client'

export function LoadingState({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-10 text-sm text-white/40" role="status">
      <Loader2 className="h-4 w-4 animate-spin" />
      {label}
    </div>
  )
}

export function ApiErrorState({
  error,
  onRetry,
}: {
  error: ApiError
  onRetry?: () => void
}) {
  const offline = error.status === 0
  return (
    <div className="flex flex-col items-center gap-3 py-10 text-center" role="alert">
      {offline
        ? <WifiOff className="h-8 w-8 text-accent-red" />
        : <AlertCircle className="h-8 w-8 text-accent-red" />}
      <p className="text-sm text-white/60">{error.message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-ghost px-4 py-2 text-sm">
          Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className="py-12 text-center text-sm text-white/30">{children}</div>
}
