import { useCallback, useEffect, useState } from 'react'
import { ApiError } from '../api/client'

export interface ApiResource<T> {
  data: T | null
  loading: boolean
  error: ApiError | null
  reload: () => Promise<void>
}

export function useApiResource<T>(
  loader: () => Promise<T>,
  dependencies: readonly unknown[] = [],
): ApiResource<T> {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<ApiError | null>(null)

  const reload = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      setData(await loader())
    } catch (cause) {
      setError(cause instanceof ApiError ? cause : new ApiError('Request failed.', 0))
    } finally {
      setLoading(false)
    }
  }, [loader])

  useEffect(() => {
    void reload()
  }, [reload, ...dependencies])

  return { data, loading, error, reload }
}
