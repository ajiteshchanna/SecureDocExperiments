import type {
  ApiErrorPayload,
  DocumentsResponse,
  ExperimentResult,
  ExperimentsResponse,
  ProcessSingleDocumentResponse,
  ProcessResponse,
  QueryResponse,
  SystemStatus,
  UploadResponse,
} from './types'

const API_PREFIX = '/api'

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function parseResponse<T>(response: Response): Promise<T> {
  const contentType = response.headers.get('content-type') || ''
  const payload = contentType.includes('application/json')
    ? await response.json() as T | ApiErrorPayload
    : await response.text()

  if (!response.ok) {
    const errorPayload = payload as ApiErrorPayload
    const message = typeof payload === 'string'
      ? payload
      : errorPayload.detail || errorPayload.message || `Request failed (${response.status})`
    throw new ApiError(message, response.status)
  }

  return payload as T
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  try {
    const response = await fetch(`${API_PREFIX}${path}`, init)
    return await parseResponse<T>(response)
  } catch (error) {
    if (error instanceof ApiError) throw error
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('Unable to reach the SecureDocAI API. Is the server running?', 0)
  }
}

function jsonRequest(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }
}

export const api = {
  getStatus: () => request<SystemStatus>('/status'),
  getHealth: () => request<{ status: string; timestamp: string }>('/health'),
  getDocuments: async (): Promise<DocumentsResponse> => {
    const response = await request<{
      documents: Array<{
        id?: string
        filename?: string
        name?: string
        size_bytes?: number
        size?: number
        created_at?: string
        modified?: string
        status?: string
        page_count?: number
        pages?: number | null
      }>
      total: number
    }>('/documents')

    return {
      total: response.total,
      documents: response.documents.map(document => {
        const filename = document.filename || document.name || ''
        const status = document.status === 'indexed' ? 'indexed' : 'uploaded'
        return {
          id: document.id || filename,
          filename,
          size_bytes: document.size_bytes ?? document.size ?? 0,
          created_at: document.created_at || document.modified || new Date(0).toISOString(),
          status,
          ...(document.page_count !== undefined || document.pages !== null
            ? { page_count: document.page_count ?? document.pages ?? undefined }
            : {}),
        }
      }),
    }
  },
  uploadDocument: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<UploadResponse>('/upload', { method: 'POST', body })
  },
  processDocuments: () => request<ProcessResponse>('/process', { method: 'POST' }),
  processSingleDocument: (docId: string, filename: string) =>
    request<ProcessSingleDocumentResponse>(
      '/process',
      jsonRequest('POST', { document_id: docId, filename }),
    ),
  query: (question: string, signal?: AbortSignal) =>
    request<QueryResponse>('/query', { ...jsonRequest('POST', { question }), signal }),
  getExperiments: () => request<ExperimentsResponse>('/experiments'),
  setExperiment: (experiment: string) =>
    request<{ ok: boolean; experiment: string; name: string }>(
      `/set-experiment/${encodeURIComponent(experiment)}`,
      { method: 'POST' },
    ),
  runExperiment: (experiment: string, question: string) =>
    request<ExperimentResult>(
      `/run-experiment/${encodeURIComponent(experiment)}`,
      jsonRequest('POST', { question }),
    ),
}
