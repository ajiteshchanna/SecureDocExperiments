export interface ApiErrorPayload {
  detail?: string
  message?: string
}

export interface SystemStatus {
  documents_indexed: number
  chunks: number
  index_ready: boolean
  slm_ready: boolean
  ollama_online: boolean
  experiment_mode: string
  experiment_name: string
  active_model: string
  use_bm25: boolean
  use_reranker: boolean
  use_confidence: boolean
  use_mistral: boolean
  reranker_type: string
  vector_db: string
  version: string
}

export type DocumentProcessingStatus = 'uploaded' | 'processing' | 'indexed' | 'failed'

export interface DocumentItem {
  id: string
  filename: string
  size_bytes: number
  created_at: string
  status: DocumentProcessingStatus
  page_count?: number
  error_message?: string
}

export interface DocumentsResponse {
  documents: DocumentItem[]
  total: number
}

export interface UploadResponse {
  ok: boolean
  filename: string
  size: number
  path: string
  document_id?: string
}

export interface ProcessResponse {
  ok: boolean
  chunks: number
  message: string
}

export interface ProcessSingleDocumentResponse {
  status: string
  document_id: string
}

export interface Source {
  source: string
  page: string | number
  score: number
  chunk: number
  extraction?: string
  chunk_preview?: string
}

export interface QueryResponse {
  question: string
  answer: string | Record<string, string>
  sources: Source[]
  retrieved: number
  final: number
  latency: number
  experiment: string
  experiment_name: string
  confidence?: number
  confidence_percentage?: number
  confidence_level?: string
  [key: string]: unknown
}

export interface ExperimentConfig {
  name: string
  description: string
  USE_BM25: boolean
  USE_RERANKER: boolean
  USE_CONFIDENCE: boolean
  USE_MISTRAL: boolean
  ACTIVE_MODEL: string
  RERANKER_TYPE?: string
  VECTOR_DB?: string
}

export interface ExperimentsResponse {
  current: string
  experiments: Record<string, ExperimentConfig>
}

export interface ExperimentResult extends QueryResponse {
  config: Record<string, string | boolean | number>
  error?: string
}
