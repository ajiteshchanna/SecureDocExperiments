import { useState, useCallback, useEffect } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, FileText, File, CheckCircle2, Clock, AlertCircle,
         RefreshCw, Play, Loader2 } from 'lucide-react'
import toast from 'react-hot-toast'
import { api } from '../api/client'
import { ApiErrorState, EmptyState, LoadingState } from '../components/ApiState'
import { useApiResource } from '../hooks/useApiResource'
import type { DocumentItem } from '../api/types'

function fmtSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function Documents() {
  const [docs, setDocs] = useState<DocumentItem[]>([])
  const [uploading, setUploading]   = useState(false)
  const [processing, setProcessing] = useState(false)
  const { data, loading, error, reload: fetchDocs } = useApiResource(api.getDocuments)
  useEffect(() => {
    if (!data) return
    setDocs(previous => data.documents.map(document => {
      const localDocument = previous.find(item =>
        item.id === document.id || item.filename === document.filename
      )
      return localDocument && localDocument.status !== 'indexed'
        ? { ...document, ...localDocument }
        : document
    }))
  }, [data])

  const onDrop = useCallback(async (accepted: File[], rejected: { file: File }[]) => {
    if (rejected.length > 0) {
      toast.error(`${rejected.length} file${rejected.length === 1 ? '' : 's'} rejected. Use PDF, DOCX, TXT, JPG, or PNG.`)
    }
    if (accepted.length === 0) return

    setUploading(true)
    try {
      const results = await Promise.allSettled(accepted.map(file => api.uploadDocument(file)))
      const successfulDocuments = results.flatMap((result, index) => {
        if (result.status !== 'fulfilled') return []
        const uploaded = result.value
        return [{
          id: uploaded.document_id || uploaded.filename || accepted[index].name,
          filename: uploaded.filename || accepted[index].name,
          size_bytes: uploaded.size,
          created_at: new Date().toISOString(),
          status: 'uploaded' as const,
        }]
      })
      results.forEach((result, index) => {
        if (result.status === 'rejected') {
          const message = result.reason instanceof Error ? result.reason.message : 'Upload failed.'
          toast.error(`${accepted[index].name}: ${message}`)
        }
      })
      if (successfulDocuments.length > 0) {
        setDocs(previous => [...successfulDocuments, ...previous])
        toast.success(`Uploaded ${successfulDocuments.length} document${successfulDocuments.length === 1 ? '' : 's'}.`)
      }
    } finally {
      setUploading(false)
      await fetchDocs()
    }
  }, [fetchDocs])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'], 'text/plain': ['.txt'],
              'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
              'image/*': ['.jpg', '.jpeg', '.png'] },
    multiple: true,
  })

  const handleProcess = async () => {
    setProcessing(true)
    setDocs(previous => previous.map(doc => (
      doc.status === 'uploaded' ? { ...doc, status: 'processing', error_message: undefined } : doc
    )))
    try {
      const result = await api.processDocuments()
      toast.success(`Processed ${result.chunks} chunks!`)
      setDocs(previous => previous.map(doc => (
        doc.status === 'processing' ? { ...doc, status: 'indexed' } : doc
      )))
      await fetchDocs()
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Processing failed.'
      toast.error(message)
      setDocs(previous => previous.map(doc => (
        doc.status === 'processing' ? { ...doc, status: 'failed', error_message: message } : doc
      )))
    } finally {
      setProcessing(false)
    }
  }

  const handleProcessSingle = async (docId: string, filename: string) => {
    setDocs(previous => previous.map(doc => (
      doc.id === docId
        ? { ...doc, status: 'processing', error_message: undefined }
        : doc
    )))
    try {
      await api.processSingleDocument(docId, filename)
      setDocs(previous => previous.map(doc => (
        doc.id === docId ? { ...doc, status: 'indexed' } : doc
      )))
      toast.success(`${filename} indexed.`)
      await fetchDocs()
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Processing failed.'
      toast.error(`${filename}: ${message}`)
      setDocs(previous => previous.map(doc => (
        doc.id === docId ? { ...doc, status: 'failed', error_message: message } : doc
      )))
    }
  }

  const isPending = (status: DocumentItem['status']) => status === 'uploaded'

  return (
    <div className="p-6 md:p-8 min-h-screen">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex items-center justify-between mb-8"
      >
        <div>
          <p className="section-title">Corpus</p>
          <h2 className="text-2xl font-bold text-white">Documents</h2>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => void fetchDocs()}
            className="p-2 rounded-xl border border-border-subtle bg-bg-secondary
                       text-white/40 hover:text-white transition-all duration-200"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          <motion.button
            whileTap={{ scale: 0.97 }}
            onClick={handleProcess}
            disabled={processing || uploading || docs.length === 0}
            className="btn-primary flex items-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {processing
              ? <><RefreshCw className="w-4 h-4 animate-spin" /> Processing…</>
              : <><Play className="w-4 h-4" /> Process All</>
            }
          </motion.button>
        </div>
      </motion.div>

      {/* Drop Zone */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="mb-6"
      >
        <div
          {...getRootProps()}
          role="button"
          aria-label="Upload documents"
          className={`relative cursor-pointer rounded-xl2 border-2 border-dashed p-12
                      flex flex-col items-center justify-center gap-4 transition-all duration-300
                      ${isDragActive
                        ? 'border-accent-sky bg-accent-sky/5 shadow-glow-sky'
                        : 'border-border-subtle bg-bg-secondary hover:border-accent-sky/40 hover:bg-bg-elevated'
                      }`}
        >
          <input {...getInputProps()} aria-label="Choose documents to upload" />

          {/* Animated glow when dragging */}
          <AnimatePresence>
            {isDragActive && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="absolute inset-0 rounded-xl2 bg-accent-sky/5 border-2 border-accent-sky/30"
              />
            )}
          </AnimatePresence>

          <motion.div
            animate={uploading ? { rotate: 360 } : isDragActive ? { scale: 1.15 } : { scale: 1 }}
            transition={uploading ? { duration: 1, repeat: Infinity, ease: 'linear' } : { duration: 0.2 }}
            className={`w-14 h-14 rounded-xl flex items-center justify-center border
                        ${isDragActive ? 'border-accent-sky bg-accent-sky/15' : 'border-border-subtle bg-bg-elevated'}`}
          >
            <Upload className={`w-6 h-6 ${isDragActive ? 'text-accent-sky' : 'text-white/30'}`} />
          </motion.div>

          <div className="text-center">
            {uploading ? (
              <p className="text-accent-sky font-medium">Uploading…</p>
            ) : isDragActive ? (
              <p className="text-accent-sky font-medium">Drop files here</p>
            ) : (
              <>
                <p className="text-white/60 font-medium">
                  Drag &amp; drop files, or <span className="text-accent-sky">browse</span>
                </p>
                <p className="text-xs text-white/25 mt-1">PDF · DOCX · TXT · JPG · PNG</p>
              </>
            )}
          </div>
        </div>
      </motion.div>

      {/* Document List */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2 }}
        className="card overflow-hidden"
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-border-subtle">
          <p className="text-sm font-semibold text-white">
            {docs.length} document{docs.length !== 1 ? 's' : ''}
          </p>
          <p className="text-xs text-white/30 font-mono">
            {docs.reduce((s, d) => s + d.size_bytes, 0) > 0 ? fmtSize(docs.reduce((s, d) => s + d.size_bytes, 0)) : ''}
          </p>
        </div>

        {loading ? (
          <LoadingState label="Loading documents…" />
        ) : error ? (
          <ApiErrorState error={error} onRetry={() => void fetchDocs()} />
        ) : docs.length === 0 ? (
          <div className="flex flex-col items-center gap-3 py-16 text-white/20">
            <FileText className="w-10 h-10" />
            <EmptyState>No documents yet — upload files above</EmptyState>
          </div>
        ) : (
          <div className="divide-y divide-border-subtle">
            <AnimatePresence>
              {docs.map((doc, i) => (
                <motion.div
                  key={doc.id}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.04 }}
                  className="flex items-center gap-4 px-6 py-4 hover:bg-bg-elevated
                             transition-colors duration-200 group"
                >
                  {/* Icon */}
                  <div className="w-9 h-9 rounded-lg bg-bg-elevated border border-border-subtle
                                  flex items-center justify-center flex-shrink-0">
                    {doc.filename.toLowerCase().endsWith('.pdf')
                      ? <FileText className="w-4 h-4 text-accent-red" />
                      : <File className="w-4 h-4 text-accent-sky" />
                    }
                  </div>

                  {/* Info */}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-white truncate">{doc.filename}</p>
                    <p className="text-xs text-white/30 mt-0.5">
                      {fmtSize(doc.size_bytes)} · {new Date(doc.created_at).toLocaleDateString()}
                    </p>
                  </div>

                  {/* Status and action */}
                  <div className="flex items-center gap-3">
                    {doc.status === 'indexed' ? (
                      <span className="badge badge-sky">
                        <CheckCircle2 className="w-3 h-3" /> Indexed / Ready
                      </span>
                    ) : doc.status === 'processing' ? (
                      <span className="badge badge-yellow">
                        <Loader2 className="w-3 h-3 animate-spin" /> Processing…
                      </span>
                    ) : doc.status === 'failed' ? (
                      <span className="badge border border-accent-red/30 text-accent-red">
                        <AlertCircle className="w-3 h-3" /> Failed
                      </span>
                    ) : (
                      <span className="badge badge-yellow">
                        <Clock className="w-3 h-3" /> Pending Processing
                      </span>
                    )}
                    {isPending(doc.status) && (
                      <button
                        type="button"
                        onClick={() => void handleProcessSingle(doc.id, doc.filename)}
                        disabled={processing}
                        className="flex items-center gap-1.5 rounded-lg bg-[#D99F24] px-3 py-1.5
                                   text-xs font-semibold text-black shadow-md shadow-[#D99F24]/10
                                   transition-all duration-200 hover:bg-[#b88219]
                                   disabled:opacity-40 disabled:cursor-not-allowed"
                      >
                        <Play className="w-3 h-3" />
                        Process File
                      </button>
                    )}
                    {doc.status === 'processing' && (
                      <button
                        type="button"
                        disabled
                        className="flex items-center gap-1.5 rounded-lg border border-border-subtle
                                   px-3 py-1.5 text-xs text-white/40 opacity-50 cursor-not-allowed"
                      >
                        <Loader2 className="w-3 h-3 animate-spin" /> Indexing…
                      </button>
                    )}
                    {doc.status === 'failed' && (
                      <button
                        type="button"
                        onClick={() => void handleProcessSingle(doc.id, doc.filename)}
                        disabled={processing}
                        className="rounded-lg bg-red-500/20 px-3 py-1.5 text-xs text-red-300
                                   transition-colors hover:bg-red-500/30 disabled:opacity-40"
                      >
                        Retry
                      </button>
                    )}
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        )}
      </motion.div>
    </div>
  )
}
