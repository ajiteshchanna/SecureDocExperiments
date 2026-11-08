import { useState, useCallback, useEffect } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, FileText, File, CheckCircle2, Clock, AlertCircle,
  RefreshCw, Play, Loader2, FileImage, ChevronRight,
} from 'lucide-react'
import toast from 'react-hot-toast'
import { api } from '../api/client'
import { ApiErrorState, EmptyState, LoadingState } from '../components/ApiState'
import { useApiResource } from '../hooks/useApiResource'
import type { DocumentItem } from '../api/types'

function fmtSize(bytes: number) {
  if (bytes < 1024)             return `${bytes} B`
  if (bytes < 1024 * 1024)      return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function fileIcon(filename: string) {
  const ext = filename.split('.').pop()?.toLowerCase()
  if (ext === 'pdf')                return <FileText className="w-4 h-4 text-red-400" />
  if (ext === 'png' || ext === 'jpg' || ext === 'jpeg')
                                    return <FileImage className="w-4 h-4 text-emerald-400" />
  if (ext === 'docx')               return <FileText className="w-4 h-4 text-blue-400" />
  return                                    <File className="w-4 h-4 text-slate-400" />
}

function StatusPill({ status }: { status: DocumentItem['status'] }) {
  if (status === 'indexed')    return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border border-emerald-500/40 text-emerald-400 bg-emerald-950/20">
      <CheckCircle2 className="w-3 h-3" /> Indexed
    </span>
  )
  if (status === 'processing') return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border border-blue-500/20 text-blue-400 bg-blue-500/10">
      <Loader2 className="w-3 h-3 animate-spin" /> Processing…
    </span>
  )
  if (status === 'failed')     return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border border-red-500/30 text-red-400 bg-red-500/10">
      <AlertCircle className="w-3 h-3" /> Failed
    </span>
  )
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border border-amber-500/30 text-amber-400 bg-amber-500/10">
      <Clock className="w-3 h-3" /> Pending
    </span>
  )
}

export default function Documents() {
  const [docs,       setDocs]       = useState<DocumentItem[]>([])
  const [uploading,  setUploading]  = useState(false)
  const [processing, setProcessing] = useState(false)

  const { data, loading, error, reload: fetchDocs } = useApiResource(api.getDocuments)

  useEffect(() => {
    if (!data) return
    setDocs(prev => data.documents.map(doc => {
      const local = prev.find(d => d.id === doc.id || d.filename === doc.filename)
      return local && local.status !== 'indexed' ? { ...doc, ...local } : doc
    }))
  }, [data])

  const onDrop = useCallback(async (accepted: File[], rejected: { file: File }[]) => {
    if (rejected.length > 0)
      toast.error(`${rejected.length} file(s) rejected. Use PDF, DOCX, TXT, JPG, or PNG.`)
    if (accepted.length === 0) return
    setUploading(true)
    try {
      const results = await Promise.allSettled(accepted.map(f => api.uploadDocument(f)))
      const ok = results.flatMap((r, i) => {
        if (r.status !== 'fulfilled') return []
        const u = r.value
        return [{ id: u.document_id || u.filename || accepted[i].name,
                  filename: u.filename || accepted[i].name,
                  size_bytes: u.size, created_at: new Date().toISOString(),
                  status: 'uploaded' as const }]
      })
      results.forEach((r, i) => {
        if (r.status === 'rejected')
          toast.error(`${accepted[i].name}: ${r.reason instanceof Error ? r.reason.message : 'Upload failed.'}`)
      })
      if (ok.length > 0) {
        setDocs(p => [...ok, ...p])
        toast.success(`Uploaded ${ok.length} document${ok.length === 1 ? '' : 's'}.`)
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
    setDocs(p => p.map(d => d.status === 'uploaded' ? { ...d, status: 'processing', error_message: undefined } : d))
    try {
      const r = await api.processDocuments()
      toast.success(`Processed ${r.chunks} chunks!`)
      setDocs(p => p.map(d => d.status === 'processing' ? { ...d, status: 'indexed' } : d))
      await fetchDocs()
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Processing failed.'
      toast.error(msg)
      setDocs(p => p.map(d => d.status === 'processing' ? { ...d, status: 'failed', error_message: msg } : d))
    } finally {
      setProcessing(false)
    }
  }

  const handleProcessSingle = async (docId: string, filename: string) => {
    setDocs(p => p.map(d => d.id === docId ? { ...d, status: 'processing', error_message: undefined } : d))
    try {
      await api.processSingleDocument(docId, filename)
      setDocs(p => p.map(d => d.id === docId ? { ...d, status: 'indexed' } : d))
      toast.success(`${filename} indexed.`)
      await fetchDocs()
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Processing failed.'
      toast.error(`${filename}: ${msg}`)
      setDocs(p => p.map(d => d.id === docId ? { ...d, status: 'failed', error_message: msg } : d))
    }
  }

  const pendingCount = docs.filter(d => d.status === 'uploaded').length

  return (
    <div className="w-full space-y-6">

      {/* ── Page header ── */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex items-center justify-between"
      >
        <div className="flex items-center gap-4">
          <div className="w-1 h-8 rounded-full bg-gradient-to-b from-red-500 to-red-700 shadow-red-glow flex-shrink-0" />
          <div>
            <div className="flex items-center gap-1.5 text-xs text-slate-600 font-mono mb-1">
              <span>Corpus</span>
              <ChevronRight className="w-3 h-3" />
              <span className="text-slate-400">Documents</span>
            </div>
            <h2 className="text-2xl font-extrabold text-white tracking-tight">Documents</h2>
            <div className="h-px w-24 bg-gradient-to-r from-[#D99F24]/50 to-transparent mt-1" />
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => void fetchDocs()}
            className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-white/40 hover:text-white hover:border-red-500/30 transition-all"
          >
            <RefreshCw className="w-4 h-4" />
          </button>

          {pendingCount > 0 && (
            <motion.button
              whileTap={{ scale: 0.97 }}
              onClick={handleProcess}
              disabled={processing || uploading}
              className="btn-primary flex items-center gap-2 disabled:opacity-40 disabled:cursor-not-allowed text-sm"
            >
              {processing
                ? <><RefreshCw className="w-4 h-4 animate-spin" /> Processing…</>
                : <><Play className="w-4 h-4" /> Process All ({pendingCount})</>
              }
            </motion.button>
          )}
        </div>
      </motion.div>

      {/* ── Drop Zone ── */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08 }}
      >
        <div
          {...getRootProps()}
          role="button"
          aria-label="Upload documents"
          className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-10
                      flex flex-col items-center justify-center gap-4 transition-all duration-300
                      ${isDragActive
                        ? 'border-red-400/70 bg-red-500/10 shadow-red-glow'
                        : 'border-red-600/40 hover:border-red-500/60 bg-red-950/5 hover:bg-red-950/10'
                      }`}
        >
          <input {...getInputProps()} aria-label="Choose documents to upload" />

          <AnimatePresence>
            {isDragActive && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="absolute inset-0 rounded-2xl bg-red-500/5 border-2 border-red-400/40"
              />
            )}
          </AnimatePresence>

          <motion.div
            animate={uploading
              ? { rotate: 360 }
              : isDragActive ? { scale: 1.15 } : { scale: 1 }}
            transition={uploading
              ? { duration: 1, repeat: Infinity, ease: 'linear' }
              : { duration: 0.2 }}
            className={`w-14 h-14 rounded-2xl flex items-center justify-center border
                        ${isDragActive
                          ? 'border-red-400/40 bg-red-500/20'
                          : 'border-red-600/30 bg-red-950/20'}`}
          >
            <Upload className={`w-6 h-6 ${isDragActive ? 'text-red-400' : 'text-[#D99F24]'}`} />
          </motion.div>

          <div className="text-center">
            {uploading ? (
              <p className="text-red-400 font-medium text-sm">Uploading…</p>
            ) : isDragActive ? (
              <p className="text-red-400 font-medium text-sm">Drop files here</p>
            ) : (
              <>
                <p className="text-white/60 font-medium text-sm">
                  Drag &amp; drop files, or <span className="text-[#D99F24]">browse</span>
                </p>
                <p className="text-xs text-white/25 mt-1 font-mono">PDF · DOCX · TXT · JPG · PNG</p>
              </>
            )}
          </div>
        </div>
      </motion.div>

      {/* ── Document list ── */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.15 }}
        className="card overflow-hidden"
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-red-600/10">
          <p className="text-sm font-semibold text-white">
            {docs.length} document{docs.length !== 1 ? 's' : ''}
          </p>
          <p className="text-xs text-white/30 font-mono">
            {docs.filter(d => d.status === 'indexed').length} indexed ·{' '}
            {docs.filter(d => d.status === 'uploaded').length} pending
          </p>
        </div>

        {loading ? (
          <LoadingState label="Loading documents…" />
        ) : error ? (
          <ApiErrorState error={error} onRetry={() => void fetchDocs()} />
        ) : docs.length === 0 ? (
          <div className="flex flex-col items-center gap-3 py-16 text-white/20">
            <FileText className="w-10 h-10" />
            <EmptyState>No documents yet — drop files above</EmptyState>
          </div>
        ) : (
          <div className="divide-y divide-red-600/10">
            <AnimatePresence>
              {docs.map((doc, i) => (
                <motion.div
                  key={doc.id}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 10 }}
                  transition={{ delay: i * 0.03 }}
                  className="flex items-center gap-4 px-6 py-4 hover:bg-red-950/10 transition-colors duration-200 group"
                >
                  {/* File icon */}
                  <div className="w-9 h-9 rounded-xl bg-red-950/20 border border-red-600/20 flex items-center justify-center flex-shrink-0">
                    {fileIcon(doc.filename)}
                  </div>

                  {/* Filename + meta */}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-white truncate">{doc.filename}</p>
                    <p className="text-xs text-white/30 mt-0.5 font-mono">
                      {fmtSize(doc.size_bytes)} · {new Date(doc.created_at).toLocaleDateString('en-GB')}
                    </p>
                  </div>

                  {/* Status pill + action */}
                  <div className="flex items-center gap-3">
                    <StatusPill status={doc.status} />

                    {doc.status === 'uploaded' && (
                      <button
                        type="button"
                        onClick={() => void handleProcessSingle(doc.id, doc.filename)}
                        disabled={processing}
                        className="btn-gold flex items-center gap-1.5 text-xs disabled:opacity-40 disabled:cursor-not-allowed"
                      >
                        <Play className="w-3 h-3" /> Process File
                      </button>
                    )}

                    {doc.status === 'processing' && (
                      <button
                        type="button" disabled
                        className="flex items-center gap-1.5 rounded-xl border border-white/10 px-3 py-1.5 text-xs text-white/40 opacity-50 cursor-not-allowed"
                      >
                        <Loader2 className="w-3 h-3 animate-spin" /> Indexing…
                      </button>
                    )}

                    {doc.status === 'failed' && (
                      <button
                        type="button"
                        onClick={() => void handleProcessSingle(doc.id, doc.filename)}
                        disabled={processing}
                        className="rounded-xl bg-red-500/15 border border-red-500/30 px-3 py-1.5 text-xs text-red-300 hover:bg-red-500/25 transition-colors disabled:opacity-40"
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
