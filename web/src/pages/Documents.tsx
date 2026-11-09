import { useState, useCallback, useEffect, useMemo } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, FileText, File, CheckCircle2, Clock, AlertCircle,
  RefreshCw, Play, Loader2, FileImage, ChevronRight, Search,
  CalendarDays,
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
    <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-950/20 px-2.5 py-1 text-xs font-medium text-emerald-400">
      <CheckCircle2 className="w-3 h-3" /> Indexed
    </span>
  )
  if (status === 'processing') return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[#D4AF37]/40 bg-[#D4AF37]/10 px-2.5 py-1 text-xs font-medium text-[#F5D76E]">
      <Loader2 className="h-3 w-3 animate-spin" /> Processing…
    </span>
  )
  if (status === 'failed')     return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-red-500/30 bg-red-500/10 px-2.5 py-1 text-xs font-medium text-red-400">
      <AlertCircle className="w-3 h-3" /> Failed
    </span>
  )
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[#D4AF37]/25 bg-[#D4AF37]/5 px-2.5 py-1 text-xs font-medium text-[#C9A842]">
      <Clock className="w-3 h-3" /> Pending
    </span>
  )
}

type SortOption = 'newest' | 'oldest' | 'name-asc' | 'name-desc' | 'size-desc' | 'size-asc'

export default function Documents() {
  const [docs,       setDocs]       = useState<DocumentItem[]>([])
  const [uploading,  setUploading]  = useState(false)
  const [processing, setProcessing] = useState(false)
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [sort, setSort] = useState<SortOption>('newest')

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
  const filteredDocs = useMemo(() => {
    const query = search.trim().toLowerCase()
    return docs
      .filter(doc => {
        const matchesSearch = !query || doc.filename.toLowerCase().includes(query)
        const extension = doc.filename.split('.').pop()?.toLowerCase() || ''
        return matchesSearch && (typeFilter === 'all' || extension === typeFilter)
      })
      .sort((a, b) => {
        if (sort === 'name-asc') return a.filename.localeCompare(b.filename)
        if (sort === 'name-desc') return b.filename.localeCompare(a.filename)
        if (sort === 'size-desc') return b.size_bytes - a.size_bytes
        if (sort === 'size-asc') return a.size_bytes - b.size_bytes
        const dateA = new Date(a.created_at).getTime()
        const dateB = new Date(b.created_at).getTime()
        return sort === 'oldest' ? dateA - dateB : dateB - dateA
      })
  }, [docs, search, sort, typeFilter])

  return (
    <div className="w-full space-y-5">

      {/* ── Page header ── */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex items-center justify-between"
      >
        <div className="flex items-center gap-4">
          <div className="h-12 w-1 flex-shrink-0 rounded-full bg-gradient-to-b from-[#F5D76E] to-[#D4AF37] shadow-[0_0_12px_rgba(212,175,55,0.5)]" />
          <div>
            <div className="flex items-center gap-1.5 text-xs text-slate-600 font-mono mb-1">
              <span className="text-[#666]">Corpus</span>
              <ChevronRight className="w-3 h-3" />
              <span className="text-[#A0A0A0]">Documents</span>
            </div>
            <h2 className="flex items-center gap-2 text-2xl font-semibold tracking-tight text-[#F2F0EA]">
              <FileText className="h-5 w-5 text-[#D4AF37]" /> Documents
            </h2>
            <div className="mt-1 h-px w-24 bg-gradient-to-r from-[#D4AF37]/60 to-transparent" />
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => void fetchDocs()}
            className="rounded-xl border border-white/10 bg-white/[0.03] p-2.5 text-[#A0A0A0] transition-all hover:border-[#D4AF37]/50 hover:text-[#F5D76E]"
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
          className={`documents-panel relative flex min-h-[180px] cursor-pointer flex-col items-center justify-center gap-4 rounded-2xl p-8 transition-all duration-300
                      ${isDragActive
                        ? 'border-[#F5D76E]/80 bg-[#D4AF37]/10 shadow-[0_0_24px_rgba(212,175,55,0.2)]'
                        : 'hover:bg-[#D4AF37]/[0.04]'
                      }`}
        >
          <input {...getInputProps()} aria-label="Choose documents to upload" />
          <div className="pointer-events-none absolute inset-2 rounded-xl border border-dashed border-[#D4AF37]/20" />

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
            className={`flex h-14 w-14 items-center justify-center rounded-xl border
                        ${isDragActive
                          ? 'border-[#F5D76E]/60 bg-[#D4AF37]/20'
                          : 'border-[#D4AF37]/50 bg-[#D4AF37]/10 shadow-[0_0_14px_rgba(212,175,55,0.25)]'}`}
          >
            <Upload className={`h-7 w-7 ${isDragActive ? 'text-[#F5D76E]' : 'text-[#D4AF37]'}`} />
          </motion.div>

          <div className="text-center">
            {uploading ? (
              <p className="text-[#F5D76E] text-sm font-medium">Uploading…</p>
            ) : isDragActive ? (
              <p className="text-[#F5D76E] text-sm font-medium">Drop files here</p>
            ) : (
              <>
                <p className="text-sm font-medium text-[#F2F0EA]">
                  Drag &amp; drop files, or <span className="text-[#D4AF37]">browse</span>
                </p>
                <p className="mt-1 font-mono text-xs uppercase text-[#666]">PDF · DOCX · TXT · JPG · PNG</p>
              </>
            )}
          </div>
        </div>
      </motion.div>

      {/* ── Document toolbar ── */}
      <div className="flex flex-col gap-3 rounded-xl border border-white/[0.08] bg-[#111111]/80 p-2.5 md:flex-row md:items-center md:justify-between">
        <label className="flex min-w-0 flex-1 items-center gap-2 rounded-lg border border-white/10 bg-black/30 px-3 py-2 text-[#A0A0A0] transition-all focus-within:border-[#D4AF37]/60">
          <Search className="h-4 w-4 flex-shrink-0" />
          <input
            value={search}
            onChange={event => setSearch(event.target.value)}
            placeholder="Search documents..."
            className="min-w-0 flex-1 bg-transparent text-sm text-[#F2F0EA] outline-none placeholder:text-[#666]"
          />
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={typeFilter}
            onChange={event => setTypeFilter(event.target.value)}
            aria-label="Filter by file type"
            className="rounded-lg border border-white/10 bg-[#151515] px-3 py-2 text-xs text-[#A0A0A0] outline-none focus:border-[#D4AF37]/60"
          >
            <option value="all">All Types</option>
            <option value="pdf">PDF</option>
            <option value="docx">DOCX</option>
            <option value="txt">TXT</option>
            <option value="jpg">JPG</option>
            <option value="png">PNG</option>
          </select>
          <select
            value={sort}
            onChange={event => setSort(event.target.value as SortOption)}
            aria-label="Sort documents"
            className="rounded-lg border border-white/10 bg-[#151515] px-3 py-2 text-xs text-[#A0A0A0] outline-none focus:border-[#D4AF37]/60"
          >
            <option value="newest">Newest First</option>
            <option value="oldest">Oldest First</option>
            <option value="name-asc">Name A–Z</option>
            <option value="name-desc">Name Z–A</option>
            <option value="size-desc">Largest First</option>
            <option value="size-asc">Smallest First</option>
          </select>
          <span className="rounded-lg border border-white/10 bg-[#151515] px-3 py-2 font-mono text-xs text-[#A0A0A0]">
            {filteredDocs.length === docs.length ? docs.length : `${filteredDocs.length}/${docs.length}`} documents
          </span>
        </div>
      </div>

      {/* ── Document list ── */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.15 }}
        className="documents-panel overflow-hidden rounded-2xl"
      >
        <div className="hidden grid-cols-[minmax(0,1fr)_100px_100px_minmax(150px,auto)] gap-4 border-b border-white/[0.08] px-6 py-4 text-[11px] uppercase tracking-wider text-[#666] md:grid">
          <span>Document</span><span>Size</span><span>Indexed</span><span>Status</span>
        </div>
        <div className="flex items-center justify-between border-b border-white/[0.08] px-6 py-3 md:hidden">
          <p className="text-sm font-semibold text-[#F2F0EA]">
            {filteredDocs.length} document{filteredDocs.length !== 1 ? 's' : ''}
          </p>
          <p className="font-mono text-xs text-[#666]">
            {docs.filter(d => d.status === 'indexed').length} indexed ·{' '}
            {docs.filter(d => d.status === 'uploaded').length} pending
          </p>
        </div>

        {loading ? (
          <LoadingState label="Loading documents…" />
        ) : error ? (
          <ApiErrorState error={error} onRetry={() => void fetchDocs()} />
        ) : filteredDocs.length === 0 ? (
          <div className="flex flex-col items-center gap-3 py-16 text-[#666]">
            <FileText className="w-10 h-10" />
            <EmptyState>{docs.length === 0 ? 'No documents yet — drop files above' : 'No documents match your filters'}</EmptyState>
          </div>
        ) : (
          <div className="divide-y divide-white/[0.07]">
            <AnimatePresence>
              {filteredDocs.map((doc, i) => (
                <motion.div
                  key={doc.id}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 10 }}
                  transition={{ delay: i * 0.03 }}
                  className="grid gap-4 px-4 py-3 transition-colors duration-200 hover:bg-[#D4AF37]/[0.04] md:grid-cols-[minmax(0,1fr)_100px_100px_minmax(150px,auto)] md:items-center md:px-6"
                >
                  <div className="flex min-w-0 items-center gap-3 md:min-w-0">
                    <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-xl border border-[#8B1E24]/50 bg-[#8B1E24]/20">
                      {fileIcon(doc.filename)}
                    </div>
                    <div className="min-w-0">
                      <p title={doc.filename} className="truncate text-sm font-medium text-[#F2F0EA]">{doc.filename}</p>
                      <p className="mt-0.5 flex items-center gap-1 font-mono text-xs text-[#666]">
                        <CalendarDays className="h-3 w-3" /> {new Date(doc.created_at).toLocaleDateString('en-GB')} · {fmtSize(doc.size_bytes)}
                      </p>
                    </div>
                  </div>

                  <span className="hidden font-mono text-xs text-[#A0A0A0] md:block">{fmtSize(doc.size_bytes)}</span>
                  <span className="hidden font-mono text-xs text-[#666] md:block">—</span>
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
