import { useState, useCallback, useEffect } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, FileText, File, CheckCircle2, Clock, AlertCircle,
         Trash2, RefreshCw, Play } from 'lucide-react'
import toast from 'react-hot-toast'

interface DocEntry {
  name:     string
  size:     number
  modified: string
  ext:      string
  status:   string
}

function fmtSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function Documents() {
  const [docs, setDocs]         = useState<DocEntry[]>([])
  const [uploading, setUploading]   = useState(false)
  const [processing, setProcessing] = useState(false)
  const [loading, setLoading]       = useState(true)

  const fetchDocs = async () => {
    try {
      const res = await fetch('/api/documents')
      const data = await res.json()
      setDocs(data.documents || [])
    } catch { /* backend not running */ }
    finally { setLoading(false) }
  }

  useEffect(() => { fetchDocs() }, [])

  const onDrop = useCallback(async (accepted: File[]) => {
    setUploading(true)
    for (const file of accepted) {
      const fd = new FormData()
      fd.append('file', file)
      try {
        const res = await fetch('/api/upload', { method: 'POST', body: fd })
        if (!res.ok) {
          const err = await res.json()
          toast.error(`Failed: ${err.detail}`)
        } else {
          toast.success(`Uploaded: ${file.name}`)
        }
      } catch {
        toast.error(`Upload failed: ${file.name}`)
      }
    }
    setUploading(false)
    fetchDocs()
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'application/pdf': ['.pdf'], 'text/plain': ['.txt'],
              'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
              'image/*': ['.jpg', '.jpeg', '.png'] },
    multiple: true,
  })

  const handleProcess = async () => {
    setProcessing(true)
    try {
      const res = await fetch('/api/process', { method: 'POST' })
      const data = await res.json()
      if (!res.ok) {
        toast.error(data.detail || 'Processing failed')
      } else {
        toast.success(`Processed ${data.chunks} chunks!`)
        fetchDocs()
      }
    } catch {
      toast.error('Processing failed — is the API server running?')
    }
    setProcessing(false)
  }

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
            onClick={fetchDocs}
            className="p-2 rounded-xl border border-border-subtle bg-bg-secondary
                       text-white/40 hover:text-white transition-all duration-200"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          <motion.button
            whileTap={{ scale: 0.97 }}
            onClick={handleProcess}
            disabled={processing || docs.length === 0}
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
          className={`relative cursor-pointer rounded-xl2 border-2 border-dashed p-12
                      flex flex-col items-center justify-center gap-4 transition-all duration-300
                      ${isDragActive
                        ? 'border-accent-sky bg-accent-sky/5 shadow-glow-sky'
                        : 'border-border-subtle bg-bg-secondary hover:border-accent-sky/40 hover:bg-bg-elevated'
                      }`}
        >
          <input {...getInputProps()} />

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
            {docs.reduce((s, d) => s + d.size, 0) > 0 ? fmtSize(docs.reduce((s, d) => s + d.size, 0)) : ''}
          </p>
        </div>

        {loading ? (
          <div className="p-6 space-y-3">
            {[...Array(3)].map((_, i) => (
              <div key={i} className="skeleton h-14 rounded-xl" />
            ))}
          </div>
        ) : docs.length === 0 ? (
          <div className="flex flex-col items-center gap-3 py-16 text-white/20">
            <FileText className="w-10 h-10" />
            <p className="text-sm">No documents yet — upload files above</p>
          </div>
        ) : (
          <div className="divide-y divide-border-subtle">
            <AnimatePresence>
              {docs.map((doc, i) => (
                <motion.div
                  key={doc.name}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.04 }}
                  className="flex items-center gap-4 px-6 py-4 hover:bg-bg-elevated
                             transition-colors duration-200 group"
                >
                  {/* Icon */}
                  <div className="w-9 h-9 rounded-lg bg-bg-elevated border border-border-subtle
                                  flex items-center justify-center flex-shrink-0">
                    {doc.ext === '.pdf'
                      ? <FileText className="w-4 h-4 text-accent-red" />
                      : <File className="w-4 h-4 text-accent-sky" />
                    }
                  </div>

                  {/* Info */}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-white truncate">{doc.name}</p>
                    <p className="text-xs text-white/30 mt-0.5">
                      {fmtSize(doc.size)} · {new Date(doc.modified).toLocaleDateString()}
                    </p>
                  </div>

                  {/* Status */}
                  <div className="flex items-center gap-2">
                    {doc.status === 'indexed' ? (
                      <span className="badge-sky">
                        <CheckCircle2 className="w-3 h-3" /> Indexed
                      </span>
                    ) : (
                      <span className="badge-yellow">
                        <Clock className="w-3 h-3" /> Pending
                      </span>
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
