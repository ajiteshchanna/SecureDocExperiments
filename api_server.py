"""
SecureDocAI - FastAPI Research UI Backend
Wraps existing CLI functions. No rewrites. 100% localhost, offline.

Run:
    python api_server.py
    uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload
"""

import sys
import os
import json
import time
import shutil
import asyncio
import logging
import importlib
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, AsyncGenerator

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SecureDocAI Research API",
    description="Offline Document Intelligence — Hybrid RAG + SLM + Experiments",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.WARNING,
                    format="%(levelname)s [%(name)s]: %(message)s")
logger = logging.getLogger(__name__)

# ─── Session State ─────────────────────────────────────────────────────────────

class SessionState:
    vectorstore = None
    all_chunks: list = []
    slm = None
    processed: bool = False

S = SessionState()

# ─── Config import ─────────────────────────────────────────────────────────────

import config as cfg

# ─── Experiment data dir ───────────────────────────────────────────────────────

EXPERIMENTS_DIR = BASE_DIR / "data" / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Request Models ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    experiment: Optional[str] = None

class ExperimentRequest(BaseModel):
    experiment: str
    question: str

class ProcessRequest(BaseModel):
    filename: Optional[str] = None
    document_id: Optional[str] = None

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_doc_count() -> int:
    raw = cfg.RAW_DOCS_DIR
    if not raw.exists():
        return 0
    return sum(1 for f in raw.iterdir()
               if f.suffix.lower() in cfg.SUPPORTED_EXTENSIONS)

def _get_chunk_count() -> int:
    return len(S.all_chunks)

def _index_exists() -> bool:
    from backend.vectorstore import index_exists
    return index_exists()

def _ensure_vectorstore():
    """Load vectorstore if not already loaded."""
    if S.vectorstore is None:
        from backend.vectorstore import load_vectorstore
        S.vectorstore = load_vectorstore()


def _recover_chunks_from_vectorstore() -> list:
    """Recover persisted FAISS documents without reading files from raw_docs."""
    vectorstore = S.vectorstore
    if vectorstore is None:
        return []

    docstore = getattr(vectorstore, "docstore", None)
    documents = getattr(docstore, "_dict", None)
    if not documents:
        return []

    id_map = getattr(vectorstore, "index_to_docstore_id", {})
    if id_map:
        ordered = [
            documents[doc_id]
            for index in range(len(id_map))
            if (doc_id := id_map.get(index)) in documents
        ]
        if ordered:
            return ordered

    return list(documents.values())


def _ensure_retrieval_chunks():
    """Populate retrieval metadata from the persistent index, never by ingestion."""
    if not S.all_chunks:
        S.all_chunks = _recover_chunks_from_vectorstore()


def _ensure_slm():
    """Load SLM if not already loaded."""
    if S.slm is None:
        from backend.slm_handler import get_slm
        S.slm = get_slm()

def _run_experiment_mode(exp_id: str, question: str) -> Dict[str, Any]:
    """
    Switch config to the given experiment, run the RAG pipeline, return result.
    Does NOT permanently change the running config — reloads modules per call.
    """
    import importlib
    import config as c

    # Patch experiment mode at module level
    original_mode = c.EXPERIMENT_MODE
    c.EXPERIMENT_MODE = exp_id

    exp_cfg = c.EXPERIMENTS.get(exp_id, c.EXPERIMENTS["E1"])
    c.USE_BM25       = exp_cfg["USE_BM25"]
    c.USE_RERANKER   = exp_cfg["USE_RERANKER"]
    c.USE_CONFIDENCE = exp_cfg["USE_CONFIDENCE"]
    c.USE_MISTRAL    = exp_cfg["USE_MISTRAL"]
    c.ACTIVE_MODEL   = exp_cfg["ACTIVE_MODEL"]
    c.RERANKER_TYPE  = exp_cfg.get("RERANKER_TYPE", "crossencoder")
    c.VECTOR_DB      = exp_cfg.get("VECTOR_DB", "faiss")
    c.EXPERIMENT_NAME = exp_cfg["name"]

    # Reload pipeline module so it picks up fresh flags
    import backend.rag_pipeline as rp
    importlib.reload(rp)

    try:
        _ensure_vectorstore()
        _ensure_retrieval_chunks()
        _ensure_slm()
        start = time.time()
        result = rp.run_rag(
            query=question,
            vectorstore=S.vectorstore,
            all_chunks=S.all_chunks,
            slm=S.slm,
        )
        latency = round(time.time() - start, 2)
        result["experiment"] = exp_id
        result["experiment_name"] = exp_cfg["name"]
        result["latency"] = latency
        result["config"] = {
            "USE_BM25":       exp_cfg["USE_BM25"],
            "USE_RERANKER":   exp_cfg["USE_RERANKER"],
            "USE_CONFIDENCE": exp_cfg["USE_CONFIDENCE"],
            "USE_MISTRAL":    exp_cfg["USE_MISTRAL"],
            "ACTIVE_MODEL":   exp_cfg["ACTIVE_MODEL"],
            "RERANKER_TYPE":  exp_cfg.get("RERANKER_TYPE", "crossencoder"),
            "VECTOR_DB":      exp_cfg.get("VECTOR_DB", "faiss"),
        }
        return result
    finally:
        # Restore original mode
        c.EXPERIMENT_MODE = original_mode
        orig_cfg = c.EXPERIMENTS.get(original_mode, c.EXPERIMENTS["E1"])
        c.USE_BM25       = orig_cfg["USE_BM25"]
        c.USE_RERANKER   = orig_cfg["USE_RERANKER"]
        c.USE_CONFIDENCE = orig_cfg["USE_CONFIDENCE"]
        c.USE_MISTRAL    = orig_cfg["USE_MISTRAL"]
        c.ACTIVE_MODEL   = orig_cfg["ACTIVE_MODEL"]
        c.RERANKER_TYPE  = orig_cfg.get("RERANKER_TYPE", "crossencoder")
        c.VECTOR_DB      = orig_cfg.get("VECTOR_DB", "faiss")
        c.EXPERIMENT_NAME = orig_cfg["name"]

# ─── Routes: System ────────────────────────────────────────────────────────────

@app.get("/api/status")
def get_status():
    """Return system status — used by Dashboard cards."""
    indexed = _index_exists()
    slm_ready = S.slm is not None

    ollama_ok = False
    try:
        import urllib.request
        urllib.request.urlopen(cfg.OLLAMA_BASE_URL, timeout=2)
        ollama_ok = True
    except Exception:
        pass

    return {
        "documents_indexed": _get_doc_count(),
        "chunks":            _get_chunk_count(),
        "index_ready":       indexed,
        "slm_ready":         slm_ready,
        "ollama_online":     ollama_ok,
        "experiment_mode":   cfg.EXPERIMENT_MODE,
        "experiment_name":   cfg.EXPERIMENT_NAME,
        "active_model":      cfg.ACTIVE_MODEL,
        "use_bm25":          cfg.USE_BM25,
        "use_reranker":      cfg.USE_RERANKER,
        "use_confidence":    cfg.USE_CONFIDENCE,
        "use_mistral":       cfg.USE_MISTRAL,
        "reranker_type":     cfg.RERANKER_TYPE,
        "vector_db":         cfg.VECTOR_DB,
        "version":           cfg.APP_VERSION,
    }

@app.get("/api/experiments")
def get_experiments():
    """Return all experiment configurations."""
    return {
        "current": cfg.EXPERIMENT_MODE,
        "experiments": cfg.EXPERIMENTS,
    }

@app.post("/api/set-experiment/{exp_id}")
def set_experiment(exp_id: str):
    """Switch the active experiment mode."""
    if exp_id not in cfg.EXPERIMENTS:
        raise HTTPException(404, f"Experiment '{exp_id}' not found. Valid: {list(cfg.EXPERIMENTS.keys())}")

    exp_cfg = cfg.EXPERIMENTS[exp_id]
    cfg.EXPERIMENT_MODE  = exp_id
    cfg.USE_BM25         = exp_cfg["USE_BM25"]
    cfg.USE_RERANKER     = exp_cfg["USE_RERANKER"]
    cfg.USE_CONFIDENCE   = exp_cfg["USE_CONFIDENCE"]
    cfg.USE_MISTRAL      = exp_cfg["USE_MISTRAL"]
    cfg.ACTIVE_MODEL     = exp_cfg["ACTIVE_MODEL"]
    cfg.RERANKER_TYPE    = exp_cfg.get("RERANKER_TYPE", "crossencoder")
    cfg.VECTOR_DB        = exp_cfg.get("VECTOR_DB", "faiss")
    cfg.EXPERIMENT_NAME  = exp_cfg["name"]

    # Reset SLM singleton so it re-initialises with new model config
    S.slm = None

    # Reload pipeline module
    import backend.rag_pipeline as rp
    importlib.reload(rp)

    return {"ok": True, "experiment": exp_id, "name": exp_cfg["name"]}

# ─── Routes: Documents ─────────────────────────────────────────────────────────

@app.get("/api/documents")
def list_documents():
    """List all documents in raw_docs."""
    docs = []
    if cfg.RAW_DOCS_DIR.exists():
        for f in sorted(cfg.RAW_DOCS_DIR.iterdir()):
            if f.suffix.lower() in cfg.SUPPORTED_EXTENSIONS + cfg.IMAGE_EXTENSIONS:
                stat = f.stat()
                docs.append({
                    "name":     f.name,
                    "size":     stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "ext":      f.suffix.lower(),
                    "pages":    None,  # Could add PDF page count here
                    "status":   "indexed" if _index_exists() else "pending",
                })
    return {"documents": docs, "total": len(docs)}

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to raw_docs."""
    allowed = set(cfg.SUPPORTED_EXTENSIONS + cfg.IMAGE_EXTENSIONS)
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    dest = cfg.RAW_DOCS_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return {
        "ok":       True,
        "filename": file.filename,
        "size":     dest.stat().st_size,
        "path":     str(dest),
    }

@app.post("/api/process")
def process_documents(payload: Optional[ProcessRequest] = None):
    """
    Process one uploaded document or the full corpus when no file is supplied.
    """
    from backend.ingest import ingest_all
    from backend.vectorstore import append_vectorstore, build_vectorstore, refresh_vectorstore

    if _get_doc_count() == 0:
        raise HTTPException(400, "No documents found in raw_docs. Upload files first.")

    try:
        if payload and payload.filename:
            print(f"\n  📂 Loading document: {payload.filename}")
            new_chunks = ingest_all(target_filename=payload.filename)

            if _index_exists():
                S.vectorstore = append_vectorstore(new_chunks)
            else:
                S.vectorstore = build_vectorstore(new_chunks)
            S.all_chunks.extend(new_chunks)
            S.processed = True
            return {
                "status": "success",
                "document_id": payload.document_id or payload.filename,
                "processed_file": payload.filename,
                "result": {"chunks": len(new_chunks)},
            }

        print("\n  📂 Loading documents...")
        docs = ingest_all()

        S.all_chunks = docs
        print(f"  ✓ Loaded {len(docs)} chunks.")

        S.vectorstore = build_vectorstore(docs)
        refresh_vectorstore()
        S.vectorstore = None
        _ensure_vectorstore()
        S.processed = True

        return {
            "ok":     True,
            "chunks": len(docs),
            "message": f"Processed {len(docs)} chunks from {_get_doc_count()} documents.",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))

# ─── Routes: Query ─────────────────────────────────────────────────────────────

@app.post("/api/query")
def run_query(req: QueryRequest):
    """Run a RAG query with the current experiment mode."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    if not _index_exists():
        raise HTTPException(400, "No vector index found. Process documents first.")

    try:
        import backend.rag_pipeline as rp
        _ensure_vectorstore()
        _ensure_retrieval_chunks()
        _ensure_slm()

        start = time.time()
        result = rp.run_rag(
            query=req.question,
            vectorstore=S.vectorstore,
            all_chunks=S.all_chunks,
            slm=S.slm,
        )
        latency = round(time.time() - start, 2)
        result["latency"] = latency
        result["experiment"] = cfg.EXPERIMENT_MODE
        result["experiment_name"] = cfg.EXPERIMENT_NAME
        return result
    except Exception as e:
        logger.exception("Query error")
        raise HTTPException(500, str(e))

# ─── Routes: Single Experiment ─────────────────────────────────────────────────

@app.post("/api/run-experiment/{exp_id}")
def run_single_experiment(exp_id: str, req: QueryRequest):
    """Run a specific experiment without permanently changing config."""
    if exp_id not in cfg.EXPERIMENTS:
        raise HTTPException(404, f"Unknown experiment: {exp_id}")

    if not _index_exists():
        raise HTTPException(400, "No vector index found. Process documents first.")

    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    try:
        result = _run_experiment_mode(exp_id, req.question)
        return result
    except Exception as e:
        logger.exception(f"Experiment {exp_id} error")
        raise HTTPException(500, str(e))

# ─── Routes: ALL Experiments (SSE Streaming) ───────────────────────────────────

async def _stream_all_experiments(question: str) -> AsyncGenerator[str, None]:
    """
    Stream experiment results one by one via Server-Sent Events.
    Format: data: <json>\n\n
    """
    all_results = []
    exp_ids = list(cfg.EXPERIMENTS.keys())  # E1–E7

    yield f"data: {json.dumps({'type': 'start', 'total': len(exp_ids), 'experiments': exp_ids})}\n\n"

    for exp_id in exp_ids:
        yield f"data: {json.dumps({'type': 'running', 'experiment': exp_id})}\n\n"
        await asyncio.sleep(0.05)  # Give client time to render

        try:
            # Run in thread pool to avoid blocking event loop
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, _run_experiment_mode, exp_id, question
            )
            all_results.append(result)
            yield f"data: {json.dumps({'type': 'result', 'experiment': exp_id, 'result': result})}\n\n"
        except Exception as e:
            err = {"type": "error", "experiment": exp_id, "error": str(e)}
            all_results.append({"experiment": exp_id, "error": str(e)})
            yield f"data: {json.dumps(err)}\n\n"

        await asyncio.sleep(0.1)

    # Save benchmark run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"benchmark_{timestamp}"
    save_path = EXPERIMENTS_DIR / f"{run_id}.json"
    save_data = {
        "run_id":    run_id,
        "question":  question,
        "timestamp": datetime.now().isoformat(),
        "results":   all_results,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, default=str)

    yield f"data: {json.dumps({'type': 'complete', 'run_id': run_id, 'results': all_results})}\n\n"

@app.post("/api/run-all-experiments")
async def run_all_experiments(req: QueryRequest):
    """Stream all experiment results via SSE."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    if not _index_exists():
        raise HTTPException(400, "No vector index found. Process documents first.")

    return StreamingResponse(
        _stream_all_experiments(req.question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )

# ─── Routes: Benchmark History ─────────────────────────────────────────────────

@app.get("/api/benchmark-history")
def get_benchmark_history():
    """List saved benchmark runs."""
    runs = []
    for f in sorted(EXPERIMENTS_DIR.glob("benchmark_*.json"), reverse=True):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            runs.append({
                "run_id":    data.get("run_id", f.stem),
                "question":  data.get("question", ""),
                "timestamp": data.get("timestamp", ""),
                "experiments_run": len(data.get("results", [])),
            })
        except Exception:
            continue
    return {"runs": runs}

@app.get("/api/benchmark-history/{run_id}")
def get_benchmark_run(run_id: str):
    """Get a specific benchmark run's full results."""
    path = EXPERIMENTS_DIR / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(404, f"Run '{run_id}' not found.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)

@app.get("/api/export/{run_id}")
def export_run(run_id: str, format: str = "json"):
    """Export a benchmark run as JSON, CSV, or Markdown."""
    path = EXPERIMENTS_DIR / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(404, f"Run '{run_id}' not found.")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if format == "json":
        return JSONResponse(content=data)

    elif format == "csv":
        rows = ["Experiment,Name,Latency,Confidence,Confidence%,Model,Reranker,VectorDB,Answer"]
        for r in data.get("results", []):
            row = ",".join([
                r.get("experiment", ""),
                f'"{r.get("experiment_name", "")}"',
                str(r.get("latency", "")),
                str(r.get("confidence", "N/A")),
                str(r.get("confidence_percentage", "N/A")),
                r.get("config", {}).get("ACTIVE_MODEL", ""),
                r.get("config", {}).get("RERANKER_TYPE", ""),
                r.get("config", {}).get("VECTOR_DB", ""),
                f'"{r.get("answer", "").replace(chr(34), chr(39))}"',
            ])
            rows.append(row)
        csv_text = "\n".join(rows)
        return StreamingResponse(
            iter([csv_text]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={run_id}.csv"}
        )

    elif format == "markdown":
        lines = [
            f"# SecureDocAI Benchmark: {run_id}",
            f"\n**Question:** {data.get('question', '')}",
            f"\n**Timestamp:** {data.get('timestamp', '')}",
            "\n---\n",
            "| Experiment | Name | Latency | Confidence | Model | Reranker |",
            "|---|---|---|---|---|---|",
        ]
        for r in data.get("results", []):
            conf = f"{r.get('confidence_percentage', 'N/A')}%"
            lines.append(
                f"| {r.get('experiment','')} | {r.get('experiment_name','')} | "
                f"{r.get('latency','')}s | {conf} | "
                f"{r.get('config',{}).get('ACTIVE_MODEL','')} | "
                f"{r.get('config',{}).get('RERANKER_TYPE','')} |"
            )
        lines.append("\n---\n## Answers\n")
        for r in data.get("results", []):
            lines.append(f"### {r.get('experiment','')} — {r.get('experiment_name','')}\n")
            lines.append(f"{r.get('answer', 'N/A')}\n")
        md_text = "\n".join(lines)
        return StreamingResponse(
            iter([md_text]),
            media_type="text/markdown",
            headers={"Content-Disposition": f"attachment; filename={run_id}.md"}
        )

    raise HTTPException(400, f"Unknown format: {format}. Use json, csv, or markdown.")

# ─── Health ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "name": "SecureDocAI API", "version": "2.0.0"}

@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

# ─── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("\n  🚀 SecureDocAI API Server")
    print("  📡 http://localhost:8000")
    print("  📖 Docs: http://localhost:8000/docs\n")
    uvicorn.run("api_server:app", host="127.0.0.1", port=8000, reload=True)
