"""
SecureDocAI v2.0 - CLI Entry Point
Experiment-aware 7-option menu. No domains. Drop files → process → ask.

Menu:
    1. Upload Document
    2. Process All Documents
    3. Ask Question
    4. Bulk Parse (Testing)        ← benchmark evaluation layer
    5. System Status
    6. Chunk N Process             ← Benchmark Annotation Engine (NEW)
    7. Exit

Usage:
    python main.py
    python main.py --backend transformers
    python main.py --experiment E2
"""

import os
import sys
import time
import shutil
import logging
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

console = Console()

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import (
    BANNER, APP_NAME, RAW_DOCS_DIR, SUPPORTED_EXTENSIONS,
    SLM_BACKEND, QNA_DIR,
    EXPERIMENT_MODE, EXPERIMENT_NAME,
    USE_BM25, USE_RERANKER, USE_CONFIDENCE, USE_MISTRAL, ACTIVE_MODEL,
    RERANKER_TYPE, VECTOR_DB, DEBUG_RETRIEVAL,
)

logging.basicConfig(level=logging.WARNING,
                    format="%(levelname)s [%(name)s]: %(message)s")


# ─── NUMPY-SAFE JSON ENCODER ─────────────────────────────────────────────────
# Rerankers (BGE, CrossEncoder) return numpy.float32 scores.
# Python's default json module cannot serialize numpy types — this encoder
# silently converts them to native Python types before writing.

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar types transparently."""
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, np.floating):   return float(obj)
            if isinstance(obj, np.integer):    return int(obj)
            if isinstance(obj, np.ndarray):    return obj.tolist()
        except ImportError:
            pass
        return super().default(obj)

# ─── DISPLAY HELPERS ──────────────────────────────────────────────────────────

def clear(): os.system("cls" if os.name == "nt" else "clear")
def hr(c="─", w=60): print(c * w)
def header(t): hr("═"); print(f"  {t}"); hr("═")
def ok(m):   print(f"\n  ✅ {m}")
def err(m):  print(f"\n  ❌ {m}")
def info(m): print(f"\n  ℹ  {m}")
def ask(m):  return input(f"\n  ▶ {m}: ").strip()


# ─── SESSION STATE ────────────────────────────────────────────────────────────
# All heavy objects are cached here — loaded once, reused forever.

class Session:
    vectorstore = None      # FAISS / Qdrant index (cached after first load)
    all_chunks  = []        # All chunks (kept for BM25 fallback reference)
    slm         = None      # SLM handler (cached after first use)
    bm25_ready  = False     # True once BM25 index has been pre-built

S = Session()


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def _recover_chunks_from_vectorstore(vs) -> list:
    """
    Recover all Document chunks from a loaded LangChain FAISS vectorstore.

    LangChain FAISS persists two artefacts:
      index.faiss — the raw FAISS binary index (vectors only)
      index.pkl   — a tuple of (InMemoryDocstore, index_to_docstore_id)

    When load_vectorstore() succeeds, the docstore is already in memory at
    vs.docstore._dict.  We reconstruct the chunk list in FAISS index order
    (position 0 → ntotal-1) so that BM25 positional assumptions hold.

    Returns:
        List of Document objects in index order, or [] on any error.
    """
    try:
        # index_to_docstore_id maps FAISS integer index -> UUID string
        id_map = getattr(vs, "index_to_docstore_id", {})
        store  = getattr(vs, "docstore", None)
        if store is None:
            return []

        internal = getattr(store, "_dict", {})
        if not internal:
            return []

        if id_map:
            # Ordered recovery: respect FAISS positional order
            chunks = []
            for idx in range(len(id_map)):
                uid = id_map.get(idx)
                if uid and uid in internal:
                    chunks.append(internal[uid])
            # If ordered recovery succeeded, return it
            if chunks:
                return chunks

        # Fallback: unordered recovery (order not guaranteed, still useful for BM25)
        return list(internal.values())

    except Exception as e:
        logger.warning("Chunk recovery from vectorstore failed: %s", e)
        return []


def _log_vectorstore_diagnostics(vs, chunks: list) -> None:
    """
    Print diagnostic counts immediately after vectorstore load.

    Output format:
      FAISS vectors loaded     : 39111
      Chunk metadata loaded    : 39111
      Documents loaded         : 34
      Indexed chunks available : 39111
    """
    try:
        faiss_count = getattr(getattr(vs, "index", None), "ntotal", "?")
    except Exception:
        faiss_count = "?"

    chunk_count = len(chunks)

    # Count unique source documents
    sources: set = set()
    for c in chunks:
        src = getattr(c, "metadata", {}).get("source", "")
        if src:
            sources.add(src)
    doc_count = len(sources) if sources else "?"

    print(f"\n  {'─'*44}")
    print(f"  FAISS vectors loaded     : {faiss_count}")
    print(f"  Chunk metadata loaded    : {chunk_count}")
    print(f"  Documents loaded         : {doc_count}")
    print(f"  Indexed chunks available : {chunk_count}")
    print(f"  {'─'*44}")

    # Validation: vector count must match chunk count
    if isinstance(faiss_count, int) and chunk_count != faiss_count:
        print(
            f"\n  WARNING: Vector index loaded but chunk metadata mismatch."
            f"\n           FAISS vectors: {faiss_count}  |  Chunks recovered: {chunk_count}"
            f"\n           BM25 and citation tracking may be unreliable."
            f"\n           Fix: re-run option 2 (Process All Documents).\n"
        )
        logger.warning(
            "FAISS/chunk count mismatch: %d vectors vs %d chunks.",
            faiss_count, chunk_count,
        )


def _ensure_vectorstore():
    """
    Load vectorstore into session cache if not already loaded.

    On first call after a fresh program start:
      1. Loads FAISS index from disk (index.faiss + index.pkl)
      2. Recovers all Document chunks from the embedded docstore
      3. Populates S.all_chunks so BM25 and citation tracking work
      4. Prints diagnostic counts and validates vector == chunk count
    """
    if S.vectorstore is not None:
        return True
    from backend.vectorstore import load_vectorstore, index_exists
    if not index_exists():
        err("No knowledge base found. Process documents first (option 2).")
        return False
    try:
        S.vectorstore = load_vectorstore()

        # ── Recover chunks from the docstore embedded in the FAISS index ──────
        # This is the fix for "Indexed chunks: 0" after a fresh program start.
        # The Document objects are already in vs.docstore._dict — we just need
        # to read them out.  menu_process() sets S.all_chunks directly after
        # ingest_all(), so we only recover here if chunks are missing.
        if not S.all_chunks:
            S.all_chunks = _recover_chunks_from_vectorstore(S.vectorstore)

        # ── Diagnostic logging ────────────────────────────────────────────────
        _log_vectorstore_diagnostics(S.vectorstore, S.all_chunks)

        return True
    except Exception as e:
        err(f"Failed to load index: {e}")
        return False


def _ensure_slm():
    """Load SLM into session cache if not already loaded."""
    if S.slm is not None:
        return True
    try:
        from backend.slm_handler import get_slm
        S.slm = get_slm()
        return True
    except Exception as e:
        err(f"SLM initialization failed: {e}")
        return False


def _print_retrieval_health() -> None:
    """
    Print a retrieval health check panel before entering Q&A mode.

    Checks:
      - FAISS index in memory
      - Embedding model loaded
      - Chunk metadata available (all_chunks > 0)
      - Source document count

    Example output:
      Retrieval Status:
        FAISS Loaded       (39111 vectors)
        Embeddings Loaded
        Chunk Metadata     (39111 chunks)
        Documents          (34 sources)
    """
    print("\n  Retrieval Status:")

    # FAISS
    if S.vectorstore is not None:
        try:
            n = S.vectorstore.index.ntotal
            print(f"    [OK] FAISS Loaded       ({n:,} vectors)")
        except Exception:
            print("    [OK] FAISS Loaded")
    else:
        print("    [!!] FAISS Not Loaded")

    # Embeddings
    try:
        from backend.embeddings import _embedder
        if _embedder is not None:
            print("    [OK] Embeddings Loaded")
        else:
            print("    [--] Embeddings Standby (loads on first query)")
    except Exception:
        print("    [--] Embeddings Standby")

    # Chunks
    chunk_count = len(S.all_chunks)
    if chunk_count > 0:
        print(f"    [OK] Chunk Metadata     ({chunk_count:,} chunks)")
    else:
        print("    [!!] Chunk Metadata Missing — BM25 disabled, citation tracking limited")

    # Source documents
    if S.all_chunks:
        sources: set = set()
        for c in S.all_chunks:
            src = getattr(c, "metadata", {}).get("source", "")
            if src:
                sources.add(src)
        if sources:
            print(f"    [OK] Documents          ({len(sources):,} sources)")
    print()


def _experiment_badge() -> str:
    """Return a compact experiment status string for the menu header."""
    flags = []
    flags.append(f"BM25:{'\u2713' if USE_BM25 else '\u2717'}")
    flags.append(f"Rerank:{'\u2713' if USE_RERANKER else '\u2717'} ({RERANKER_TYPE})")
    flags.append(f"VectorDB:{VECTOR_DB.upper()}")
    flags.append(f"Confidence:{'\u2713' if USE_CONFIDENCE else '\u2717'}")
    flags.append(f"Mistral:{'\u2713' if USE_MISTRAL else '\u2717'}")
    return "  |  ".join(flags)


# ─── MENU HANDLERS ────────────────────────────────────────────────────────────

def menu_upload():
    """Copy user files into data/raw_docs/."""
    header("UPLOAD DOCUMENT")
    print(f"\n  Drop files into: {RAW_DOCS_DIR}")
    print("  Supported: PDF, DOCX, TXT")
    print("  Enter file paths one at a time. Blank line when done.\n")

    uploaded = []
    while True:
        path_str = ask("File path (Enter to finish)")
        if not path_str:
            break
        src = Path(path_str.strip('"').strip("'"))
        if not src.exists():
            err(f"Not found: {src}")
            continue
        if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
            err(f"Unsupported type: {src.suffix}")
            continue
        dest = RAW_DOCS_DIR / src.name
        try:
            shutil.copy2(str(src), str(dest))
            uploaded.append(src.name)
            ok(f"Copied → {dest.name}")
        except Exception as e:
            err(f"Copy failed: {e}")

    if uploaded:
        print(f"\n  {len(uploaded)} file(s) added to raw_docs/")
        info("Run option 2 to process and index them.")
    else:
        info("No files uploaded.")


def menu_process():
    """Load all docs from raw_docs/, chunk, build index (FAISS or Qdrant)."""
    header("PROCESS ALL DOCUMENTS")

    from backend.ingest import ingest_all, summarize_chunks, get_raw_doc_list
    from backend.vectorstore import build_vectorstore, load_vectorstore, refresh_vectorstore

    files = get_raw_doc_list()
    if not files:
        err(f"No documents in {RAW_DOCS_DIR}. Upload files first (option 1).")
        return

    print(f"\n  Found {len(files)} file(s):")
    for f in files:
        print(f"    • {f.name}")

    # ── Qdrant: detect existing collection and offer Reuse / Rebuild / Cancel ────
    if VECTOR_DB == "qdrant":
        from backend.vectorstore import index_exists as _idx_exists
        if _idx_exists():
            print()
            print("  ┌" + "─" * 51 + "┐")
            print("  │  ⚠  Existing Qdrant collection detected.         │")
            print("  │                                                   │")
            print("  │  1. Reuse existing collection                     │")
            print("  │  2. Rebuild collection (re-embed all documents)   │")
            print("  │  3. Cancel                                        │")
            print("  └" + "─" * 51 + "┘")
            qdrant_choice = ask("Select (1/2/3)").strip()

            if qdrant_choice == "3" or qdrant_choice == "":
                info("Cancelled. Returning to menu.")
                return

            if qdrant_choice == "1":
                # ── REUSE PATH ──────────────────────────────────────────────
                # Load the existing Qdrant index (no re-embedding).
                # Still call ingest_all() so S.all_chunks is populated for BM25
                # and citation tracking — parsing is fast (no GPU work).
                try:
                    print("\n  ─── Loading Existing Collection ───")
                    vs = load_vectorstore()
                    S.vectorstore = vs

                    print("\n  ─── Parsing Documents for BM25 / Citation Tracking ───")
                    info("Re-parsing docs for chunk metadata (no re-embedding)...")
                    chunks = ingest_all()
                    S.all_chunks = chunks
                    S.bm25_ready = False

                    if USE_BM25:
                        from backend.rag_pipeline import build_bm25_index, clear_bm25_index
                        clear_bm25_index()
                        build_bm25_index(chunks)
                        S.bm25_ready = True

                    summary = summarize_chunks(chunks)
                    print("\n  ─── Summary ───")
                    for src, data in summary.items():
                        print(f"    • {src}: {data['chunks']} chunks")

                    ok(f"Existing collection loaded — {len(chunks)} chunks from {len(files)} file(s)")
                    if USE_BM25:
                        status = "✅ pre-built" if S.bm25_ready else "⚠️ not built"
                        info(f"BM25 index: {status}")

                except Exception as e:
                    err(f"Reuse failed: {e}")
                    import traceback; traceback.print_exc()
                return

            if qdrant_choice == "2":
                # ── REBUILD PATH ────────────────────────────────────────────
                # _build_qdrant() handles the full rebuild cycle internally:
                #   1. Acquires the managed client via qdrant_manager.get_client()
                #   2. Checks collection_exists() — deletes if found
                #   3. Creates a fresh collection with correct VectorParams
                #   4. Batch-embeds and inserts all chunks
                # No manual release_client() or init_from needed here.
                S.vectorstore = None
                # Fall through to the shared build block below.
            else:
                # Unrecognised input — treat as cancel
                info("Invalid choice. Returning to menu.")
                return

    # ── SHARED BUILD BLOCK (new build or Qdrant rebuild) ───────────────────
    try:
        print("\n  ─── Loading & Chunking ───")
        chunks = ingest_all()

        print("\n  ─── Building Index ───")
        vs = build_vectorstore(chunks)

        # Update session cache immediately — no need to reload from disk
        S.vectorstore = vs
        S.all_chunks  = chunks
        S.bm25_ready  = False   # Reset flag — BM25 will be built on first query

        # Pre-build BM25 index now (avoids per-query rebuild latency)
        if USE_BM25:
            from backend.rag_pipeline import build_bm25_index, clear_bm25_index
            clear_bm25_index()          # Clear any stale index from previous run
            build_bm25_index(chunks)
            S.bm25_ready = True

        # Show per-file summary
        summary = summarize_chunks(chunks)
        print("\n  ─── Summary ───")
        for src, data in summary.items():
            print(f"    • {src}: {data['chunks']} chunks")

        ok(f"Knowledge base ready — {len(chunks)} total chunks from {len(files)} file(s)")
        if USE_BM25:
            status = "✅ pre-built" if S.bm25_ready else "⚠️ not built"
            info(f"BM25 index: {status}")

    except Exception as e:
        err(f"Processing failed: {e}")
        import traceback; traceback.print_exc()


def menu_ask():
    """Ask questions against the unified knowledge base."""
    header(f"ASK A QUESTION  [{EXPERIMENT_MODE}: {EXPERIMENT_NAME}]")

    if not _ensure_vectorstore():
        return
    if not _ensure_slm():
        return

    from backend.rag_pipeline import run_rag

    # Pre-build BM25 index if chunks are loaded but index not yet built
    # (e.g., user loaded vectorstore without re-processing documents)
    if USE_BM25 and S.all_chunks and not S.bm25_ready:
        from backend.rag_pipeline import build_bm25_index
        build_bm25_index(S.all_chunks)
        S.bm25_ready = True

    # ── Retrieval health check ────────────────────────────────────────────────
    _print_retrieval_health()

    model = S.slm.info().get("model", "?")
    chunks_count = len(S.all_chunks)
    bm25_status = "pre-built" if S.bm25_ready else ("on-demand" if USE_BM25 else "OFF")
    debug_status = "ON" if DEBUG_RETRIEVAL else "OFF"
    print(f"  Model: {model}  |  Experiment: {EXPERIMENT_MODE}  |  Indexed chunks: {chunks_count}")
    print(f"  BM25 index: {bm25_status}  |  Debug: {debug_status}")
    print(f"  Context limit: {__import__('config').MAX_CONTEXT_CHARS} chars  |  Chunk size: {__import__('config').CHUNK_SIZE}")
    print("  Type 'quit' to return to the main menu.\n")

    while True:
        hr("·")
        question = ask("Your question")

        if question.lower() in ("quit", "exit", "q", "back", ""):
            break

        t0 = time.time()
        try:
            result = run_rag(
                query=question,
                vectorstore=S.vectorstore,
                all_chunks=S.all_chunks if USE_BM25 else None,
                slm=S.slm,
            )
        except Exception as e:
            err(f"Pipeline error: {e}")
            import traceback; traceback.print_exc()
            continue

        elapsed = time.time() - t0

        # ── Answer ────────────────────────────────────────────────────────────────
        console.print()
        answer_payload = result["answer"]

        if USE_MISTRAL and isinstance(answer_payload, dict):
            # ── Dual-model display (E3–E7): separate panels per model ───────
            phi3_text    = answer_payload.get("phi3",    "[No response]")
            mistral_text = answer_payload.get("mistral", "[No response]")

            dual_body = (
                f"[bold]Response from Ollama:[/bold]\n{phi3_text}\n\n"
                f"[bold]Response from Mistral 7B:[/bold]\n{mistral_text}"
            )
            console.print(Panel(
                dual_body,
                title=f"[bold green]ANSWER[/bold green]  [dim]({EXPERIMENT_MODE})[/dim]",
                border_style="green",
                padding=(1, 2),
            ))
        else:
            # ── Single-model display (E1/E2): unchanged behaviour ──────────
            console.print(Panel(
                Markdown(str(answer_payload)),
                title=f"[bold green]ANSWER[/bold green]  [dim]({EXPERIMENT_MODE})[/dim]",
                border_style="green",
                padding=(1, 2),
            ))

        # ── Sources ───────────────────────────────────────────────────────
        sources = result.get("sources", [])
        if sources:
            console.print("\n[bold yellow]  📎 SOURCES[/bold yellow]")
            seen = set()
            for s in sources:
                key = (s["source"], s["page"])
                if key not in seen:
                    seen.add(key)
                    console.print(f"    • {s['source']}  (Page {s['page']})")

        # ── Confidence (E4 only) ──────────────────────────────────────────
        if USE_CONFIDENCE and "confidence_percentage" in result:
            level = result.get("confidence_level", "?")
            pct   = result.get("confidence_percentage", "?")
            color = {"HIGH": "green", "MEDIUM": "yellow", "LOW": "red"}.get(level, "white")
            console.print(f"\n  [bold {color}]  🎯 Confidence: {pct}%  ({level})[/bold {color}]")

        # ── Stats ─────────────────────────────────────────────────────────
        stats_parts = [f"Retrieved: {result.get('retrieved','?')}"]
        if USE_RERANKER:
            stats_parts.append(f"After rerank: {result.get('final','?')}")
        stats_parts.append(f"Time: {elapsed:.1f}s")
        console.print(f"\n  [dim]{' | '.join(stats_parts)}[/dim]")

        # ── Save to JSON ──────────────────────────────────────────────────
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_q = "".join(c if c.isalnum() else "_" for c in question)[:30]
            filename = f"{EXPERIMENT_MODE}_qna_{timestamp}_{safe_q}.json"
            filepath = QNA_DIR / filename

            # Build source list — always a list of dicts (E1 baseline format)
            source_list = []
            seen_keys = set()
            for s in sources:
                key = (s["source"], s["page"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    source_list.append({"source": s["source"], "page": s["page"]})

            # Core output (E1 format — clean and minimal)
            qna_data = {
                "experiment": EXPERIMENT_MODE,
                "question":   question,
                "sources":    source_list,
            }

            # Store answer(s) — dual-model dict (E3–E7) or plain string (E1/E2)
            if USE_MISTRAL and isinstance(result["answer"], dict):
                qna_data["answer_phi3"]    = result["answer"].get("phi3",    "")
                qna_data["answer_mistral"] = result["answer"].get("mistral", "")
            else:
                qna_data["answer"] = result["answer"]

            # Add confidence fields only when active (E4)
            if USE_CONFIDENCE and "confidence_percentage" in result:
                qna_data["confidence"]            = result["confidence"]
                qna_data["confidence_percentage"] = result["confidence_percentage"]
                qna_data["confidence_level"]      = result["confidence_level"]

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(qna_data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)

            console.print(f"  [dim]💾 Saved → {filename}[/dim]")
        except Exception as e:
            console.print(f"  [red]Failed to save Q&A: {e}[/red]")


def menu_bulk_parse():
    """Bulk benchmark evaluation — option 4.

    Prompts for a JSON evaluation file, runs the full RAG pipeline on every
    question, computes all metrics, and writes results/ output files.
    Only a Rich progress bar is shown during the run — no answers are printed.
    """
    header("BULK PARSE (TESTING)")

    if not _ensure_vectorstore():
        return
    if not _ensure_slm():
        return

    # Pre-build BM25 index if needed (mirrors menu_ask behaviour)
    if USE_BM25 and S.all_chunks and not S.bm25_ready:
        from backend.rag_pipeline import build_bm25_index
        build_bm25_index(S.all_chunks)
        S.bm25_ready = True

    print("\n  Provide the path to a JSON evaluation file.")
    print("  Each item must have at least a 'question' field.")
    print("  See README for the full supported schema.\n")

    eval_path_str = ask("Evaluation JSON file path")
    if not eval_path_str:
        info("No file provided — returning to menu.")
        return

    from pathlib import Path as _Path
    eval_path = _Path(eval_path_str.strip('"').strip("'"))
    if not eval_path.exists():
        err(f"File not found: {eval_path}")
        return
    if eval_path.suffix.lower() != ".json":
        err(f"Expected a .json file, got: {eval_path.suffix}")
        return

    print(f"\n  📂 Loaded: {eval_path.name}")
    print(f"  🧪 Experiment: {EXPERIMENT_MODE}")
    print("  Starting evaluation... (no answers will be printed)\n")

    try:
        from evaluation.runner import run_bulk_evaluation
        run_bulk_evaluation(
            eval_file_path = eval_path,
            vectorstore    = S.vectorstore,
            all_chunks     = S.all_chunks if USE_BM25 else [],
            slm            = S.slm,
        )
    except Exception as e:
        err(f"Bulk evaluation failed: {e}")
        import traceback; traceback.print_exc()


def menu_chunk_n_process():
    """Benchmark Annotation Engine — option 6.

    Automatically annotates every question in testing_questions.json with:
      • supporting_chunks   — top evidence chunks from the retrieval stack
      • gold_citations      — deduplicated page references
      • annotation_confidence — average CrossEncoder evidence score [0, 1]
      • annotation_method   — "hybrid_retrieval_crossencoder"
      • search_scope        — "document_only" | "corpus_fallback"

    Writes three output files (does NOT modify testing_questions.json):
      • final_testing.json    — research-ready annotated benchmark
      • annotation_report.json — quality control statistics
      • manual_review.json    — questions with confidence < 0.70

    Does NOT load the SLM — annotation is retrieval-only.
    """
    header("CHUNK N PROCESS  [Benchmark Annotation Engine]")

    # ── Requires vectorstore + chunks (no SLM needed) ─────────────────────────
    if not _ensure_vectorstore():
        return

    # ── Pre-build BM25 index if not already ready ────────────────────────────
    if USE_BM25 and S.all_chunks and not S.bm25_ready:
        from backend.rag_pipeline import build_bm25_index
        build_bm25_index(S.all_chunks)
        S.bm25_ready = True
    elif not USE_BM25 and S.all_chunks and not S.bm25_ready:
        # Always pre-build BM25 for annotation regardless of experiment mode
        # Annotation uses hybrid retrieval regardless of active experiment flags
        from backend.rag_pipeline import build_bm25_index, _bm25_cache
        if _bm25_cache.index is None:
            build_bm25_index(S.all_chunks)
        S.bm25_ready = True

    # ── Confirm before running (long operation) ───────────────────────────────
    from pathlib import Path as _Path
    benchmark_file = BASE_DIR / "testing_questions.json"
    if not benchmark_file.exists():
        err(f"Benchmark file not found: {benchmark_file}")
        info("Place testing_questions.json in the project root directory.")
        return

    print(f"\n  📂 Benchmark file : {benchmark_file.name}")
    print(f"  📊 Corpus chunks  : {len(S.all_chunks):,}")
    print(f"  🔧 CrossEncoder   : cross-encoder/ms-marco-MiniLM-L-6-v2")
    print(f"  📝 Output files   : final_testing.json, annotation_report.json, manual_review.json")
    print()
    print("  ⚠  This will NOT modify testing_questions.json (immutable benchmark).")
    print("  ⚠  Existing output files will be overwritten if they exist.")
    print()

    confirm = ask("Proceed with annotation? (yes/no)").lower()
    if confirm not in ("yes", "y"):
        info("Annotation cancelled.")
        return

    print()
    try:
        from evaluation.annotation_engine import run_annotation_engine
        run_annotation_engine(
            vectorstore = S.vectorstore,
            all_chunks  = S.all_chunks,
        )
    except Exception as e:
        err(f"Annotation engine failed: {e}")
        import traceback; traceback.print_exc()


def menu_status():
    """Show system status including active experiment configuration."""
    header("SYSTEM STATUS")
    from backend.vectorstore import index_exists
    from backend.ingest import get_raw_doc_list

    files = get_raw_doc_list()

    # ── Experiment info table ─────────────────────────────────────────────
    console.print()
    t = Table(title=f"Experiment {EXPERIMENT_MODE}: {EXPERIMENT_NAME}", show_header=True, header_style="bold cyan")
    t.add_column("Feature",       style="dim")
    t.add_column("Status",        justify="center")
    t.add_column("Active In",     style="dim")
    t.add_row("Vector Database",     VECTOR_DB.upper(),                                    "E1–E6: FAISS | E7: Qdrant")
    t.add_row("BM25 Retrieval",      "✅ ON" if USE_BM25       else "❌ OFF",               "E2–E7")
    t.add_row("Reranker",            f"{'\u2705 ON' if USE_RERANKER else '\u274c OFF'} ({RERANKER_TYPE})", "E3,E4,E5,E7 / none=E6")
    t.add_row("Mistral (secondary)", "✅ ON" if USE_MISTRAL    else "❌ OFF",               "E3–E7")
    t.add_row("EBCS Confidence",     "✅ ON" if USE_CONFIDENCE else "❌ OFF",               "E4–E7")
    t.add_row("Active Model",        ACTIVE_MODEL,                                         "—")
    console.print(t)

    # ── File/index status ─────────────────────────────────────────────────
    print(f"\n  Raw docs folder:  {RAW_DOCS_DIR}")
    print(f"  Files in folder:  {len(files)}")
    for f in files:
        print(f"    • {f.name}")
    print(f"\n  FAISS index:      {'✓ Exists' if index_exists() else '✗ Not built yet'}")
    print(f"  Index in memory:  {'✓ Loaded' if S.vectorstore else '○ Not loaded'}")
    print(f"  Chunks cached:    {len(S.all_chunks)}")
    print(f"  SLM loaded:       {'✓ Ready' if S.slm else '○ Standby (loads on first question)'}")
    print(f"  SLM backend:      {SLM_BACKEND}")
    print(f"\n  To change experiment: edit EXPERIMENT_MODE in config.py")
    print(f"  Options: E1 (baseline) · E2 (hybrid) · E3 (rerank) · E4 (full)")
    print(f"           E5 (BGE reranker) · E6 (no reranker ablation) · E7 (Qdrant)")


# ─── MAIN MENU ────────────────────────────────────────────────────────────────

MENU = {
    "1": ("Upload Document",                          menu_upload),
    "2": ("Process All Documents",                    menu_process),
    "3": ("Ask Question",                             menu_ask),
    "4": ("Bulk Parse (Testing)",                     menu_bulk_parse),
    "5": ("System Status",                            menu_status),
    "6": ("Chunk N Process (Benchmark Annotation)",   menu_chunk_n_process),
    "7": ("Exit",                                     None),
}


def show_menu():
    clear()
    print(BANNER)
    idx = "✓" if S.vectorstore else "✗"
    slm = "✓" if S.slm else "○"
    print(f"  🧪 Experiment: [{EXPERIMENT_MODE}] {EXPERIMENT_NAME}")
    print(f"  Index: {idx}  |  SLM: {slm}  |  Chunks: {len(S.all_chunks)}")
    print(f"  {_experiment_badge()}\n")
    hr()
    for k, (label, _) in MENU.items():
        print(f"    {k}. {label}")
    hr()


def run_cli():
    parser = argparse.ArgumentParser(description="SecureDocAI — Offline Document Intelligence")
    parser.add_argument("--backend",    choices=["ollama", "transformers"], default=None)
    parser.add_argument("--experiment", choices=["E1", "E2", "E3", "E4", "E5", "E6", "E7"],
                        default=None,
                        help="Override EXPERIMENT_MODE from config.py at runtime")
    args = parser.parse_args()

    if args.backend:
        import config
        config.SLM_BACKEND = args.backend

    if args.experiment:
        import config
        from config import EXPERIMENTS
        if args.experiment in EXPERIMENTS:
            config.EXPERIMENT_MODE = args.experiment
            _e = EXPERIMENTS[args.experiment]
            config.USE_BM25        = _e["USE_BM25"]
            config.USE_RERANKER    = _e["USE_RERANKER"]
            config.USE_CONFIDENCE  = _e["USE_CONFIDENCE"]
            config.USE_MISTRAL     = _e["USE_MISTRAL"]
            config.ACTIVE_MODEL    = _e["ACTIVE_MODEL"]
            config.RERANKER_TYPE   = _e.get("RERANKER_TYPE", "crossencoder")
            config.VECTOR_DB       = _e.get("VECTOR_DB", "faiss")
            config.EXPERIMENT_NAME = _e["name"]
            print(f"  🧪 Experiment override: {args.experiment} — {_e['name']}")

    while True:
        show_menu()
        choice = input("  ▶ Select option: ").strip()

        if choice not in MENU:
            print("  Invalid option."); time.sleep(0.8); continue

        label, handler = MENU[choice]
        if choice == "7":
            clear()
            # Gracefully release the Qdrant client before exit (flushes writes,
            # frees the storage lock).  No-op for FAISS experiments.
            if VECTOR_DB == "qdrant":
                try:
                    from backend import qdrant_manager
                    qdrant_manager.release_client()
                except Exception:
                    pass
            print(f"\n  👋 Goodbye!\n")
            sys.exit(0)

        clear()
        try:
            handler()
        except KeyboardInterrupt:
            info("Interrupted.")
        except Exception as e:
            err(f"Unexpected error: {e}")
            import traceback; traceback.print_exc()

        input("\n\n  Press Enter to return to menu...")


if __name__ == "__main__":
    run_cli()