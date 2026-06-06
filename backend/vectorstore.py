"""
SecureDocAI - Vector Store Layer
Experiment-aware. Supports FAISS (E1–E6) and Qdrant (E7).

VECTOR_DB flag in config.py drives dispatch:
  "faiss"  → langchain-community FAISS index saved at data/vector_db/
  "qdrant" → qdrant-client local persistent store at data/qdrant_db/ (fully offline)

All langchain imports are lazy (inside functions) so startup never fails
even if packages are being installed.

Public API (unchanged from original):
  build_vectorstore(chunks)  → build fresh index, cache in memory
  load_vectorstore()         → return cached index (load from disk on first call)
  index_exists()             → True if a valid index exists on disk
  refresh_vectorstore()      → drop in-memory cache
"""

import logging
from pathlib import Path
from typing import List, Optional

from config import (
    VECTOR_DB_PATH, VECTOR_DB,
    QDRANT_PATH, QDRANT_COLLECTION_NAME, QDRANT_MODE,
)

logger = logging.getLogger(__name__)

# ─── IN-MEMORY CACHE ──────────────────────────────────────────────────────────
# One cache slot regardless of backend. Cleared by refresh_vectorstore().
_vectorstore = None


# ═══════════════════════════════════════════════════════════════════════════════
#  FAISS BACKEND   (E1 – E6)
# ═══════════════════════════════════════════════════════════════════════════════

def _faiss_index_exists() -> bool:
    return (
        (VECTOR_DB_PATH / "index.faiss").exists() and
        (VECTOR_DB_PATH / "index.pkl").exists()
    )


def _build_faiss(chunks: list):
    """Build a fresh FAISS index from document chunks and persist to disk."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        raise ImportError(
            "langchain-community not installed.\n"
            "Run: pip install langchain-community langchain-core"
        )

    from backend.embeddings import get_embedder

    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
    print(f"  🏗  Building FAISS index ({len(chunks)} chunks)...")
    for i, chunk in enumerate(chunks[:10]):
        print(i, type(chunk.page_content))
        print(chunk.page_content[:100])

    print("Total chunks:", len(chunks))
    vs = FAISS.from_documents(documents=chunks, embedding=get_embedder())
    vs.save_local(str(VECTOR_DB_PATH))
    print(f"  ✓ FAISS index saved → {VECTOR_DB_PATH}")
    return vs


def _load_faiss():
    """Load FAISS index from disk."""
    if not _faiss_index_exists():
        raise FileNotFoundError(
            f"No FAISS index found at: {VECTOR_DB_PATH}\n"
            "Process your documents first (option 2 in the CLI)."
        )

    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        raise ImportError(
            "langchain-community not installed.\n"
            "Run: pip install langchain-community langchain-core"
        )

    from backend.embeddings import get_embedder

    print("  📂 Loading FAISS index from disk...")
    vs = FAISS.load_local(
        str(VECTOR_DB_PATH),
        get_embedder(),
        allow_dangerous_deserialization=True,
    )
    print("  ✓ FAISS index loaded.")
    return vs


# ═══════════════════════════════════════════════════════════════════════════════
#  QDRANT BACKEND   (E7)
#  Fully offline — no Docker, no network calls.
#  Mode:
#    "memory"     → QdrantClient(":memory:") — fast, no persistence
#    "persistent" → QdrantClient(path=QDRANT_PATH) — survives restarts
# ═══════════════════════════════════════════════════════════════════════════════

def _get_qdrant_client():
    """Return a local offline Qdrant client based on QDRANT_MODE."""
    try:
        from qdrant_client import QdrantClient
    except ImportError:
        raise ImportError(
            "qdrant-client not installed.\n"
            "Run: pip install qdrant-client"
        )

    if QDRANT_MODE == "memory":
        print("  🧠 Qdrant mode: in-memory (no persistence)")
        return QdrantClient(":memory:")
    else:
        # persistent — local disk, fully offline
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        print(f"  💾 Qdrant mode: persistent → {QDRANT_PATH}")
        return QdrantClient(path=str(QDRANT_PATH))


def _qdrant_index_exists() -> bool:
    """
    Check whether the Qdrant collection has been built.
    For persistent mode: check for the Qdrant storage folder.
    For memory mode: always returns False (rebuilt each session).
    """
    if QDRANT_MODE == "memory":
        return False
    qdrant_storage = QDRANT_PATH / "collection" / QDRANT_COLLECTION_NAME
    return qdrant_storage.exists()


def _build_qdrant(chunks: list):
    """
    Build a Qdrant collection from document chunks using LangChain's Qdrant wrapper.
    Returns a LangChain Qdrant vectorstore object with similarity_search_with_score().
    """
    try:
        from langchain_community.vectorstores import Qdrant
    except ImportError:
        raise ImportError(
            "langchain-community not installed.\n"
            "Run: pip install langchain-community"
        )

    from backend.embeddings import get_embedder

    client = _get_qdrant_client()

    print(f"  🏗  Building Qdrant collection '{QDRANT_COLLECTION_NAME}' ({len(chunks)} chunks)...")

    vs = Qdrant.from_documents(
        documents=chunks,
        embedding=get_embedder(),
        collection_name=QDRANT_COLLECTION_NAME,
        url=None,           # Use client directly (local offline mode)
        prefer_grpc=False,
        # Pass the pre-built local client
        # LangChain Qdrant accepts client= kwarg in recent versions
        # Fallback: reconstruct path-based client inside Qdrant wrapper
        path=str(QDRANT_PATH) if QDRANT_MODE == "persistent" else None,
        location=":memory:" if QDRANT_MODE == "memory" else None,
        force_recreate=True,
    )
    print(f"  ✓ Qdrant collection ready ({QDRANT_MODE} mode)")
    return vs


def _load_qdrant():
    """
    Load existing Qdrant persistent collection.
    For in-memory mode this always rebuilds (data doesn't persist across sessions).
    """
    if QDRANT_MODE == "memory":
        raise FileNotFoundError(
            "Qdrant is in memory mode — no persistent index exists.\n"
            "Process documents to build the in-memory collection (option 2)."
        )

    if not _qdrant_index_exists():
        raise FileNotFoundError(
            f"No Qdrant collection found at: {QDRANT_PATH}\n"
            "Process your documents first (option 2 in the CLI)."
        )

    try:
        from langchain_community.vectorstores import Qdrant
    except ImportError:
        raise ImportError(
            "langchain-community not installed.\n"
            "Run: pip install langchain-community"
        )

    from backend.embeddings import get_embedder

    print(f"  📂 Loading Qdrant collection '{QDRANT_COLLECTION_NAME}' from disk...")
    vs = Qdrant.from_existing_collection(
        embedding=get_embedder(),
        collection_name=QDRANT_COLLECTION_NAME,
        path=str(QDRANT_PATH),
    )
    print("  ✓ Qdrant collection loaded.")
    return vs


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API  — experiment-aware dispatch
#  These are the only functions called by the rest of the codebase.
# ═══════════════════════════════════════════════════════════════════════════════

def index_exists() -> bool:
    """True if a valid vector index exists for the currently active backend."""
    if VECTOR_DB == "qdrant":
        return _qdrant_index_exists()
    return _faiss_index_exists()   # default: faiss (E1–E6)


def build_vectorstore(chunks: list):
    """
    Build a fresh vector index from document chunks.
    Backend selected by VECTOR_DB config flag.
    Caches result in memory for the session.
    """
    global _vectorstore
    if VECTOR_DB == "qdrant":
        _vectorstore = _build_qdrant(chunks)
    else:
        _vectorstore = _build_faiss(chunks)
    return _vectorstore


def load_vectorstore():
    """
    Return cached vectorstore, loading from disk only on first call.
    Backend selected by VECTOR_DB config flag.
    """
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    if VECTOR_DB == "qdrant":
        _vectorstore = _load_qdrant()
    else:
        _vectorstore = _load_faiss()
    return _vectorstore


def refresh_vectorstore():
    """Drop in-memory cache so next call reloads from disk (or rebuilds)."""
    global _vectorstore
    _vectorstore = None