"""
SecureDocAI - Vector Store Layer
Experiment-aware. Supports FAISS (E1–E6) and Qdrant (E7).

VECTOR_DB flag in config.py drives dispatch:
  "faiss"  → langchain-community FAISS index saved at data/vector_db/
  "qdrant" → qdrant-client local persistent store at data/qdrant_db/ (fully offline)

All langchain imports are lazy (inside functions) so startup never fails
even if packages are being installed.

Qdrant Client Lifecycle
-----------------------
All QdrantClient creation/reuse/teardown is handled exclusively by
backend.qdrant_manager.  This module NEVER calls QdrantClient() directly.

Qdrant Backend Notes (langchain-community >= 0.4.x compatibility)
------------------------------------------------------------------
langchain-community 0.4.x removed the Qdrant vectorstore class entirely.
The Qdrant backend is therefore implemented using the native qdrant-client
API (QdrantClient) directly, wrapped in NativeQdrantVectorStore — a thin
LangChain-compatible class that exposes similarity_search_with_score().

Collection lifecycle:
  Reuse   → open the existing collection via get_client(), no rebuild
  Rebuild → delete_collection() then recreate and insert documents

init_from is NOT used anywhere (it was removed in qdrant-client >= 1.7).

Public API (unchanged from original):
  build_vectorstore(chunks)  → build fresh index, cache in memory
  load_vectorstore()         → return cached index (load from disk on first call)
  index_exists()             → True if a valid index exists on disk
  refresh_vectorstore()      → drop in-memory cache
"""

import logging
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from config import (
    VECTOR_DB_PATH, VECTOR_DB,
    QDRANT_PATH, QDRANT_COLLECTION_NAME, QDRANT_MODE,
    EMBEDDING_MODEL_NAME,
)

logger = logging.getLogger(__name__)

# ─── IN-MEMORY CACHE ──────────────────────────────────────────────────────────
# One cache slot regardless of backend. Cleared by refresh_vectorstore().
_vectorstore = None

# Embedding dimension for all-MiniLM-L6-v2 (and other 384-dim models).
# If a different model is used, this is auto-detected on first build.
_EMBEDDING_DIM = 384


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
#  Implemented with native qdrant-client (no langchain_community.Qdrant class).
#
#  langchain-community >= 0.4.x removed the Qdrant vectorstore wrapper;
#  this implementation uses QdrantClient directly through qdrant_manager,
#  wrapped in NativeQdrantVectorStore for LangChain compatibility.
#
#  init_from is NOT used (removed in qdrant-client >= 1.7, causes AssertionError).
#
#  Mode:
#    "memory"     → QdrantClient(":memory:") — fast, no persistence
#    "persistent" → QdrantClient(path=QDRANT_PATH) — survives restarts
# ═══════════════════════════════════════════════════════════════════════════════


class NativeQdrantVectorStore:
    """
    Thin LangChain-compatible wrapper around the native qdrant-client.

    Exposes similarity_search_with_score(query, k) which is the only
    vectorstore method called by rag_pipeline.py (E7 experiment).

    This class does NOT use any deprecated or unsupported parameters such as
    init_from, force_recreate, or url=None.  All operations go through the
    managed singleton provided by backend.qdrant_manager.

    Parameters
    ----------
    client : QdrantClient
        The managed singleton client (from qdrant_manager.get_client()).
    collection_name : str
        Name of the Qdrant collection to query.
    embedder : Any
        LangChain embedder with .embed_query(text) -> List[float].
    """

    def __init__(self, client, collection_name: str, embedder):
        self._client = client
        self._collection_name = collection_name
        self._embedder = embedder

    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[Tuple]:
        """
        Return the top-k most similar documents with their similarity scores.

        Returns
        -------
        List of (Document, score) tuples, score in [0, 1] (higher = more similar).
        """
        try:
            from langchain_core.documents import Document
        except ImportError:
            from langchain.schema import Document

        # Embed the query
        query_vector = self._embedder.embed_query(query)

        # Search Qdrant — qdrant-client >= 1.7 uses query_points() instead of search()
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=k,
            with_payload=True,
        )
        hits = response.points  # list of ScoredPoint

        # Convert to (Document, score) pairs
        docs_and_scores = []
        for hit in hits:
            payload = dict(hit.payload) if hit.payload else {}
            page_content = payload.pop("page_content", "")
            metadata = payload  # remaining payload keys are metadata
            doc = Document(page_content=page_content, metadata=metadata)
            docs_and_scores.append((doc, hit.score))

        return docs_and_scores

    def similarity_search(self, query: str, k: int = 4) -> List:
        """Return documents only (without scores)."""
        return [doc for doc, _score in self.similarity_search_with_score(query, k=k)]

    def add_documents(self, documents: List) -> None:
        """Embed and append documents to the existing Qdrant collection."""
        try:
            from qdrant_client.http.models import PointStruct
        except ImportError:
            raise ImportError("qdrant-client not installed. Run: pip install qdrant-client")

        vectors = self._embedder.embed_documents([doc.page_content for doc in documents])
        points = []
        for document, vector in zip(documents, vectors):
            payload = {"page_content": document.page_content}
            payload.update(document.metadata)
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=payload,
            ))
        self._client.upsert(collection_name=self._collection_name, points=points)


# ─── INTERNAL HELPERS ─────────────────────────────────────────────────────────

def _get_embedding_dim(embedder) -> int:
    """
    Probe the embedding dimension by embedding a short string.
    Caches result in _EMBEDDING_DIM module-level variable.
    """
    global _EMBEDDING_DIM
    try:
        vec = embedder.embed_query("test")
        _EMBEDDING_DIM = len(vec)
    except Exception as e:
        logger.warning("Could not probe embedding dimension: %s — using %d", e, _EMBEDDING_DIM)
    return _EMBEDDING_DIM


def _qdrant_index_exists() -> bool:
    """
    Check whether the Qdrant collection has been built.
    For persistent mode: check for the Qdrant storage folder on disk.
    For memory mode: always returns False (rebuilt each session).
    """
    if QDRANT_MODE == "memory":
        return False
    qdrant_storage = QDRANT_PATH / "collection" / QDRANT_COLLECTION_NAME
    return qdrant_storage.exists()


def _build_qdrant(chunks: list) -> NativeQdrantVectorStore:
    """
    Build a Qdrant collection from document chunks using the native qdrant-client.

    This function does NOT use Qdrant.from_documents() (removed in
    langchain-community >= 0.4.x) or init_from (removed in qdrant-client >= 1.7).

    Lifecycle safety
    ----------------
    All Qdrant operations use the managed singleton from qdrant_manager.
    The Rebuild path calls qdrant_manager.delete_collection() before creating
    a fresh collection, so there is never a stale lock or path conflict.

    Steps
    -----
    1. Acquire managed client (qdrant_manager.get_client).
    2. Delete existing collection if present (Rebuild path).
    3. Create a new collection with VectorParams (cosine, correct dimension).
    4. Batch-insert all chunks as PointStructs.
    5. Return NativeQdrantVectorStore wrapping the managed client.
    """
    try:
        from qdrant_client.http.models import Distance, VectorParams, PointStruct
    except ImportError:
        raise ImportError(
            "qdrant-client not installed.\n"
            "Run: pip install qdrant-client"
        )

    from backend.embeddings import get_embedder
    from backend import qdrant_manager

    embedder = get_embedder()
    dim = _get_embedding_dim(embedder)

    # Acquire managed client
    if QDRANT_MODE == "persistent":
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        client = qdrant_manager.get_client(mode=QDRANT_MODE, path=QDRANT_PATH)
    else:
        client = qdrant_manager.get_client(mode="memory")

    # Drop existing collection before rebuild (safe: collection_exists guards it)
    if qdrant_manager.collection_exists(QDRANT_COLLECTION_NAME):
        print(f"  🗑  Deleting existing collection '{QDRANT_COLLECTION_NAME}'...")
        qdrant_manager.delete_collection(QDRANT_COLLECTION_NAME)

    # Create fresh collection — no init_from, no force_recreate
    print(f"  🏗  Creating Qdrant collection '{QDRANT_COLLECTION_NAME}' "
          f"(dim={dim}, cosine, {QDRANT_MODE} mode)...")
    client.create_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(f"  ✓ Collection created.")

    # Batch-embed and insert all chunks
    print(f"  📥 Embedding and inserting {len(chunks)} chunks...")
    _BATCH_SIZE = 64
    total_inserted = 0

    for batch_start in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[batch_start: batch_start + _BATCH_SIZE]
        texts = [c.page_content for c in batch]

        # Embed the batch
        vectors = embedder.embed_documents(texts)

        # Build PointStructs — payload holds page_content + all metadata
        points = []
        for chunk, vector in zip(batch, vectors):
            payload = {"page_content": chunk.page_content}
            payload.update(chunk.metadata)
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload=payload,
                )
            )

        client.upsert(collection_name=QDRANT_COLLECTION_NAME, points=points)
        total_inserted += len(points)

        if (batch_start // _BATCH_SIZE) % 5 == 0:
            print(f"    … {total_inserted}/{len(chunks)} chunks inserted")

    print(f"  ✓ Qdrant collection ready — {total_inserted} chunks ({QDRANT_MODE} mode)")
    return NativeQdrantVectorStore(client, QDRANT_COLLECTION_NAME, embedder)


def _load_qdrant() -> NativeQdrantVectorStore:
    """
    Open an existing Qdrant persistent collection (reuse path).

    This function does NOT use Qdrant.from_existing_collection() (removed in
    langchain-community >= 0.4.x) or init_from (unsupported argument).

    For in-memory mode this always raises — data doesn't persist across sessions.

    Lifecycle safety
    ----------------
    Uses the managed singleton from qdrant_manager.  No extra open/close dance
    is needed because qdrant_manager already serialises client lifecycle.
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

    from backend.embeddings import get_embedder
    from backend import qdrant_manager

    embedder = get_embedder()

    print(f"  📂 Opening Qdrant collection '{QDRANT_COLLECTION_NAME}' from disk...")
    client = qdrant_manager.get_client(mode=QDRANT_MODE, path=QDRANT_PATH)

    # Verify the collection actually exists in the client
    if not qdrant_manager.collection_exists(QDRANT_COLLECTION_NAME):
        raise FileNotFoundError(
            f"Qdrant storage folder exists but collection '{QDRANT_COLLECTION_NAME}' "
            "was not found. Re-process documents (option 2 → Rebuild)."
        )

    # Retrieve point count for diagnostics
    try:
        info = client.get_collection(QDRANT_COLLECTION_NAME)
        count = getattr(info, "points_count", "?")
        print(f"  ✓ Qdrant collection loaded — {count} vectors in index.")
    except Exception as e:
        logger.warning("Could not read collection info: %s", e)
        print(f"  ✓ Qdrant collection loaded.")

    return NativeQdrantVectorStore(client, QDRANT_COLLECTION_NAME, embedder)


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


def append_vectorstore(chunks: list):
    """Embed and append chunks to the existing local vector store."""
    global _vectorstore
    if not chunks:
        raise ValueError("Cannot append an empty document chunk list.")

    if VECTOR_DB == "qdrant":
        if _vectorstore is None:
            _vectorstore = load_vectorstore()
        _vectorstore.add_documents(chunks)
        return _vectorstore

    if _vectorstore is None:
        _vectorstore = _load_faiss()

    _vectorstore.add_documents(chunks)
    _vectorstore.save_local(str(VECTOR_DB_PATH))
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
    # Also release the managed Qdrant client (no-op for FAISS experiments)
    if VECTOR_DB == "qdrant":
        from backend import qdrant_manager
        qdrant_manager.release_client()