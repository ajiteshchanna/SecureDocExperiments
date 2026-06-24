"""
SecureDocAI - Embedding Layer
Singleton embedder — loaded once, reused everywhere.

Offline-safe: sets HF_HUB_OFFLINE=1 temporarily during the first load
attempt so the model is never fetched from the network when already cached.
Falls back to a standard (possibly cached) load if offline mode fails.

Note: local_files_only is NOT passed via model_kwargs — it was removed as a
SentenceTransformer constructor parameter in sentence-transformers >= 3.x.
The correct offline mechanism is the HF_HUB_OFFLINE environment variable,
which is respected by huggingface-hub >= 0.17.0.
"""

import os
import logging
from typing import List
from pathlib import Path

from config import EMBEDDING_MODEL_NAME, EMBEDDING_DEVICE

logger = logging.getLogger(__name__)

_embedder = None


def _find_local_model_path() -> str | None:
    """
    Check if the model exists in any of the standard HuggingFace cache locations.
    Returns the local path if found, None otherwise.
    """
    possible_roots = [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path.home() / ".cache" / "torch" / "sentence_transformers",
        Path(os.environ.get("HF_HOME", "")) / "hub" if os.environ.get("HF_HOME") else None,
        Path(os.environ.get("SENTENCE_TRANSFORMERS_HOME", "")) if os.environ.get("SENTENCE_TRANSFORMERS_HOME") else None,
    ]

    # "sentence-transformers/all-MiniLM-L6-v2" -> "models--sentence-transformers--all-MiniLM-L6-v2"
    folder_name = "models--" + EMBEDDING_MODEL_NAME.replace("/", "--")

    for root in possible_roots:
        if root and root.exists():
            candidate = root / folder_name
            if candidate.exists():
                logger.info("Found cached model at: %s", candidate)
                return str(candidate)

    return None


def _load_embedder_offline(HuggingFaceEmbeddings):
    """
    Load the embedding model in offline mode using HF_HUB_OFFLINE=1.

    This is the correct offline mechanism for huggingface-hub >= 0.17.0.
    It does NOT pass local_files_only via model_kwargs (removed from
    SentenceTransformer.__init__ in sentence-transformers >= 3.x).

    Returns the embedder on success, raises on failure.
    """
    prev_hub_offline    = os.environ.get("HF_HUB_OFFLINE")
    prev_hf_offline     = os.environ.get("TRANSFORMERS_OFFLINE")

    try:
        os.environ["HF_HUB_OFFLINE"]       = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32,
            },
        )
        return embedder
    finally:
        # Always restore the original env state
        if prev_hub_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hub_offline

        if prev_hf_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = prev_hf_offline


def get_embedder():
    """
    Return the singleton embedder.

    Load strategy:
      1. If model is cached locally  -> attempt offline load (HF_HUB_OFFLINE=1).
         Logs: "Offline model loaded successfully"
      2. If offline load fails or model not cached -> standard load.
         Logs: "Offline load unavailable, using cached HuggingFace model"
      3. If standard load fails with a network error -> raise with clear instructions.
    """
    global _embedder
    if _embedder is not None:
        return _embedder

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError:
            raise ImportError(
                "Embedding package missing.\n"
                "Run: pip install langchain-huggingface sentence-transformers"
            )

    print(f"  Loading embedding model: {EMBEDDING_MODEL_NAME}...")

    # ── Step 1: Check if model is in the local cache ──────────────────────────
    local_path = _find_local_model_path()

    if local_path:
        print("  Found cached model — attempting offline load...")
        try:
            _embedder = _load_embedder_offline(HuggingFaceEmbeddings)
            print("  Embedding model ready. [Offline model loaded successfully]")
            return _embedder
        except Exception as e:
            logger.warning(
                "Offline load failed (%s). "
                "Offline load unavailable, using cached HuggingFace model.",
                e,
            )
            print("  Offline load unavailable, using cached HuggingFace model.")

    # ── Step 2: Standard load (uses HF cache if available, downloads if not) ──
    try:
        _embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32,
            },
        )
        print("  Embedding model ready.")
        return _embedder

    except Exception as e:
        error_msg = str(e)
        if any(kw in error_msg.lower() for kw in ("connect", "network", "huggingface.co", "offline")):
            raise RuntimeError(
                "\n"
                "  Embedding model not found in local cache.\n\n"
                "  The model needs to be downloaded ONCE while online.\n\n"
                "  --- FIX -------------------------------------------\n"
                "  1. Connect to the internet\n"
                "  2. Run:  python download_models.py\n"
                "  3. Wait for download to complete (~90 MB)\n"
                "  4. Disconnect internet\n"
                "  5. Run:  python main.py  (works offline forever now)\n"
                "  ----------------------------------------------------\n"
            )
        raise


def embed_query(query: str) -> List[float]:
    return get_embedder().embed_query(query)