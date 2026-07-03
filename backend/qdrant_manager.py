"""
SecureDocAI - Qdrant Resource Manager
======================================
Singleton lifecycle manager for QdrantClient (persistent local mode, E7).

Policy
------
  * Only ONE QdrantClient may be open for a given storage path at any time.
  * All creation, reuse, and teardown flows through this module.
  * No other module in this project may call QdrantClient(...) directly.

Public API
----------
  get_client()            → QdrantClient   — reuse or create the singleton
  release_client()        → None           — close cleanly, clear reference
  collection_exists(name) → bool           — check if collection is present
  delete_collection(name) → None           — drop collection safely

Lifecycle logging
-----------------
  [Qdrant] Existing client detected. Reusing client...
  [Qdrant] Closing existing Qdrant client...
  [Qdrant] Opening new Qdrant client at: <path>
  [Qdrant] Qdrant client released successfully.
  [Qdrant] Collection '<name>' already exists.
  [Qdrant] Collection '<name>' deleted.
"""

import atexit
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─── SINGLETON STATE ──────────────────────────────────────────────────────────
# Only this module is allowed to read/write these variables.

_client = None          # type: Optional[QdrantClient]  (forward ref OK at runtime)
_client_path: Optional[str] = None   # path used when the current client was opened


# ═══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _import_qdrant():
    """Lazy-import QdrantClient so startup never fails if package is absent."""
    try:
        from qdrant_client import QdrantClient
        return QdrantClient
    except ImportError:
        raise ImportError(
            "qdrant-client not installed.\n"
            "Run: pip install qdrant-client"
        )


def _close_client(client) -> None:
    """Attempt to close a QdrantClient instance, ignoring any errors."""
    try:
        client.close()
    except Exception:
        # Some qdrant-client versions don't expose .close(); that's fine.
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def get_client(mode: str = "persistent", path: Optional[Path] = None):
    """
    Return the active QdrantClient singleton, creating it if necessary.

    Parameters
    ----------
    mode : "persistent" | "memory"
        Matches QDRANT_MODE from config.py.
    path : Path | None
        Storage folder for persistent mode.  Ignored for memory mode.

    Returns
    -------
    QdrantClient
    """
    global _client, _client_path

    path_str = str(path) if path else None

    # ── Reuse path ────────────────────────────────────────────────────────────
    if _client is not None:
        # If same path/mode, reuse unconditionally
        if mode == "memory" or path_str == _client_path:
            print("  [Qdrant] Existing client detected. Reusing client...")
            logger.debug("Qdrant: reusing existing client (path=%s)", _client_path)
            return _client

        # Different path — must close and reopen
        print("  [Qdrant] Different path detected. Closing existing Qdrant client...")
        logger.debug("Qdrant: path changed (%s → %s), closing old client", _client_path, path_str)
        _close_client(_client)
        _client = None
        _client_path = None
        print("  [Qdrant] Qdrant client released successfully.")

    # ── Create new client ─────────────────────────────────────────────────────
    QdrantClient = _import_qdrant()

    if mode == "memory":
        print("  [Qdrant] Opening new Qdrant client (in-memory mode)...")
        logger.debug("Qdrant: opening in-memory client")
        _client = QdrantClient(":memory:")
        _client_path = ":memory:"
    else:
        if not path:
            raise ValueError("path must be provided for persistent Qdrant mode.")
        Path(path).mkdir(parents=True, exist_ok=True)
        print(f"  [Qdrant] Opening new Qdrant client at: {path_str}")
        logger.debug("Qdrant: opening persistent client at %s", path_str)
        _client = QdrantClient(path=path_str)
        _client_path = path_str

    return _client


def release_client() -> None:
    """
    Close the active QdrantClient and clear the global reference.

    Safe to call multiple times — a no-op if no client is open.
    Called automatically via atexit on program exit.
    """
    global _client, _client_path

    if _client is None:
        logger.debug("Qdrant: release_client() called but no client is open — no-op.")
        return

    print("  [Qdrant] Closing existing Qdrant client...")
    logger.debug("Qdrant: closing client at %s", _client_path)
    _close_client(_client)
    _client = None
    _client_path = None
    print("  [Qdrant] Qdrant client released successfully.")


def collection_exists(name: str) -> bool:
    """
    Return True if a collection named *name* exists in the active client.

    Parameters
    ----------
    name : str
        Qdrant collection name to check.

    Returns
    -------
    bool
        True if the collection exists, False otherwise or if no client is open.
    """
    global _client

    if _client is None:
        logger.debug("Qdrant: collection_exists() called but no client open — returning False.")
        return False

    try:
        existing = [c.name for c in _client.get_collections().collections]
        exists = name in existing
        if exists:
            print(f"  [Qdrant] Collection '{name}' already exists.")
        logger.debug("Qdrant: collection_exists('%s') = %s", name, exists)
        return exists
    except Exception as e:
        logger.warning("Qdrant: collection_exists() check failed: %s", e)
        return False


def delete_collection(name: str) -> None:
    """
    Delete the named collection from the active client.

    Parameters
    ----------
    name : str
        Collection to drop.
    """
    global _client

    if _client is None:
        logger.debug("Qdrant: delete_collection() called but no client open — no-op.")
        return

    try:
        _client.delete_collection(collection_name=name)
        print(f"  [Qdrant] Collection '{name}' deleted.")
        logger.debug("Qdrant: collection '%s' deleted.", name)
    except Exception as e:
        logger.warning("Qdrant: failed to delete collection '%s': %s", name, e)


# ─── GRACEFUL SHUTDOWN ────────────────────────────────────────────────────────
# Registered once at import time.  Covers normal exit, sys.exit(), and
# unhandled exceptions.  Does NOT fire on SIGKILL.

def _atexit_handler() -> None:
    """Release the Qdrant client on program exit (atexit callback)."""
    global _client
    if _client is not None:
        logger.debug("Qdrant: atexit handler — releasing client.")
        release_client()


atexit.register(_atexit_handler)
