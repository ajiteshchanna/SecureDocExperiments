"""
SecureDocAI -- Product Logging Foundation  (Phase 2)

Provides a single ``configure_logging()`` entry point that sets up rotating
log files in the product-owned log directory and a console handler for
development.

Design requirements
-------------------
* Product-owned log location -- all log files go under ``ProductPaths.logs_root``
  (default: ``%LOCALAPPDATA%\\SecureDocAI\\logs``).  Nothing is written to the
  E1 research directory.

* Configurable level -- controlled by ``ProductSettings.log_level`` or
  overridden by the ``SECUREDOCAI_LOG_LEVEL`` environment variable.

* Qt-safe -- this module does NOT import PySide6 or any Qt class.  The
  PySide6 UI layer is responsible for routing Qt messages into the Python
  logging system; this module only sets up the Python side.

* Background-job-safe -- the ``logging`` module is thread-safe by default.
  Background worker threads may call ``logging.getLogger(__name__)`` directly
  after ``configure_logging()`` has been called once from the main thread.

* Lightweight -- no third-party logging packages (structlog, loguru, etc.).
  Python stdlib ``logging.handlers.RotatingFileHandler`` is sufficient for V1.

Usage
-----
Call ``configure_logging()`` once at application startup (before any other
product module logs a message)::

    from securedocai.logging_config import configure_logging
    from securedocai.config import ProductSettings
    from securedocai.storage.paths import ProductPaths

    settings = ProductSettings.from_env()
    paths = ProductPaths(data_root=settings.data_root)
    configure_logging(paths=paths, level=settings.log_level)

Subsequent calls are idempotent -- if the root logger already has handlers
attached by this module, ``configure_logging()`` returns immediately.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

#: Sentinel flag: have we already set up our handlers?
_LOGGING_CONFIGURED: bool = False

#: Name of the rotating log file.
_LOG_FILENAME: str = "securedocai.log"

#: Maximum size per log file before rotation (5 MiB).
_LOG_MAX_BYTES: int = 5 * 1024 * 1024

#: Number of rotated backup files to keep.
_LOG_BACKUP_COUNT: int = 3

#: Format string for all log records.
_LOG_FORMAT: str = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)

#: Date format for log timestamps (ISO-8601 local).
_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    paths: object,
    level: str = "INFO",
    *,
    console: bool = True,
    force: bool = False,
) -> None:
    """
    Configure rotating file logging and an optional console handler.

    This function is idempotent: calling it more than once with the same
    settings has no effect unless *force* is ``True``.

    Parameters
    ----------
    paths:
        A :class:`~securedocai.storage.paths.ProductPaths` instance.  The
        ``logs_root`` directory is created if it does not exist.  The type
        is ``object`` here to avoid a circular import; the duck-typed
        interface requires only a ``.logs_root`` property that returns a
        ``pathlib.Path``.
    level:
        Python logging level string -- one of ``"DEBUG"``, ``"INFO"``,
        ``"WARNING"``, ``"ERROR"``, ``"CRITICAL"``.  Invalid values fall
        back to ``"INFO"`` with a warning.
    console:
        When ``True`` (the default), also attach a ``StreamHandler`` to
        ``sys.stderr``.  Set to ``False`` for background-only contexts or
        when the caller manages its own console output.
    force:
        When ``True``, tear down existing handlers and reconfigure.  Use
        only in tests that need to redirect logging between test cases.

    Side effects
    ------------
    * Calls ``paths.logs_root.mkdir(parents=True, exist_ok=True)``
      (swallows ``OSError`` and logs a warning to stderr only, so a
      missing-directory error does not crash the application startup).
    * Attaches handlers to the root ``""`` logger.
    * Sets the root logger level to *level*.
    """
    global _LOGGING_CONFIGURED  # noqa: PLW0603

    if _LOGGING_CONFIGURED and not force:
        return

    # Resolve the numeric level.  Fall back to INFO for unrecognised strings.
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO
        # We cannot use the logger yet -- print directly.
        import sys

        print(
            f"[securedocai] WARNING: unknown log level {level!r}, defaulting to INFO",
            file=sys.stderr,
        )

    root = logging.getLogger()

    # If forcing re-configuration, remove existing product handlers.
    if force:
        _remove_product_handlers(root)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # -- Rotating file handler ------------------------------------------
    log_file: Path | None = None
    try:
        logs_dir: Path = paths.logs_root  # type: ignore[attr-defined]
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / _LOG_FILENAME

        file_handler = logging.handlers.RotatingFileHandler(
            filename=str(log_file),
            maxBytes=_LOG_MAX_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
            encoding="utf-8",
            delay=True,  # do not open the file until the first record is emitted
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(numeric_level)
        _mark_handler(file_handler)
        root.addHandler(file_handler)
    except OSError as exc:
        import sys

        print(
            f"[securedocai] WARNING: could not create log file ({exc}). "
            "File logging disabled for this session.",
            file=sys.stderr,
        )

    # -- Console handler ------------------------------------------------
    if console:
        import sys

        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(numeric_level)
        _mark_handler(console_handler)
        root.addHandler(console_handler)

    root.setLevel(numeric_level)
    _LOGGING_CONFIGURED = True

    # Emit the first structured log line so the log file and startup
    # fingerprint appear together.
    _startup_log(log_file, level)


def get_logger(name: str) -> logging.Logger:
    """
    Return a product-namespaced logger.

    Equivalent to ``logging.getLogger(name)`` but documents the convention
    that all product loggers should use module ``__name__`` as the name::

        logger = get_logger(__name__)

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module.
    """
    return logging.getLogger(name)


def app_log_file_path(paths: object) -> Path:
    """
    Return the expected path to the main application log file.

    Parameters
    ----------
    paths:
        A :class:`~securedocai.storage.paths.ProductPaths` instance.
    """
    return paths.logs_root / _LOG_FILENAME  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

#: Marker attribute set on handlers added by this module.
_HANDLER_MARKER: str = "_securedocai_handler"


def _mark_handler(handler: logging.Handler) -> None:
    """Tag a handler so we can identify and remove it on forced reconfiguration."""
    setattr(handler, _HANDLER_MARKER, True)


def _remove_product_handlers(root: logging.Logger) -> None:
    """Remove all handlers previously added by this module."""
    to_remove = [h for h in root.handlers if getattr(h, _HANDLER_MARKER, False)]
    for handler in to_remove:
        handler.close()
        root.removeHandler(handler)


def _startup_log(log_file: Path | None, level: str) -> None:
    """Emit a startup summary as the first log line."""
    import securedocai.config as cfg
    from securedocai import __version__

    logger = logging.getLogger("securedocai.startup")
    logger.info(
        "SecureDocAI v%s  |  log_level=%s  |  log_file=%s",
        __version__,
        level,
        log_file or "<file logging disabled>",
    )
    logger.debug(
        "Algorithm fingerprint: %s  |  E5 frozen constants: "
        "FAISS_TOP_K=%d  BM25_TOP_K=%d  RERANKER_TOP_K=%d  "
        "EMBEDDING=%s  BGE=%s  CHUNK=%d/%d",
        cfg.ProductSettings.algorithm_fingerprint(),
        cfg.FAISS_TOP_K,
        cfg.BM25_TOP_K,
        cfg.RERANKER_TOP_K,
        cfg.EMBEDDING_MODEL_NAME,
        cfg.BGE_RERANKER_MODEL_NAME,
        cfg.CHUNK_SIZE,
        cfg.CHUNK_OVERLAP,
    )
