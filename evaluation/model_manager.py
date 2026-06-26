"""
SecureDocAI — Evaluation Model Manager
Provides offline-safe model loading and fallback hierarchy for evaluation metrics.

SecureDocAI is a fully offline system. This module ensures that evaluation
metrics NEVER fail because a HuggingFace model is unavailable over the network.

Fallback Hierarchy
------------------
BERTScore / Context Coverage (Sc):
  1. distilbert-base-uncased       (local HF cache)
  2. bert-base-uncased             (local HF cache)
  3. cosine_similarity(all-MiniLM-L6-v2)   ← always available (already used by RAG)

Faithfulness (NLI-based):
  1. cross-encoder/nli-deberta-v3-base   (local HF cache)
  2. microsoft/deberta-v3-base-mnli      (local HF cache)
  3. cosine_similarity(all-MiniLM-L6-v2) ← always available

Public API
----------
EvalModelManager
  ├── discover_models()                              -> dict
  ├── print_model_status(console=None)
  ├── bert_score_f1(prediction, reference)           -> (float | None, dict)
  ├── faithfulness_score(answer, context_text)       -> (float | None, dict)
  └── write_environment_log(results_dir, experiment) -> Path
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Models tracked by this manager
# ---------------------------------------------------------------------------

_BERTSCORE_PRIMARY    = "distilbert-base-uncased"
_BERTSCORE_SECONDARY  = "bert-base-uncased"
_NLI_PRIMARY          = "cross-encoder/nli-deberta-v3-base"
_NLI_SECONDARY        = "microsoft/deberta-v3-base-mnli"
# Full org-qualified name as stored in the HF hub cache
_EMBEDDING_FALLBACK        = "sentence-transformers/all-MiniLM-L6-v2"
# Short name accepted by SentenceTransformer() constructor
_EMBEDDING_FALLBACK_SHORT  = "all-MiniLM-L6-v2"

_ALL_TRACKED_MODELS = [
    _EMBEDDING_FALLBACK,
    _BERTSCORE_PRIMARY,
    _BERTSCORE_SECONDARY,
    _NLI_PRIMARY,
    _NLI_SECONDARY,
]

# ---------------------------------------------------------------------------
# Cache directory discovery helpers
# ---------------------------------------------------------------------------

def _hf_cache_dirs() -> list[Path]:
    """Return candidate HuggingFace hub cache directories."""
    dirs = []
    # Respect HF_HOME / HUGGINGFACE_HUB_CACHE env vars
    hf_home = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    # Standard platform defaults
    home = Path.home()
    dirs.extend([
        home / ".cache" / "huggingface" / "hub",
        home / ".cache" / "huggingface",
    ])
    return [d for d in dirs if d.exists()]


def _st_cache_dirs() -> list[Path]:
    """Return candidate SentenceTransformers cache directories."""
    dirs = []
    st_home = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
    if st_home:
        dirs.append(Path(st_home))
    home = Path.home()
    dirs.extend([
        home / ".cache" / "torch" / "sentence_transformers",
        home / "AppData" / "Local" / "torch" / "sentence_transformers",  # Windows
    ])
    return [d for d in dirs if d.exists()]


def _model_in_hf_cache(model_name: str) -> bool:
    """Check if a model is stored in the HuggingFace hub cache."""
    # HF hub cache structure: models--<org>--<name>/snapshots/...
    safe_name = model_name.replace("/", "--")
    # Also check basename only (e.g. 'all-MiniLM-L6-v2' -> any dir ending with '--all-MiniLM-L6-v2')
    basename = model_name.split("/")[-1].replace("/", "--")
    for cache_dir in _hf_cache_dirs():
        # Exact match: models--org--name
        candidate = cache_dir / f"models--{safe_name}"
        if candidate.exists():
            snapshots = candidate / "snapshots"
            if snapshots.exists() and any(snapshots.iterdir()):
                return True
        # Basename fallback: any models--*--<basename> directory
        if basename != safe_name:
            for entry in cache_dir.iterdir():
                if entry.is_dir() and entry.name.endswith(f"--{basename}"):
                    snapshots = entry / "snapshots"
                    if snapshots.exists() and any(snapshots.iterdir()):
                        return True
    return False


def _model_in_st_cache(model_name: str) -> bool:
    """Check if a model is stored in the SentenceTransformers cache."""
    # ST cache structure: <cache_dir>/<model_name_with_slashes_as_underscores_or_subdirs>
    # Both full name and just the basename are valid locations
    for cache_dir in _st_cache_dirs():
        # Direct subdirectory match
        for variant in [model_name, model_name.split("/")[-1]]:
            if (cache_dir / variant).exists():
                return True
    return False


def _is_model_available(model_name: str) -> bool:
    """Return True if the model is found in any local cache."""
    return _model_in_hf_cache(model_name) or _model_in_st_cache(model_name)


# ---------------------------------------------------------------------------
# EvalModelManager
# ---------------------------------------------------------------------------

class EvalModelManager:
    """
    Offline-safe evaluation model manager for SecureDocAI.

    Instantiate once before starting bulk evaluation, then reuse for all
    metric computations. The manager caches the SentenceTransformer embedding
    model after first use to avoid repeated loading.

    Usage
    -----
    manager = EvalModelManager()
    manager.print_model_status()

    score, meta = manager.bert_score_f1(prediction, reference)
    score, meta = manager.faithfulness_score(answer, context_text)

    manager.write_environment_log(results_dir, experiment_name)
    """

    def __init__(self) -> None:
        self._availability: dict[str, bool] = {}
        self._embedding_model = None        # Lazy-loaded SentenceTransformer
        self._bert_method_used: str = ""    # Tracks which method succeeded
        self._faith_method_used: str = ""   # Tracks which method succeeded
        self._bert_attempted: list[str] = []
        self._faith_attempted: list[str] = []

        # Discover available models at construction time
        self._availability = self.discover_models()

    # ------------------------------------------------------------------
    # Model Discovery
    # ------------------------------------------------------------------

    def discover_models(self) -> dict[str, bool]:
        """
        Scan local caches and return availability dict for all tracked models.

        Returns
        -------
        dict mapping model_name -> bool (True = found locally)
        """
        availability: dict[str, bool] = {}
        for model in _ALL_TRACKED_MODELS:
            availability[model] = _is_model_available(model)
        return availability

    def is_available(self, model_name: str) -> bool:
        """Check if a specific model is locally available."""
        return self._availability.get(model_name, False)

    # ------------------------------------------------------------------
    # Console Status Display
    # ------------------------------------------------------------------

    def print_model_status(self, console=None) -> None:
        """
        Print a status table of evaluation model availability to the console.

        Uses Rich markup (green checkmark / red cross) when a Rich Console is
        provided. Falls back to plain ASCII (v / x) for standard print() to
        avoid encoding issues on Windows consoles.

        Args:
            console: Optional rich.console.Console instance.
                     Falls back to plain print() when None.
        """
        bs_model  = self._resolve_bertscore_model()
        nli_model = self._resolve_faithfulness_model()

        if console is not None:
            console.print()
            console.print("  Evaluation Models (local cache check):")
            console.print("  " + "-" * 46)
            for model in _ALL_TRACKED_MODELS:
                if self._availability.get(model, False):
                    console.print(f"    [green]v[/green]  {model}")
                else:
                    console.print(f"    [red]x[/red]  {model}")
            console.print("  " + "-" * 46)
            console.print(f"  BERTScore will use   : {bs_model}")
            console.print(f"  Faithfulness will use: {nli_model}")
            console.print()
        else:
            lines = [
                "",
                "  Evaluation Models (local cache check):",
                "  " + "-" * 46,
            ]
            for model in _ALL_TRACKED_MODELS:
                mark = "v" if self._availability.get(model, False) else "x"
                lines.append(f"    {mark}  {model}")
            lines.append("  " + "-" * 46)
            lines.append(f"  BERTScore will use   : {bs_model}")
            lines.append(f"  Faithfulness will use: {nli_model}")
            lines.append("")
            for line in lines:
                print(line)

    def _resolve_bertscore_model(self) -> str:
        """Return the model name that will be used for BERTScore."""
        for m in [_BERTSCORE_PRIMARY, _BERTSCORE_SECONDARY]:
            if self._availability.get(m, False):
                return m
        return f"semantic_similarity_fallback ({_EMBEDDING_FALLBACK})"

    def _resolve_faithfulness_model(self) -> str:
        """Return the model name that will be used for Faithfulness."""
        for m in [_NLI_PRIMARY, _NLI_SECONDARY]:
            if self._availability.get(m, False):
                return m
        return f"semantic_similarity_fallback ({_EMBEDDING_FALLBACK})"

    # ------------------------------------------------------------------
    # Shared embedding model (used by all semantic-similarity fallbacks)
    # ------------------------------------------------------------------

    def _get_embedding_model(self):
        """
        Return the project's singleton backend embedder.

        Reuses backend.embeddings.get_embedder() — the same HuggingFaceEmbeddings
        instance already loaded by the SecureDocAI RAG pipeline, guaranteeing:
          - No duplicate model loading
          - Guaranteed cache consistency (same offline-safe load path)
          - Reduced memory usage

        Falls back to a direct SentenceTransformer load if the backend import
        fails (e.g., running evaluation in isolation without the full project).

        Raises RuntimeError if neither path can load the model.
        """
        if self._embedding_model is not None:
            return self._embedding_model

        # ── Primary: reuse the project's backend embedder singleton ──────────
        try:
            from backend.embeddings import get_embedder  # type: ignore
            logger.info(
                "EvalModelManager: reusing backend embedder (%s) for fallback similarity.",
                _EMBEDDING_FALLBACK,
            )
            self._embedding_model = get_embedder()
            return self._embedding_model
        except Exception as e:
            logger.warning(
                "Could not reuse backend embedder (%s). "
                "Falling back to direct SentenceTransformer load.",
                e,
            )

        # ── Secondary: direct SentenceTransformer (evaluation-in-isolation) ──
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            logger.info("Loading embedding fallback model directly: %s", _EMBEDDING_FALLBACK_SHORT)
            self._embedding_model = SentenceTransformer(_EMBEDDING_FALLBACK_SHORT)
            return self._embedding_model
        except ImportError:
            raise RuntimeError(
                "sentence_transformers is not installed. "
                "Install with: pip install sentence-transformers"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load fallback embedding model '{_EMBEDDING_FALLBACK_SHORT}': {e}"
            )

    def _get_text_embeddings(self, texts: list) -> list:
        """
        Embed a list of texts using the project embedder.

        Handles both HuggingFaceEmbeddings (LangChain, used by backend) and
        SentenceTransformer (fallback for isolated evaluation runs).

        Returns a list of float vectors (L2-normalised when possible).
        """
        model = self._get_embedding_model()
        # HuggingFaceEmbeddings (LangChain) exposes embed_documents()
        if hasattr(model, "embed_documents"):
            return model.embed_documents(texts)
        # SentenceTransformer (fallback) exposes encode()
        import numpy as np  # type: ignore
        vecs = model.encode(texts, normalize_embeddings=True)
        return [list(v) for v in vecs]

    def _cosine_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between two texts using the project embedder.

        Returns a value in [0, 1] (shifted from the raw [-1, 1] cosine range).
        """
        import numpy as np  # type: ignore

        MAX_CHARS = 512
        embeddings = self._get_text_embeddings([text_a[:MAX_CHARS], text_b[:MAX_CHARS]])
        vec_a = np.array(embeddings[0], dtype=float)
        vec_b = np.array(embeddings[1], dtype=float)
        # Normalise if not already unit vectors (HuggingFaceEmbeddings normalises by default)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a > 1e-10:
            vec_a = vec_a / norm_a
        if norm_b > 1e-10:
            vec_b = vec_b / norm_b
        raw_sim = float(np.dot(vec_a, vec_b))
        # Cosine similarity in [-1, 1] → shift to [0, 1]
        return round(min(max((raw_sim + 1.0) / 2.0, 0.0), 1.0), 6)

    # ------------------------------------------------------------------
    # BERTScore (with full fallback chain)
    # ------------------------------------------------------------------

    def bert_score_f1(
        self,
        prediction: str,
        reference: str,
    ) -> tuple[Optional[float], dict]:
        """
        Compute BERTScore F1 with offline-safe fallback hierarchy.

        Fallback order:
          1. distilbert-base-uncased  (local HF cache)
          2. bert-base-uncased        (local HF cache)
          3. cosine_similarity(all-MiniLM-L6-v2)

        Parameters
        ----------
        prediction : str
            Model-generated answer.
        reference : str
            Ground-truth answer string.

        Returns
        -------
        (score, metadata)
            score    : float in [0, 1], or None if all inputs empty.
            metadata : dict with keys:
                         metric_type  – "bertscore" or "semantic_similarity_fallback"
                         model_used   – name of the model/method that succeeded
        """
        if not prediction or not reference:
            return None, {"metric_type": "bertscore", "model_used": "none_empty_input"}

        attempted: list[str] = []

        # ── Level 1 & 2: bert_score package (only if model is locally cached) ─
        for model_name in [_BERTSCORE_PRIMARY, _BERTSCORE_SECONDARY]:
            attempted.append(model_name)
            # Skip if model is not in local cache — avoids network hang
            if not self._availability.get(model_name, False):
                logger.debug(
                    "BERTScore: '%s' not in local cache — skipping to avoid network call.",
                    model_name,
                )
                continue
            try:
                from bert_score import score as _bert_score  # type: ignore
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, _, F = _bert_score(
                        [prediction],
                        [reference],
                        lang="en",
                        model_type=model_name,
                        verbose=False,
                        device="cpu",
                    )
                val = round(float(F[0]), 6)
                self._bert_method_used = model_name
                self._bert_attempted   = attempted
                logger.debug("BERTScore computed with model: %s", model_name)
                return val, {
                    "metric_type": "bertscore",
                    "model_used":  model_name,
                }
            except ImportError:
                logger.warning(
                    "bert-score package not installed — BERTScore using "
                    "semantic similarity fallback."
                )
                break  # No point trying the second bert_score model
            except Exception as e:
                logger.warning(
                    "WARNING: BERTScore model '%s' unavailable: %s. "
                    "Trying next model.",
                    model_name, e,
                )
                continue

        # ── Level 3: Semantic similarity fallback ──────────────────────
        logger.warning(
            "WARNING: BERTScore models unavailable. "
            "Falling back to: %s semantic similarity.",
            _EMBEDDING_FALLBACK,
        )
        try:
            score = self._cosine_similarity(prediction, reference)
            self._bert_method_used = "semantic_similarity_fallback"
            self._bert_attempted   = attempted
            return score, {
                "metric_type": "semantic_similarity_fallback",
                "model_used":  _EMBEDDING_FALLBACK,
            }
        except Exception as e:
            logger.error(
                "BERTScore fallback also failed: %s. "
                "Returning None — this should not happen in a configured SecureDocAI installation.",
                e,
            )
            self._bert_method_used = "all_failed"
            return None, {"metric_type": "error", "model_used": "none"}

    # ------------------------------------------------------------------
    # Faithfulness (NLI with full fallback chain)
    # ------------------------------------------------------------------

    def faithfulness_score(
        self,
        answer: str,
        context_text: str,
    ) -> tuple[Optional[float], dict]:
        """
        Compute faithfulness score with offline-safe fallback hierarchy.

        Fallback order:
          1. cross-encoder/nli-deberta-v3-base  (local HF cache)
          2. microsoft/deberta-v3-base-mnli      (local HF cache)
          3. cosine_similarity(all-MiniLM-L6-v2)

        Parameters
        ----------
        answer : str
            Model-generated answer.
        context_text : str
            Combined retrieved context text.

        Returns
        -------
        (score, metadata)
            score    : float in [0, 1], or None if all inputs empty.
            metadata : dict with keys:
                         metric_type  – "nli_entailment" or "semantic_similarity_fallback"
                         model_used   – name of the model/method that succeeded
        """
        if not answer or not context_text.strip():
            return None, {"metric_type": "nli_entailment", "model_used": "none_empty_input"}

        MAX_CHARS = 2000
        answer_trunc  = answer[:MAX_CHARS]
        context_trunc = context_text[:MAX_CHARS]

        attempted: list[str] = []

        # ── Level 1 & 2: CrossEncoder NLI models ──────────────────────
        for model_name in [_NLI_PRIMARY, _NLI_SECONDARY]:
            attempted.append(model_name)
            # Skip if model is not in local cache — avoids network hang (Section 1 fix)
            if not self._availability.get(model_name, False):
                logger.debug(
                    "Faithfulness: '%s' not in local cache — skipping to avoid network call.",
                    model_name,
                )
                continue
            try:
                from sentence_transformers import CrossEncoder  # type: ignore
                import math as _math

                model  = CrossEncoder(model_name, max_length=512)
                scores = model.predict([(context_trunc, answer_trunc)])
                logits = scores[0]
                # Softmax over [contradiction, neutral, entailment]
                # Labels for NLI cross-encoder: 0=contradiction, 1=neutral, 2=entailment
                max_l  = max(logits)
                exps   = [_math.exp(l - max_l) for l in logits]
                s      = sum(exps)
                probs  = [e / s for e in exps]
                # Faithfulness = entailment / (entailment + neutral + contradiction)
                # Since probs already sum to 1.0, probs[2] IS the correct formula.
                # We also store the full distribution for research traceability.
                val = round(float(probs[2]), 6)  # entailment probability

                # Faithfulness label
                if val >= 0.70:
                    label = "Faithful"
                elif val >= 0.40:
                    label = "Partially Faithful"
                else:
                    label = "Hallucinated"

                self._faith_method_used = model_name
                self._faith_attempted   = attempted
                logger.debug("Faithfulness NLI computed with model: %s | score=%.4f | label=%s",
                             model_name, val, label)
                return val, {
                    "metric_type":         "nli_entailment",
                    "model_used":          model_name,
                    "faithfulness_label":  label,
                    "nli_probs": {
                        "contradiction": round(float(probs[0]), 6),
                        "neutral":       round(float(probs[1]), 6),
                        "entailment":    round(float(probs[2]), 6),
                    },
                }
            except ImportError:
                logger.warning(
                    "sentence_transformers not installed — faithfulness using "
                    "semantic similarity fallback."
                )
                break  # No point trying secondary NLI model
            except Exception as e:
                logger.warning(
                    "WARNING: Faithfulness NLI model '%s' failed: %s. "
                    "Trying next model.",
                    model_name, e,
                )
                continue

        # ── Level 3: Calibrated token-overlap fallback (Issue 3 fix) ────────
        # Replaces the previous cosine-similarity fallback which was saturating
        # near 0.97–0.99 for all answers due to the large context window.
        # Token overlap is bounded, interpretable, and gives realistic 0.3–0.8 range.
        logger.warning(
            "WARNING: All faithfulness NLI models unavailable. "
            "Using calibrated token-overlap fallback (not cosine similarity)."
        )
        try:
            import string as _string

            def _tok(text: str) -> set:
                t = text.lower().translate(
                    str.maketrans("", "", _string.punctuation)
                )
                return {w for w in t.split() if len(w) > 1}

            answer_tokens  = _tok(answer)
            context_tokens = _tok(context_text)

            if not answer_tokens:
                score = 0.0
            else:
                overlap = len(answer_tokens & context_tokens)
                score   = round(min(overlap / len(answer_tokens), 1.0), 6)

            if score >= 0.70:
                label = "Faithful"
            elif score >= 0.40:
                label = "Partially Faithful"
            else:
                label = "Hallucinated"

            self._faith_method_used = "token_overlap_fallback"
            self._faith_attempted   = attempted
            return score, {
                "metric_type":        "token_overlap_fallback",
                "model_used":         "token_overlap",
                "faithfulness_label": label,
            }
        except Exception as e:
            logger.error(
                "Faithfulness token-overlap fallback failed: %s. Returning None.", e
            )
            self._faith_method_used = "all_failed"
            return None, {"metric_type": "error", "model_used": "none", "faithfulness_label": "Unknown"}

    # ------------------------------------------------------------------
    # Environment Log
    # ------------------------------------------------------------------

    def write_environment_log(
        self,
        results_dir: Path,
        experiment: str,
    ) -> Path:
        """
        Write evaluation_environment.json to results_dir.

        Records which model or fallback was actually used during evaluation,
        enabling full reproducibility for research publications.

        Parameters
        ----------
        results_dir : Path
            Directory where result files are written (results/).
        experiment : str
            Experiment identifier string (e.g. "E1_testing_questions").

        Returns
        -------
        Path to the written JSON file.
        """
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

        offline_mode = (
            os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1"
            or os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        )

        env_record = {
            "experiment":                    experiment,
            "evaluation_timestamp":          datetime.now(timezone.utc).isoformat(),
            "offline_mode":                  offline_mode,
            # BERTScore provenance
            "bertscore_model":               self._bert_method_used  or self._resolve_bertscore_model(),
            "bertscore_primary_attempted":   self._bert_attempted,
            # Faithfulness provenance
            "faithfulness_model":            self._faith_method_used or self._resolve_faithfulness_model(),
            "faithfulness_primary_attempted": self._faith_attempted,
            # Embedding fallback model (always all-MiniLM-L6-v2)
            "embedding_model":               _EMBEDDING_FALLBACK,
            # Full model availability map
            "model_availability": {
                m: self._availability.get(m, False)
                for m in _ALL_TRACKED_MODELS
            },
        }

        out_path = results_dir / f"{experiment}_evaluation_environment.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(env_record, f, indent=2, ensure_ascii=False)

        logger.info("Wrote evaluation environment log -> %s", out_path)
        return out_path


# ---------------------------------------------------------------------------
# Module-level singleton (used by metrics modules)
# ---------------------------------------------------------------------------

# The singleton is created lazily on first access so that import-time
# overhead (cache scanning) is deferred until evaluation actually starts.
_manager_instance: Optional[EvalModelManager] = None


def get_manager() -> EvalModelManager:
    """
    Return the module-level EvalModelManager singleton.

    Creates the manager on first call (triggers cache discovery).
    Subsequent calls return the cached instance.
    """
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = EvalModelManager()
    return _manager_instance


def reset_manager() -> None:
    """
    Reset the module-level singleton (mainly for testing).
    """
    global _manager_instance
    _manager_instance = None
