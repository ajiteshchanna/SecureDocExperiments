"""
SecureDocAI -- Benchmark Schema Validator (Section 8)
Validates a benchmark JSON file before evaluation to catch annotation gaps
that would cause metric failures, saving wasted experiment time.

Public API
----------
validate_benchmark(benchmark_path, results_dir=None) -> dict

Output file (when results_dir is provided):
    <results_dir>/<stem>_benchmark_validation.json

Validation checks
-----------------
Required fields (per item):
    question           (or Question)
    ground_truth_answer (or ground_truth / Ground_Truth_Answer)
    question_type      (or Question_Type)
    document_id        (or Document_ID)

Optional field coverage (impacts metric availability):
    supporting_chunks    required for Precision@K / Recall@K / MRR / nDCG
    gold_citations       required for citation accuracy
    ocr_reference_text   required for CER / WER
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Field alias maps (mirrors runner.py field-mapping helpers)
# ---------------------------------------------------------------------------

_REQUIRED_FIELD_ALIASES: dict = {
    "question": ["question", "Question"],
    "ground_truth_answer": [
        "ground_truth_answer",
        "ground_truth",
        "Ground_Truth_Answer",
        "GroundTruthAnswer",
    ],
    "question_type": ["question_type", "Question_Type", "QuestionType"],
    "document_id":   ["document_id",   "Document_ID",   "DocumentID"],
}

_OPTIONAL_FIELDS: list = [
    "supporting_chunks",
    "gold_citations",
    "ocr_reference_text",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _has_field(item: dict, aliases: list) -> bool:
    """Return True if any alias is present and non-empty in the item."""
    for alias in aliases:
        val = item.get(alias)
        if val is not None and str(val).strip():
            return True
    # Case-insensitive fallback
    lower_map = {k.lower(): v for k, v in item.items()}
    for alias in aliases:
        val = lower_map.get(alias.lower())
        if val is not None and str(val).strip():
            return True
    return False


def _has_optional_field(item: dict, field: str) -> bool:
    """Return True if the optional field exists and is non-empty."""
    val = item.get(field)
    if val is None:
        return False
    if isinstance(val, list):
        return len(val) > 0
    return bool(str(val).strip())


def _load_items(path: Path) -> list:
    """Load and flatten the benchmark JSON to a list of items."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        items: list = []
        for v in raw.values():
            if isinstance(v, list):
                items.extend(v)
            elif isinstance(v, dict):
                items.append(v)
        return items
    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_benchmark(
    benchmark_path,
    results_dir: Optional[Path] = None,
) -> dict:
    """
    Validate a benchmark JSON file and produce an annotation coverage report.

    Parameters
    ----------
    benchmark_path : str or Path
        Path to the benchmark JSON file.
    results_dir : Path, optional
        When provided, writes ``<stem>_benchmark_validation.json`` to this
        directory so it persists alongside the evaluation results.

    Returns
    -------
    dict
        Report containing:
          benchmark_file             -- filename
          total_items                -- total questions found
          valid_items                -- items with all required fields
          invalid_items              -- count of items with missing required fields
          missing_required_fields    -- per-field missing counts
          optional_field_coverage    -- per-optional-field present/missing/pct
          invalid_item_details       -- list of {index, missing_required} (capped 50)
          metric_impact_summary      -- number of questions at risk per metric group
    """
    benchmark_path = Path(benchmark_path)

    # -- Load ---------------------------------------------------------------
    try:
        all_items = _load_items(benchmark_path)
    except FileNotFoundError:
        report = {
            "error":         f"File not found: {benchmark_path}",
            "benchmark_file": benchmark_path.name,
            "total_items":   0,
            "valid_items":   0,
            "invalid_items": 0,
        }
        _write_report(report, results_dir, benchmark_path.stem)
        return report
    except json.JSONDecodeError as e:
        report = {
            "error":         f"JSON parse error: {e}",
            "benchmark_file": benchmark_path.name,
            "total_items":   0,
            "valid_items":   0,
            "invalid_items": 0,
        }
        _write_report(report, results_dir, benchmark_path.stem)
        return report

    total = len(all_items)

    # -- Required field validation ------------------------------------------
    missing_required: dict = {k: 0 for k in _REQUIRED_FIELD_ALIASES}
    invalid_item_details: list = []

    for idx, item in enumerate(all_items):
        if not isinstance(item, dict):
            invalid_item_details.append(
                {"index": idx, "missing_required": ["<item is not a dict>"]}
            )
            continue
        item_missing = []
        for field, aliases in _REQUIRED_FIELD_ALIASES.items():
            if not _has_field(item, aliases):
                missing_required[field] += 1
                item_missing.append(field)
        if item_missing:
            invalid_item_details.append(
                {"index": idx, "missing_required": item_missing}
            )

    valid_items = total - len(invalid_item_details)

    # -- Optional field coverage --------------------------------------------
    optional_coverage: dict = {}
    for field in _OPTIONAL_FIELDS:
        present_count = sum(
            1 for item in all_items
            if isinstance(item, dict) and _has_optional_field(item, field)
        )
        missing_count = total - present_count
        coverage_pct  = round(present_count / total * 100, 2) if total else 0.0
        optional_coverage[field] = {
            "present":       present_count,
            "missing":       missing_count,
            "missing_count": missing_count,
            "coverage_pct":  coverage_pct,
        }

    # -- Metric impact summary ----------------------------------------------
    metric_impact = {
        "retrieval_metrics_at_risk": (
            optional_coverage["supporting_chunks"]["missing_count"]
        ),
        "citation_metrics_at_risk": (
            optional_coverage["gold_citations"]["missing_count"]
        ),
        "ocr_metrics_at_risk": (
            optional_coverage["ocr_reference_text"]["missing_count"]
        ),
    }

    # -- Final report -------------------------------------------------------
    report = {
        "benchmark_file":          benchmark_path.name,
        "total_items":             total,
        "valid_items":             valid_items,
        "invalid_items":           len(invalid_item_details),
        "missing_required_fields": missing_required,
        "optional_field_coverage": optional_coverage,
        "invalid_item_details":    invalid_item_details[:50],   # cap for readability
        "metric_impact_summary":   metric_impact,
    }

    _log_summary(report)
    _write_report(report, results_dir, benchmark_path.stem)
    return report


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_summary(report: dict) -> None:
    total   = report["total_items"]
    invalid = report["invalid_items"]
    cov     = report.get("optional_field_coverage", {})
    logger.info(
        "Benchmark validation: %d total items, %d invalid, "
        "%d missing supporting_chunks, %d missing gold_citations, "
        "%d missing ocr_reference_text.",
        total,
        invalid,
        cov.get("supporting_chunks",  {}).get("missing_count", 0),
        cov.get("gold_citations",     {}).get("missing_count", 0),
        cov.get("ocr_reference_text", {}).get("missing_count", 0),
    )


def _write_report(
    report: dict,
    results_dir: Optional[Path],
    stem: str,
) -> None:
    """Write <stem>_benchmark_validation.json to results_dir if provided."""
    if results_dir is None:
        return
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{stem}_benchmark_validation.json"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("Benchmark validation report written -> %s", out_path)
    except OSError as e:
        logger.warning("Could not write benchmark validation report: %s", e)
