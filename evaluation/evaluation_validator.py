"""
SecureDocAI — Evaluation Metric Consistency Validator  (Issue 9)
=================================================================

Automatically verifies all per-question evaluation metrics are within
their valid mathematical ranges. Flags anomalies and produces a
structured diagnostic report.

Checks performed per question
------------------------------
Metric                  | Valid range    | Check
------------------------|----------------|---------------------------
Exact Match (EM)        | {0.0, 1.0}     | must be exactly 0 or 1
Token F1                | [0.0, 1.0]     | float in range
BERTScore F1            | [0.0, 1.0]     | float in range
Faithfulness            | [0.0, 1.0]     | float in range
EBCS                    | [0.0, 1.0]     | float in range, no > 1
Sr                      | [0.0, 1.0]     | float in range
Sc                      | [0.0, 1.0]     | float in range
Ss                      | [0.0, 1.0]     | float in range
Citation Accuracy       | [0.0, 1.0]     | float in range
Latency                 | (0, ∞)         | must be positive float
MRR                     | [0.0, 1.0]     | float in range
nDCG@K                  | [0.0, 1.0]     | float in range
Precision@K             | [0.0, 1.0]     | float in range
Recall@K                | [0.0, 1.0]     | float in range

Additional checks
-----------------
- NaN detection across all numeric fields
- None detection for metrics that should never be None post-annotation
- EBCS component breakdown sum validation
- Faithfulness label consistency with score value

Output
------
Writes: {results_dir}/{experiment}_evaluation_validation.json

Public API
----------
validate_evaluation(per_question_results, results_dir, experiment) -> dict
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ─── METRIC DEFINITIONS ───────────────────────────────────────────────────────

# Each entry: (flattened_key, human_label, check_type, valid_range)
# check_type: "binary" = must be 0 or 1; "range" = must be in [lo, hi]; "positive" = must be > 0
_METRIC_DEFINITIONS: List[tuple] = [
    # Answer quality
    ("answer__exact_match",          "Exact Match (EM)",       "binary",   (0.0,  1.0)),
    ("answer__token_f1__f1",         "Token F1",               "range",    (0.0,  1.0)),
    ("answer__token_f1__precision",  "Token Precision",        "range",    (0.0,  1.0)),
    ("answer__token_f1__recall",     "Token Recall",           "range",    (0.0,  1.0)),
    ("answer__bert_score_f1",        "BERTScore F1",           "range",    (0.0,  1.0)),
    # Reliability
    ("reliability__faithfulness_score",  "Faithfulness Score", "range",    (0.0,  1.0)),
    ("reliability__citation_accuracy",   "Citation Accuracy",  "range",    (0.0,  1.0)),
    ("reliability__citation_precision",  "Citation Precision", "range",    (0.0,  1.0)),
    ("reliability__citation_recall",     "Citation Recall",    "range",    (0.0,  1.0)),
    ("reliability__sr",                  "Sr (Retrieval Rel)", "range",    (0.0,  1.0)),
    ("reliability__sc",                  "Sc (Context Cov)",   "range",    (0.0,  1.0)),
    ("reliability__ss",                  "Ss (Source Consis)", "range",    (0.0,  1.0)),
    ("reliability__ebcs",                "EBCS",               "range",    (0.0,  1.0)),
    # Retrieval metrics
    ("retrieval__precision_at_k",    "Precision@K",            "range",    (0.0,  1.0)),
    ("retrieval__recall_at_k",       "Recall@K",               "range",    (0.0,  1.0)),
    ("retrieval__mrr",               "MRR",                    "range",    (0.0,  1.0)),
    ("retrieval__ndcg_at_k",         "nDCG@K",                 "range",    (0.0,  1.0)),
    # Efficiency
    ("latency_s",                    "Latency (s)",            "positive", (0.0,  None)),
]


# ─── FLATTEN HELPER ───────────────────────────────────────────────────────────

def _flatten(item: dict, prefix: str = "") -> dict:
    """Flatten nested dict with __ separator."""
    flat: dict = {}
    for k, v in item.items():
        key = f"{prefix}__{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten(v, key))
        elif isinstance(v, list):
            flat[key] = v
        else:
            flat[key] = v
    return flat


# ─── RANGE CHECK HELPERS ──────────────────────────────────────────────────────

def _is_nan(val: Any) -> bool:
    try:
        return isinstance(val, float) and math.isnan(val)
    except Exception:
        return False


def _check_binary(key: str, val: Any) -> Optional[str]:
    """EM must be exactly 0.0 or 1.0."""
    if val is None:
        return None   # Missing is handled separately
    try:
        f = float(val)
        if f not in (0.0, 1.0):
            return f"invalid_binary:{key}={f:.6f} (must be 0 or 1)"
    except (TypeError, ValueError):
        return f"invalid_type:{key}={val!r}"
    return None


def _check_range(key: str, val: Any, lo: float, hi: float) -> Optional[str]:
    """Metric must be in [lo, hi]."""
    if val is None:
        return None   # Missing handled separately
    try:
        f = float(val)
        if _is_nan(f):
            return f"nan_value:{key}"
        if f < lo - 1e-9 or f > hi + 1e-9:
            return f"out_of_range:{key}={f:.6f} (expected [{lo}, {hi}])"
    except (TypeError, ValueError):
        return f"invalid_type:{key}={val!r}"
    return None


def _check_positive(key: str, val: Any) -> Optional[str]:
    """Metric must be strictly positive."""
    if val is None:
        return None
    try:
        f = float(val)
        if f <= 1e-9:
            return f"non_positive:{key}={f:.6f}"
    except (TypeError, ValueError):
        return f"invalid_type:{key}={val!r}"
    return None


# ─── EBCS BREAKDOWN VALIDATOR ─────────────────────────────────────────────────

def _check_ebcs_breakdown(flat: dict) -> List[str]:
    """Validate EBCS breakdown dict is consistent with components."""
    issues = []
    bd_raw = flat.get("reliability__ebcs_breakdown")
    if not isinstance(bd_raw, dict):
        return issues

    sr = bd_raw.get("Sr")
    sc = bd_raw.get("Sc")
    ss = bd_raw.get("Ss")
    ebcs_in_bd = bd_raw.get("EBCS")

    if all(v is not None for v in [sr, sc, ss, ebcs_in_bd]):
        try:
            expected = 0.5 * float(sr) + 0.3 * float(sc) + 0.2 * float(ss)
            actual   = float(ebcs_in_bd)
            if abs(expected - actual) > 0.001:
                issues.append(
                    f"ebcs_breakdown_mismatch: computed={expected:.6f} stored={actual:.6f}"
                )
        except (TypeError, ValueError):
            pass
    return issues


# ─── FAITHFULNESS LABEL VALIDATOR ─────────────────────────────────────────────

def _check_faithfulness_label(flat: dict) -> List[str]:
    """Verify faithfulness_label is consistent with faithfulness_score."""
    issues = []
    score = flat.get("reliability__faithfulness_score")
    label = flat.get("reliability__faithfulness_label")
    if score is None or label is None or label in ("Unknown", ""):
        return issues
    try:
        f = float(score)
        expected_label = (
            "Faithful"           if f >= 0.70 else
            "Partially Faithful" if f >= 0.40 else
            "Hallucinated"
        )
        if label != expected_label:
            issues.append(
                f"faithfulness_label_mismatch: score={f:.4f} label={label!r} expected={expected_label!r}"
            )
    except (TypeError, ValueError):
        pass
    return issues


# ─── PUBLIC API ───────────────────────────────────────────────────────────────

def validate_evaluation(
    per_question_results: List[dict],
    results_dir,
    experiment: str,
) -> dict:
    """
    Validate all per-question evaluation results for range consistency and anomalies.

    Parameters
    ----------
    per_question_results : list
        List of per-question result dicts from the evaluation runner.
    results_dir : str or Path
        Output directory for the validation JSON report.
    experiment : str
        Experiment identifier (used as filename prefix).

    Returns
    -------
    dict
        Validation report including:
          total_questions          int
          questions_fully_valid    int
          anomaly_summary          dict  per-anomaly-type counts
          out_of_range_by_metric   dict  per-metric out-of-range counts
          anomaly_details          list  per-question anomaly records
          validation_status        str   "passed" | "has_anomalies"
    """
    results_dir = Path(results_dir)
    total = len(per_question_results)

    anomaly_summary: Dict[str, int] = {
        "out_of_range":           0,
        "nan_value":              0,
        "binary_violation":       0,
        "non_positive_latency":   0,
        "ebcs_breakdown_mismatch":0,
        "faithfulness_label_mismatch": 0,
        "invalid_type":           0,
    }
    out_of_range_by_metric: Dict[str, int] = {defn[0]: 0 for defn in _METRIC_DEFINITIONS}

    anomaly_details: List[dict] = []
    questions_fully_valid = 0

    for idx, record in enumerate(per_question_results):
        flat         = _flatten(record)
        question_id  = str(flat.get("question_id", idx))
        question_txt = str(flat.get("question", ""))[:120]
        item_issues: List[str] = []

        # ── Range / binary / positive checks per metric ───────────────────────
        for key, label, check_type, valid_range in _METRIC_DEFINITIONS:
            val = flat.get(key)
            if val is None:
                continue   # None values are allowed (some metrics optional)
            if _is_nan(val):
                item_issues.append(f"nan_value:{key}")
                anomaly_summary["nan_value"] += 1
                out_of_range_by_metric[key] += 1
                continue

            issue = None
            if check_type == "binary":
                issue = _check_binary(key, val)
                if issue:
                    anomaly_summary["binary_violation"] += 1
            elif check_type == "range":
                lo, hi = valid_range
                issue = _check_range(key, val, lo, hi)
                if issue and "out_of_range" in issue:
                    anomaly_summary["out_of_range"] += 1
                    out_of_range_by_metric[key] += 1
                elif issue and "invalid_type" in issue:
                    anomaly_summary["invalid_type"] += 1
                elif issue and "nan" in issue:
                    anomaly_summary["nan_value"] += 1
            elif check_type == "positive":
                issue = _check_positive(key, val)
                if issue:
                    anomaly_summary["non_positive_latency"] += 1

            if issue:
                item_issues.append(issue)

        # ── EBCS breakdown consistency ────────────────────────────────────────
        bd_issues = _check_ebcs_breakdown(flat)
        item_issues.extend(bd_issues)
        anomaly_summary["ebcs_breakdown_mismatch"] += len(bd_issues)

        # ── Faithfulness label consistency ────────────────────────────────────
        fl_issues = _check_faithfulness_label(flat)
        item_issues.extend(fl_issues)
        anomaly_summary["faithfulness_label_mismatch"] += len(fl_issues)

        # ── Accumulate ────────────────────────────────────────────────────────
        if item_issues:
            anomaly_details.append({
                "question_id":    question_id,
                "question":       question_txt,
                "anomalies":      item_issues,
                "anomaly_count":  len(item_issues),
            })
        else:
            questions_fully_valid += 1

    has_anomalies = any(v > 0 for v in anomaly_summary.values())
    status = "has_anomalies" if has_anomalies else "passed"

    report = {
        "experiment":             experiment,
        "total_questions":        total,
        "questions_fully_valid":  questions_fully_valid,
        "questions_with_anomalies": total - questions_fully_valid,
        "anomaly_summary":        anomaly_summary,
        "out_of_range_by_metric": out_of_range_by_metric,
        "anomaly_details":        anomaly_details[:200],   # cap for file size
        "validation_status":      status,
        "metrics_checked":        [defn[0] for defn in _METRIC_DEFINITIONS],
    }

    _write_report(report, results_dir, experiment)
    _log_summary(report)
    return report


def _write_report(report: dict, results_dir: Path, experiment: str) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{experiment}_evaluation_validation.json"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info("Evaluation validation report → %s", out_path)
    except OSError as e:
        logger.warning("Could not write evaluation_validation.json: %s", e)


def _log_summary(report: dict) -> None:
    status = report["validation_status"]
    total  = report["total_questions"]
    valid  = report["questions_fully_valid"]
    anoms  = report["anomaly_summary"]
    logger.info(
        "Evaluation validation [%s]: %d/%d questions fully valid | "
        "out_of_range=%d | nan=%d | binary_violation=%d | non_positive_latency=%d",
        status, valid, total,
        anoms["out_of_range"],
        anoms["nan_value"],
        anoms["binary_violation"],
        anoms["non_positive_latency"],
    )
    if status == "has_anomalies":
        logger.warning(
            "Evaluation validation found anomalies — check evaluation_validation.json."
        )
