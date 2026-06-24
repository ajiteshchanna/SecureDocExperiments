"""
SecureDocAI -- Result Consistency Checker (Section 9)
After evaluation completes, verifies all expected metric fields are present
and within valid ranges. Flags anomalies and produces a diagnostic report.

Public API
----------
validate_results(per_question_results, results_dir, experiment) -> dict

Output file:
    <results_dir>/<experiment>_results_validation.json

Checks performed
----------------
Required fields (per question result):
    Exact Match (EM), Token F1, Latency,
    Sr, Sc, Ss, EBCS (from reliability metrics)

Anomaly detection:
    EBCS > 1.0            -- should never happen after fix; flag if present
    Faithfulness null      -- expected only when answer or context is empty
    Negative metric scores -- indicates computation error
    NaN values             -- JSON-unsafe and indicates numerical instability
    Missing required field  -- result dict is incomplete
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Required metric paths (flattened key -> human label)
# ---------------------------------------------------------------------------

_REQUIRED_METRICS: dict = {
    "answer__exact_match":       "Exact Match (EM)",
    "answer__token_f1__f1":      "Token F1",
    "latency_s":                 "Latency (s)",
    "reliability__sr":           "Sr (Retrieval Relevance)",
    "reliability__sc":           "Sc (Context Coverage)",
    "reliability__ss":           "Ss (Source Consistency)",
    "reliability__ebcs":         "EBCS",
}


# ---------------------------------------------------------------------------
# Flattening helper (reuses same logic as report.py)
# ---------------------------------------------------------------------------

def _flatten(item: dict, prefix: str = "") -> dict:
    """Flatten nested dict with __ separator (matches report.py _flatten_result)."""
    flat: dict = {}
    for k, v in item.items():
        key = f"{prefix}__{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten(v, key))
        elif isinstance(v, list):
            flat[key] = v  # keep lists as-is for presence check
        else:
            flat[key] = v
    return flat


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_results(
    per_question_results: list,
    results_dir,
    experiment: str,
) -> dict:
    """
    Check all per-question results for completeness and anomalies.

    Parameters
    ----------
    per_question_results : list
        List of per-question result dicts as produced by the evaluation runner.
    results_dir : str or Path
        Output directory for the validation report JSON.
    experiment : str
        Experiment identifier (used as filename prefix).

    Returns
    -------
    dict
        Validation summary including:
          experiment                  -- experiment name
          total_questions             -- number of questions evaluated
          questions_with_all_metrics  -- count with no missing required fields
          anomaly_counts              -- per-anomaly counts
          anomaly_details             -- list of {question_index, question, anomalies}
          missing_field_counts        -- per required-field count of missing values
          results_validation_status   -- "passed" | "has_anomalies"
    """
    results_dir = Path(results_dir)
    total = len(per_question_results)

    anomaly_details: list = []
    missing_field_counts: dict = {k: 0 for k in _REQUIRED_METRICS}

    anomaly_counts: dict = {
        "ebcs_exceeds_1":       0,
        "faithfulness_null":    0,
        "negative_score":       0,
        "nan_value":            0,
        "missing_required_field": 0,
    }

    questions_with_all_metrics = 0

    for idx, record in enumerate(per_question_results):
        flat = _flatten(record)
        question_text = str(flat.get("question", ""))[:120]

        item_anomalies: list = []
        has_missing = False

        # -- Required field presence ----------------------------------------
        for key, label in _REQUIRED_METRICS.items():
            val = flat.get(key)
            if val is None:
                missing_field_counts[key] += 1
                has_missing = True
                item_anomalies.append(f"missing_field:{key}")

        # -- NaN detection across all numeric fields -------------------------
        for key, val in flat.items():
            if isinstance(val, float) and math.isnan(val):
                item_anomalies.append(f"nan_value:{key}")
                anomaly_counts["nan_value"] += 1

        # -- EBCS bounds check -----------------------------------------------
        ebcs = flat.get("reliability__ebcs")
        if ebcs is not None and isinstance(ebcs, (int, float)):
            try:
                if float(ebcs) > 1.0 + 1e-9:
                    item_anomalies.append(f"ebcs_exceeds_1:{ebcs:.6f}")
                    anomaly_counts["ebcs_exceeds_1"] += 1
            except (TypeError, ValueError):
                pass

        # -- Faithfulness null check ----------------------------------------
        faith = flat.get("reliability__faithfulness_score")
        if faith is None:
            item_anomalies.append("faithfulness_null")
            anomaly_counts["faithfulness_null"] += 1

        # -- Negative score detection ----------------------------------------
        _SCORE_KEYS = [
            "answer__exact_match",
            "answer__token_f1__f1",
            "answer__bert_score_f1",
            "reliability__sr",
            "reliability__sc",
            "reliability__ss",
            "reliability__ebcs",
            "reliability__faithfulness_score",
        ]
        for key in _SCORE_KEYS:
            val = flat.get(key)
            if val is not None and isinstance(val, (int, float)):
                try:
                    if float(val) < -1e-9:
                        item_anomalies.append(f"negative_score:{key}={val:.6f}")
                        anomaly_counts["negative_score"] += 1
                except (TypeError, ValueError):
                    pass

        if has_missing:
            anomaly_counts["missing_required_field"] += 1

        if item_anomalies:
            anomaly_details.append({
                "question_index": idx,
                "question":       question_text,
                "anomalies":      item_anomalies,
            })
        else:
            questions_with_all_metrics += 1

    has_anomalies = any(v > 0 for v in anomaly_counts.values())
    status = "has_anomalies" if has_anomalies else "passed"

    report = {
        "experiment":                 experiment,
        "total_questions":            total,
        "questions_with_all_metrics": questions_with_all_metrics,
        "anomaly_counts":             anomaly_counts,
        "missing_field_counts":       missing_field_counts,
        "anomaly_details":            anomaly_details[:100],  # cap for readability
        "results_validation_status":  status,
    }

    _write_report(report, results_dir, experiment)
    _log_summary(report)
    return report


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_summary(report: dict) -> None:
    status  = report["results_validation_status"]
    total   = report["total_questions"]
    ac      = report["anomaly_counts"]
    logger.info(
        "Result validation [%s]: %d questions | "
        "EBCS>1=%d | faith_null=%d | negative=%d | nan=%d | missing_field=%d",
        status, total,
        ac["ebcs_exceeds_1"],
        ac["faithfulness_null"],
        ac["negative_score"],
        ac["nan_value"],
        ac["missing_required_field"],
    )
    if status == "has_anomalies":
        logger.warning(
            "Result validation found anomalies. "
            "Check results_validation.json for details."
        )


def _write_report(report: dict, results_dir: Path, experiment: str) -> None:
    """Write <experiment>_results_validation.json to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{experiment}_results_validation.json"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info("Result validation report written -> %s", out_path)
    except OSError as e:
        logger.warning("Could not write result validation report: %s", e)
