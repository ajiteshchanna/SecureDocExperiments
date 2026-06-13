"""
SecureDocAI — Evaluation Report Writer
Writes per-question results and aggregate metrics to JSON, CSV, and XLSX.

Output files (all inside results/):
  <experiment>_results.json    — Full per-question result list
  <experiment>_results.csv     — Flat tabular form (one row per question)
  <experiment>_results.xlsx    — Multi-sheet workbook
  <experiment>_summary.json    — Aggregate + calibration metrics

Excel sheets:
  1. Detailed Results   — per-question full metrics table
  2. Aggregate Metrics  — mean ± std for each numeric metric
  3. Category Metrics   — per domain and per question_type breakdown

Calibration (in summary.json):
  Pearson Correlation (confidence vs Token F1)
  Spearman Correlation
  Brier Score (Token F1 ≥ 0.5 treated as "correct")

Dependencies:
  openpyxl   (required — pip install openpyxl)
  scipy      (optional — graceful fallback for correlations)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import statistics
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─── NUMPY-SAFE JSON ENCODER ─────────────────────────────────────────────────

class _SafeEncoder(json.JSONEncoder):
    """Serialises numpy scalars and Path objects transparently."""
    def default(self, obj):
        try:
            import numpy as np  # type: ignore
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
        except ImportError:
            pass
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


# ─── METRIC FLATTENING ────────────────────────────────────────────────────────

def _flatten_result(item: dict) -> dict:
    """
    Flatten a per-question result dict into a single-level dict
    suitable for CSV / Excel rows.

    Nested dicts (e.g. token_f1) are expanded with __ separators.
    """
    flat: dict[str, Any] = {}

    def _walk(d: dict, prefix: str = ""):
        for k, v in d.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}__{k}"
            if isinstance(v, dict):
                _walk(v, key)
            elif isinstance(v, list):
                flat[key] = json.dumps(v, ensure_ascii=False)
            else:
                flat[key] = v

    _walk(item)
    return flat


# ─── NUMERIC METRIC KEYS ──────────────────────────────────────────────────────

# Keys that hold numeric values we want to aggregate.
# These are the flattened keys expected in each per-question result dict.
_NUMERIC_KEYS = [
    # OCR
    "ocr__cer", "ocr__wer",
    # Retrieval
    "retrieval__precision_at_k", "retrieval__recall_at_k",
    "retrieval__mrr", "retrieval__ndcg_at_k",
    # Answer quality
    "answer__exact_match",
    "answer__token_f1__precision", "answer__token_f1__recall", "answer__token_f1__f1",
    "answer__bert_score_f1", "answer__rouge_l",
    # Reliability
    "reliability__faithfulness_score", "reliability__citation_accuracy",
    "reliability__sr", "reliability__sc", "reliability__ss", "reliability__ebcs",
    # Efficiency
    "latency_s",
]


# ─── AGGREGATE HELPERS ────────────────────────────────────────────────────────

def _safe_mean(values: list) -> Optional[float]:
    nums = [v for v in values if v is not None and isinstance(v, (int, float)) and not math.isnan(v)]
    return round(statistics.mean(nums), 6) if nums else None


def _safe_std(values: list) -> Optional[float]:
    nums = [v for v in values if v is not None and isinstance(v, (int, float)) and not math.isnan(v)]
    if len(nums) < 2:
        return 0.0
    return round(statistics.stdev(nums), 6)


def _aggregate_metrics(flat_results: list[dict]) -> dict:
    """Compute mean and std for every numeric key across all questions."""
    agg: dict[str, dict] = {}
    for key in _NUMERIC_KEYS:
        vals = [r.get(key) for r in flat_results]
        agg[key] = {
            "mean": _safe_mean(vals),
            "std":  _safe_std(vals),
            "n":    sum(1 for v in vals if v is not None),
        }
    return agg


def _category_metrics(flat_results: list[dict]) -> dict:
    """Compute per-domain and per-question_type mean metrics."""
    from collections import defaultdict

    by_domain: dict[str, list] = defaultdict(list)
    by_qtype:  dict[str, list] = defaultdict(list)

    for r in flat_results:
        domain = r.get("domain") or "unknown"
        qtype  = r.get("question_type") or "unknown"
        by_domain[domain].append(r)
        by_qtype[qtype].append(r)

    def _group_agg(groups: dict) -> dict:
        out = {}
        for label, items in groups.items():
            out[label] = {}
            for key in _NUMERIC_KEYS:
                vals = [i.get(key) for i in items]
                m    = _safe_mean(vals)
                if m is not None:
                    out[label][key] = {"mean": m, "n": sum(1 for v in vals if v is not None)}
        return out

    return {
        "by_domain":        _group_agg(by_domain),
        "by_question_type": _group_agg(by_qtype),
    }


# ─── CALIBRATION METRICS ──────────────────────────────────────────────────────

def _calibration_metrics(flat_results: list[dict]) -> dict:
    """
    Pearson r, Spearman r, and Brier Score between EBCS confidence and Token F1.

    Requires scipy for correlation — returns None when unavailable.
    Brier Score is pure Python.
    """
    ebcs_vals = []
    f1_vals   = []

    for r in flat_results:
        ebcs = r.get("reliability__ebcs")
        f1   = r.get("answer__token_f1__f1")
        if ebcs is not None and f1 is not None:
            try:
                ebcs_vals.append(float(ebcs))
                f1_vals.append(float(f1))
            except (TypeError, ValueError):
                pass

    if len(ebcs_vals) < 2:
        return {
            "pearson_r":  None,
            "spearman_r": None,
            "brier_score": None,
            "n_pairs":    len(ebcs_vals),
        }

    # Brier Score: treat Token F1 ≥ 0.5 as "correct" (binary outcome)
    brier_sum = sum((p - (1.0 if y >= 0.5 else 0.0)) ** 2
                    for p, y in zip(ebcs_vals, f1_vals))
    brier = round(brier_sum / len(ebcs_vals), 6)

    # Correlations via scipy
    pearson_r  = None
    spearman_r = None
    try:
        from scipy.stats import pearsonr, spearmanr  # type: ignore
        pr, _ = pearsonr(ebcs_vals, f1_vals)
        sr, _ = spearmanr(ebcs_vals, f1_vals)
        pearson_r  = round(float(pr), 6)
        spearman_r = round(float(sr), 6)
    except ImportError:
        logger.debug("scipy not installed — Pearson/Spearman correlations skipped.")
    except Exception as e:
        logger.debug(f"Calibration correlation failed: {e}")

    return {
        "pearson_r":   pearson_r,
        "spearman_r":  spearman_r,
        "brier_score": brier,
        "n_pairs":     len(ebcs_vals),
    }


# ─── WRITERS ─────────────────────────────────────────────────────────────────

def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=_SafeEncoder)
    logger.debug(f"Wrote JSON → {path}")


def _write_csv(path: Path, flat_results: list[dict]) -> None:
    if not flat_results:
        return
    # Collect all keys across all results (some may be absent in early items)
    all_keys: list[str] = []
    seen: set[str] = set()
    for r in flat_results:
        for k in r:
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for r in flat_results:
            writer.writerow({k: r.get(k, "") for k in all_keys})
    logger.debug(f"Wrote CSV → {path}")


def _write_xlsx(path: Path, flat_results: list[dict], agg: dict, cat: dict) -> None:
    """
    Write a 3-sheet Excel workbook.
    Requires openpyxl — skipped with a warning if unavailable.
    """
    try:
        import openpyxl  # type: ignore
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        logger.warning("openpyxl not installed — XLSX export skipped. Run: pip install openpyxl")
        return

    wb = openpyxl.Workbook()

    # ── Styles ────────────────────────────────────────────────────────────────
    header_font   = Font(bold=True, color="FFFFFF")
    header_fill_1 = PatternFill("solid", fgColor="2E4057")  # Dark blue — Detailed
    header_fill_2 = PatternFill("solid", fgColor="1B998B")  # Teal — Aggregate
    header_fill_3 = PatternFill("solid", fgColor="6B4226")  # Brown — Category
    center_align  = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def _style_header_row(ws, fill):
        for cell in ws[1]:
            cell.font      = header_font
            cell.fill      = fill
            cell.alignment = center_align

    def _autofit(ws, max_width: int = 40):
        for col_idx, col in enumerate(ws.columns, 1):
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 2, max_width)

    # ── Sheet 1: Detailed Results ──────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "Detailed Results"

    if flat_results:
        all_keys: list[str] = []
        seen: set[str] = set()
        for r in flat_results:
            for k in r:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        ws1.append(all_keys)
        _style_header_row(ws1, header_fill_1)
        for r in flat_results:
            ws1.append([r.get(k, "") for k in all_keys])
        _autofit(ws1)

    # ── Sheet 2: Aggregate Metrics ────────────────────────────────────────────
    ws2 = wb.create_sheet("Aggregate Metrics")
    ws2.append(["Metric", "Mean", "Std Dev", "N (non-null)"])
    _style_header_row(ws2, header_fill_2)
    for metric, stats in agg.items():
        ws2.append([metric, stats["mean"], stats["std"], stats["n"]])
    _autofit(ws2)

    # ── Sheet 3: Category Metrics ─────────────────────────────────────────────
    ws3 = wb.create_sheet("Category Metrics")
    row_idx = 1

    for group_name, groups in [
        ("By Domain",        cat.get("by_domain",        {})),
        ("By Question Type", cat.get("by_question_type", {})),
    ]:
        # Section header
        ws3.cell(row=row_idx, column=1, value=group_name).font = Font(bold=True, size=12)
        row_idx += 1

        # Column headers
        if not groups:
            ws3.cell(row=row_idx, column=1, value="(no data)"); row_idx += 1
            continue

        all_metric_keys = sorted({k for g in groups.values() for k in g})
        ws3.append(["Category"] + all_metric_keys)
        for cell in ws3[row_idx]:
            cell.font = header_font
            cell.fill = header_fill_3
        row_idx += 1

        for label, metrics in groups.items():
            row = [label] + [
                metrics.get(k, {}).get("mean") for k in all_metric_keys
            ]
            ws3.append(row)
            row_idx += 1

        row_idx += 1  # Blank row between sections

    _autofit(ws3)

    wb.save(str(path))
    logger.debug(f"Wrote XLSX → {path}")


# ─── PUBLIC API ───────────────────────────────────────────────────────────────

def write_results(
    experiment: str,
    per_question_results: list[dict],
    results_dir: Path,
) -> dict:
    """
    Write all output files and return the summary dict.

    Args:
        experiment:             Experiment name used as file prefix.
        per_question_results:   List of per-question result dicts as produced
                                by the runner (already contain all metric sub-dicts).
        results_dir:            Path to the results/ directory (created if absent).

    Returns:
        Summary dict (same as written to <experiment>_summary.json).
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    prefix = results_dir / experiment

    # 1. Full JSON results
    _write_json(prefix.with_name(f"{experiment}_results.json"), per_question_results)

    # 2. Flatten for tabular outputs
    flat_results = [_flatten_result(r) for r in per_question_results]

    # 3. CSV
    _write_csv(prefix.with_name(f"{experiment}_results.csv"), flat_results)

    # 4. Aggregate and category metrics
    agg = _aggregate_metrics(flat_results)
    cat = _category_metrics(flat_results)
    cal = _calibration_metrics(flat_results)

    # 5. XLSX
    _write_xlsx(prefix.with_name(f"{experiment}_results.xlsx"), flat_results, agg, cat)

    # 6. Summary JSON
    summary = {
        "experiment":        experiment,
        "total_questions":   len(per_question_results),
        "aggregate_metrics": agg,
        "category_metrics":  cat,
        "calibration":       cal,
    }
    _write_json(prefix.with_name(f"{experiment}_summary.json"), summary)

    return summary
