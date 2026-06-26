"""
SecureDocAI -- Evaluation Report Writer (v2 -- Publication-Ready)
Writes per-question results and aggregate metrics to multiple output files.

Output files (all inside results/):
  <experiment>_results.json           -- Full per-question result list
  <experiment>_results.csv            -- Flat tabular form (one row per question)
  <experiment>_results.xlsx           -- Multi-sheet workbook
  <experiment>_summary.json           -- Aggregate + calibration metrics
  <experiment>_summary_metrics.json   -- Dataset-level metrics (Pearson/Spearman/Brier)
  <experiment>_experiment_report.json -- Aggregate experiment statistics
  <experiment>_evaluation_environment.json -- Offline mode + model provenance log

Excel sheets:
  1. Detailed Results   -- per-question full metrics table
  2. Aggregate Metrics  -- mean +/- std for each numeric metric
  3. Category Metrics   -- per domain and per question_type breakdown

Dataset-Level Metrics (summary_metrics.json):
  Pearson Correlation  (EBCS vs Token F1)
  Spearman Correlation (EBCS vs Token F1)
  Brier Score          (EBCS as probability, Token F1 >= 0.5 as outcome)
  Wilcoxon Signed-Rank -- utility function for cross-experiment comparison

Dependencies:
  openpyxl   (required -- pip install openpyxl)
  scipy      (optional -- graceful fallback for correlations / Wilcoxon)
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


# ============================================================
# NUMPY-SAFE JSON ENCODER
# ============================================================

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


# ============================================================
# METRIC FLATTENING
# ============================================================

def _flatten_result(item: dict) -> dict:
    """
    Flatten a per-question result dict into a single-level dict
    suitable for CSV / Excel rows.

    Nested dicts (e.g. token_f1) are expanded with __ separators.
    """
    flat: dict = {}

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


# ============================================================
# NUMERIC METRIC KEYS
# ============================================================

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

# Provenance / method string keys — tracked for null-rate reporting only
# (not included in numeric aggregation since they are strings)
_METHOD_KEYS = [
    "answer__bert_score_method",
    "reliability__faithfulness_method",
    "reliability__sc_method",
]

# Status / diagnostic string keys added by the upgraded metric modules
_STATUS_KEYS = [
    "retrieval__retrieval_metric_status",
    "reliability__citation_status",
    "reliability__ebcs_validation_status",
    "ocr__ocr_metric_status",
]


# ============================================================
# AGGREGATE HELPERS
# ============================================================

def _safe_mean(values: list) -> Optional[float]:
    nums = [v for v in values if v is not None and isinstance(v, (int, float)) and not math.isnan(v)]
    return round(statistics.mean(nums), 6) if nums else None


def _safe_std(values: list) -> Optional[float]:
    nums = [v for v in values if v is not None and isinstance(v, (int, float)) and not math.isnan(v)]
    if len(nums) < 2:
        return 0.0
    return round(statistics.stdev(nums), 6)


def _aggregate_metrics(flat_results: list) -> dict:
    """Compute mean and std for every numeric key across all questions."""
    agg: dict = {}
    for key in _NUMERIC_KEYS:
        vals = [r.get(key) for r in flat_results]
        agg[key] = {
            "mean": _safe_mean(vals),
            "std":  _safe_std(vals),
            "n":    sum(1 for v in vals if v is not None),
        }
    return agg


def _category_metrics(flat_results: list) -> dict:
    """Compute per-domain and per-question_type mean metrics."""
    from collections import defaultdict

    by_domain: dict = defaultdict(list)
    by_qtype:  dict = defaultdict(list)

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


# ============================================================
# DATASET-LEVEL METRICS
# ============================================================

def _calibration_metrics(flat_results: list) -> dict:
    """
    Pearson r, Spearman r, and Brier Score between EBCS confidence and Token F1.

    Requires scipy for correlation -- returns None when unavailable.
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
            "pearson_r":   None,
            "spearman_r":  None,
            "brier_score": None,
            "n_pairs":     len(ebcs_vals),
        }

    # Brier Score: EBCS as probability, Token F1 >= 0.5 as "correct"
    brier_sum = sum(
        (p - (1.0 if y >= 0.5 else 0.0)) ** 2
        for p, y in zip(ebcs_vals, f1_vals)
    )
    brier = round(brier_sum / len(ebcs_vals), 6)

    pearson_r  = None
    spearman_r = None
    try:
        from scipy.stats import pearsonr, spearmanr  # type: ignore
        pr, _ = pearsonr(ebcs_vals, f1_vals)
        sr, _ = spearmanr(ebcs_vals, f1_vals)
        pearson_r  = round(float(pr), 6)
        spearman_r = round(float(sr), 6)
    except ImportError:
        logger.debug("scipy not installed -- Pearson/Spearman correlations skipped.")
    except Exception as e:
        logger.debug("Calibration correlation failed: %s", e)

    return {
        "pearson_r":   pearson_r,
        "spearman_r":  spearman_r,
        "brier_score": brier,
        "n_pairs":     len(ebcs_vals),
    }


def compute_dataset_metrics(flat_results: list) -> dict:
    """
    Compute all dataset-level statistics for summary_metrics.json.

    Includes:
      - Pearson correlation (EBCS vs Token F1)
      - Spearman correlation
      - Brier Score
      - Aggregate means for primary metrics
    """
    cal = _calibration_metrics(flat_results)

    # Aggregate means for primary headline metrics
    primary_keys = [
        "answer__exact_match",
        "answer__token_f1__f1",
        "answer__bert_score_f1",
        "answer__rouge_l",
        "reliability__faithfulness_score",
        "reliability__citation_accuracy",
        "reliability__sr",
        "reliability__sc",
        "reliability__ss",
        "reliability__ebcs",
        "retrieval__precision_at_k",
        "retrieval__recall_at_k",
        "retrieval__mrr",
        "retrieval__ndcg_at_k",
        "ocr__cer",
        "ocr__wer",
        "latency_s",
    ]
    means = {}
    for key in primary_keys:
        vals = [r.get(key) for r in flat_results]
        m = _safe_mean(vals)
        n = sum(1 for v in vals if v is not None)
        if n > 0:
            means[key] = {"mean": m, "n": n, "std": _safe_std(vals)}

    return {
        "pearson_correlation":  cal["pearson_r"],
        "spearman_correlation": cal["spearman_r"],
        "brier_score":          cal["brier_score"],
        "n_calibration_pairs":  cal["n_pairs"],
        "metric_summary":       means,
    }


def wilcoxon_test(results_a: list, results_b: list, metric_key: str = "answer__token_f1__f1") -> dict:
    """
    Wilcoxon Signed-Rank Test for comparing two experiments on matched questions.

    Used for cross-experiment comparison (E1 vs E2, E2 vs E3, etc.).

    Args:
        results_a:  Flat per-question results from experiment A.
        results_b:  Flat per-question results from experiment B.
        metric_key: The flattened metric key to compare (default: Token F1).

    Returns:
        Dict with keys: statistic, p_value, effect_size (r = Z / sqrt(N)),
        n_pairs, metric_key.
        All numeric values are None when scipy is unavailable or inputs insufficient.
    """
    a_vals = []
    b_vals = []

    min_len = min(len(results_a), len(results_b))
    for i in range(min_len):
        va = results_a[i].get(metric_key)
        vb = results_b[i].get(metric_key)
        if va is not None and vb is not None:
            try:
                a_vals.append(float(va))
                b_vals.append(float(vb))
            except (TypeError, ValueError):
                pass

    if len(a_vals) < 5:
        return {
            "statistic":  None,
            "p_value":    None,
            "effect_size": None,
            "n_pairs":    len(a_vals),
            "metric_key": metric_key,
            "note":       "Insufficient paired samples (< 5).",
        }

    try:
        from scipy.stats import wilcoxon  # type: ignore
        stat, pval = wilcoxon(a_vals, b_vals)
        n = len(a_vals)
        # Effect size r = Z / sqrt(N); approximate Z from chi-squared
        import math as _math
        # Rank-biserial correlation as effect size
        # r = 1 - (2 * stat) / (n * (n + 1) / 2)  [for one-sample]
        # For two-sample matched, use Z approximation
        z_approx = None
        try:
            from scipy.stats import norm as _norm  # type: ignore
            z_approx = _norm.ppf(1 - pval / 2)  # two-tailed
        except Exception:
            pass
        effect_size = round(z_approx / _math.sqrt(n), 6) if z_approx and n > 0 else None

        return {
            "statistic":   round(float(stat), 6),
            "p_value":     round(float(pval), 8),
            "effect_size": effect_size,
            "n_pairs":     n,
            "metric_key":  metric_key,
        }
    except ImportError:
        return {
            "statistic":   None,
            "p_value":     None,
            "effect_size": None,
            "n_pairs":     len(a_vals),
            "metric_key":  metric_key,
            "note":        "scipy not installed -- Wilcoxon test skipped.",
        }
    except Exception as e:
        return {
            "statistic":   None,
            "p_value":     None,
            "effect_size": None,
            "n_pairs":     len(a_vals),
            "metric_key":  metric_key,
            "note":        str(e),
        }


# ============================================================
# WRITERS
# ============================================================

def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=_SafeEncoder)
    logger.debug("Wrote JSON -> %s", path)


def _write_csv(path: Path, flat_results: list) -> None:
    if not flat_results:
        return
    all_keys: list = []
    seen: set = set()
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
    logger.debug("Wrote CSV -> %s", path)


def _write_xlsx(path: Path, flat_results: list, agg: dict, cat: dict) -> None:
    """
    Write a 3-sheet Excel workbook.
    Requires openpyxl -- skipped with a warning if unavailable.
    """
    try:
        import openpyxl  # type: ignore
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        logger.warning("openpyxl not installed -- XLSX export skipped. Run: pip install openpyxl")
        return

    wb = openpyxl.Workbook()

    header_font   = Font(bold=True, color="FFFFFF")
    header_fill_1 = PatternFill("solid", fgColor="2E4057")
    header_fill_2 = PatternFill("solid", fgColor="1B998B")
    header_fill_3 = PatternFill("solid", fgColor="6B4226")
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

    # Sheet 1: Detailed Results
    ws1 = wb.active
    ws1.title = "Detailed Results"
    if flat_results:
        all_keys: list = []
        seen: set = set()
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

    # Sheet 2: Aggregate Metrics
    ws2 = wb.create_sheet("Aggregate Metrics")
    ws2.append(["Metric", "Mean", "Std Dev", "N (non-null)"])
    _style_header_row(ws2, header_fill_2)
    for metric, stats in agg.items():
        ws2.append([metric, stats["mean"], stats["std"], stats["n"]])
    _autofit(ws2)

    # Sheet 3: Category Metrics
    ws3 = wb.create_sheet("Category Metrics")
    row_idx = 1
    for group_name, groups in [
        ("By Domain",        cat.get("by_domain",        {})),
        ("By Question Type", cat.get("by_question_type", {})),
    ]:
        ws3.cell(row=row_idx, column=1, value=group_name).font = Font(bold=True, size=12)
        row_idx += 1
        if not groups:
            ws3.cell(row=row_idx, column=1, value="(no data)")
            row_idx += 1
            continue
        all_metric_keys = sorted({k for g in groups.values() for k in g})
        ws3.append(["Category"] + all_metric_keys)
        for cell in ws3[row_idx]:
            cell.font = header_font
            cell.fill = header_fill_3
        row_idx += 1
        for label, metrics in groups.items():
            row = [label] + [metrics.get(k, {}).get("mean") for k in all_metric_keys]
            ws3.append(row)
            row_idx += 1
        row_idx += 1

    _autofit(ws3)
    wb.save(str(path))
    logger.debug("Wrote XLSX -> %s", path)


# ============================================================
# PUBLIC API
# ============================================================

def write_results(
    experiment: str,
    per_question_results: list,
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

    Output files:
        <experiment>_results.json
        <experiment>_results.csv
        <experiment>_results.xlsx
        <experiment>_summary.json
        <experiment>_summary_metrics.json
        <experiment>_experiment_report.json

    Note: <experiment>_evaluation_environment.json is written separately
    by EvalModelManager.write_environment_log() in runner.py.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full JSON results
    _write_json(
        results_dir / f"{experiment}_results.json",
        per_question_results,
    )

    # 2. Flatten for tabular outputs
    flat_results = [_flatten_result(r) for r in per_question_results]

    # 3. CSV
    _write_csv(results_dir / f"{experiment}_results.csv", flat_results)

    # 4. Aggregate and category metrics
    agg = _aggregate_metrics(flat_results)
    cat = _category_metrics(flat_results)
    cal = _calibration_metrics(flat_results)

    # 5. XLSX
    _write_xlsx(results_dir / f"{experiment}_results.xlsx", flat_results, agg, cat)

    # 6. Summary JSON (backward-compatible)
    summary = {
        "experiment":        experiment,
        "total_questions":   len(per_question_results),
        "aggregate_metrics": agg,
        "category_metrics":  cat,
        "calibration":       cal,
    }
    _write_json(results_dir / f"{experiment}_summary.json", summary)

    # 7. Dataset-level summary_metrics.json
    dataset_metrics = compute_dataset_metrics(flat_results)
    dataset_metrics["experiment"] = experiment
    dataset_metrics["total_questions"] = len(per_question_results)
    _write_json(results_dir / f"{experiment}_summary_metrics.json", dataset_metrics)

    # 8. experiment_report.json  -- aggregate experiment statistics
    #    (structure designed for easy comparison across experiments)
    null_rates = {}
    for key in _NUMERIC_KEYS:
        vals = [r.get(key) for r in flat_results]
        total = len(vals)
        n_null = sum(1 for v in vals if v is None)
        null_rates[key] = {
            "null_count":  n_null,
            "total":       total,
            "null_rate":   round(n_null / total, 4) if total else None,
            "coverage":    round(1 - n_null / total, 4) if total else None,
        }

    # -- Status key distributions (Section 10 diagnostic counts) -----------
    status_distributions: dict = {}
    for skey in _STATUS_KEYS:
        counts: dict = {}
        for r in flat_results:
            val = r.get(skey) or "unknown"
            counts[val] = counts.get(val, 0) + 1
        status_distributions[skey] = counts

    # -- Research-grade summary (Section 10) --------------------------------
    n_total = len(per_question_results)
    n_flat  = len(flat_results)

    def _cov_pct(key: str) -> Optional[float]:
        """Coverage percentage for a numeric metric (fraction with non-null)."""
        if not n_flat:
            return None
        n_present = sum(1 for r in flat_results if r.get(key) is not None)
        return round(n_present / n_flat * 100, 2)

    def _avg(key: str) -> Optional[float]:
        return agg.get(key, {}).get("mean")

    # Count metric failures (null values for core metrics)
    metric_failure_counts: dict = {}
    for key in [
        "answer__exact_match",
        "answer__token_f1__f1",
        "answer__bert_score_f1",
        "reliability__faithfulness_score",
        "reliability__sr",
        "reliability__sc",
        "reliability__ss",
        "reliability__ebcs",
        "retrieval__precision_at_k",
        "retrieval__recall_at_k",
        "retrieval__mrr",
        "retrieval__ndcg_at_k",
        "reliability__citation_accuracy",
        "ocr__cer",
        "ocr__wer",
    ]:
        n_null = sum(1 for r in flat_results if r.get(key) is None)
        metric_failure_counts[key] = n_null

    # Questions evaluated (have a non-null EM value)
    questions_evaluated = sum(
        1 for r in flat_results
        if r.get("answer__exact_match") is not None
    )

    research_summary = {
        "total_questions":              n_total,
        "questions_evaluated":         questions_evaluated,
        "avg_exact_match":             _avg("answer__exact_match"),
        "avg_token_f1":                _avg("answer__token_f1__f1"),
        "avg_bert_score_f1":           _avg("answer__bert_score_f1"),
        "avg_faithfulness":            _avg("reliability__faithfulness_score"),
        "avg_ebcs":                    _avg("reliability__ebcs"),
        "avg_latency_s":               _avg("latency_s"),
        "retrieval_metrics_coverage_pct": _cov_pct("retrieval__precision_at_k"),
        "citation_metrics_coverage_pct":  _cov_pct("reliability__citation_accuracy"),
        "ocr_metrics_coverage_pct":       _cov_pct("ocr__cer"),
        "metric_failure_counts":       metric_failure_counts,
        "status_distributions":        status_distributions,
    }

    experiment_report = {
        "experiment":       experiment,
        "total_questions":  len(per_question_results),
        "research_summary": research_summary,
        "aggregate_metrics": {
            k: {"mean": v["mean"], "std": v["std"], "n": v["n"]}
            for k, v in agg.items()
        },
        "metric_coverage":  null_rates,
        "calibration":      cal,
        "category_summary": {
            "domains":        list(cat.get("by_domain", {}).keys()),
            "question_types": list(cat.get("by_question_type", {}).keys()),
        },
        "wilcoxon_note": (
            "Use evaluation.report.wilcoxon_test(flat_results_a, flat_results_b) "
            "to compare two experiments."
        ),
    }
    _write_json(results_dir / f"{experiment}_experiment_report.json", experiment_report)

    return summary


# ============================================================
# EXPERIMENT SUMMARY  (Issue 10)
# ============================================================

def write_experiment_summary(
    experiment:           str,
    per_question_results: list,
    summary:              dict,
    results_dir,
) -> None:
    """
    Generate {experiment}_experiment_summary.json.

    Authoritative single-file source for the Results section of the paper.
    Includes averages, std-devs, failure counts, hallucination flags,
    incorrect-retrieval flags, and faithfulness label distribution.
    """
    results_dir = Path(results_dir)

    def _safe_f(val):
        if val is None:
            return None
        try:
            f = float(val)
            return None if (isinstance(f, float) and math.isnan(f)) else f
        except (TypeError, ValueError):
            return None

    def _nested(record, *path):
        cur = record
        for k in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    _paths = {
        "precision_at_k":    ("retrieval",   "precision_at_k"),
        "recall_at_k":       ("retrieval",   "recall_at_k"),
        "mrr":               ("retrieval",   "mrr"),
        "ndcg_at_k":         ("retrieval",   "ndcg_at_k"),
        "exact_match":       ("answer",      "exact_match"),
        "token_f1":          ("answer",      "token_f1",  "f1"),
        "bert_score_f1":     ("answer",      "bert_score_f1"),
        "faithfulness":      ("reliability", "faithfulness_score"),
        "citation_accuracy": ("reliability", "citation_accuracy"),
        "ebcs":              ("reliability", "ebcs"),
        "sr":                ("reliability", "sr"),
        "sc":                ("reliability", "sc"),
        "ss":                ("reliability", "ss"),
        "latency_s":         ("latency_s",),
    }

    collected: dict = {k: [] for k in _paths}
    none_ct:   dict = {k: 0  for k in _paths}

    halluc_ids:    list = []
    incorr_ids:    list = []
    perfect_ids:   list = []
    faith_dist: dict = {"Faithful": 0, "Partially Faithful": 0, "Hallucinated": 0, "Unknown": 0}

    for rec in per_question_results:
        qid = str(rec.get("question_id", ""))
        for mn, path in _paths.items():
            fv = _safe_f(_nested(rec, *path))
            if fv is None:
                none_ct[mn] += 1
            else:
                collected[mn].append(fv)

        flabel = _nested(rec, "reliability", "faithfulness_label") or "Unknown"
        lk = flabel if flabel in faith_dist else "Unknown"
        faith_dist[lk] += 1
        if flabel == "Hallucinated":
            halluc_ids.append(qid)

        prec = _safe_f(_nested(rec, "retrieval", "precision_at_k"))
        rst  = _nested(rec, "retrieval", "retrieval_metric_status") or ""
        if prec is not None and prec == 0.0 and rst == "computed":
            incorr_ids.append(qid)
        if prec is not None and prec == 1.0:
            perfect_ids.append(qid)

    def _avg(vals):
        v = [x for x in vals if x is not None]
        return round(sum(v) / len(v), 6) if v else None

    def _std(vals):
        v = [x for x in vals if x is not None]
        if len(v) < 2:
            return None
        mn = sum(v) / len(v)
        return round((sum((x - mn) ** 2 for x in v) / (len(v) - 1)) ** 0.5, 6)

    avgs = {k: _avg(v) for k, v in collected.items()}
    stds = {k: _std(v) for k, v in collected.items()}
    ns   = {k: len(v) for k, v in collected.items()}
    total = len(per_question_results)

    exp_summary = {
        "experiment":      experiment,
        "total_questions": total,
        "average_metrics": {
            "precision_at_k":    avgs["precision_at_k"],
            "recall_at_k":       avgs["recall_at_k"],
            "mrr":               avgs["mrr"],
            "ndcg_at_k":         avgs["ndcg_at_k"],
            "exact_match":       avgs["exact_match"],
            "token_f1":          avgs["token_f1"],
            "bert_score_f1":     avgs["bert_score_f1"],
            "faithfulness":      avgs["faithfulness"],
            "citation_accuracy": avgs["citation_accuracy"],
            "ebcs":              avgs["ebcs"],
            "latency_s":         avgs["latency_s"],
        },
        "average_ebcs_components": {
            "Sr": avgs["sr"], "Sc": avgs["sc"], "Ss": avgs["ss"],
        },
        "std_dev_metrics": {
            "precision_at_k": stds["precision_at_k"],
            "recall_at_k":    stds["recall_at_k"],
            "mrr":            stds["mrr"],
            "ndcg_at_k":      stds["ndcg_at_k"],
            "exact_match":    stds["exact_match"],
            "token_f1":       stds["token_f1"],
            "faithfulness":   stds["faithfulness"],
            "ebcs":           stds["ebcs"],
        },
        "metric_n_counts":  ns,
        "failed_metrics":   none_ct,
        "questions_with_hallucinations":      len(halluc_ids),
        "questions_with_incorrect_retrieval": len(incorr_ids),
        "questions_with_perfect_retrieval":   len(perfect_ids),
        "hallucination_question_ids":         halluc_ids[:20],
        "incorrect_retrieval_question_ids":   incorr_ids[:20],
        "faithfulness_label_distribution":    faith_dist,
        "retrieval_metric_coverage": (ns["precision_at_k"] / total) if total else 0.0,
        "citation_metric_coverage":  (ns["citation_accuracy"] / total) if total else 0.0,
    }

    out_path = results_dir / f"{experiment}_experiment_summary.json"
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(exp_summary, fh, indent=2, ensure_ascii=False, cls=_SafeEncoder)
        logger.info("Experiment summary written \u2192 %s", out_path)
    except OSError as e:
        logger.warning("Could not write experiment_summary.json: %s", e)
