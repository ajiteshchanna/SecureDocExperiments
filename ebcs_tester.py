"""
ebcs_tester.py
==============
Standalone EBCS Weight Sensitivity Analysis Tool for SecureDocAI.

Supports TWO input formats automatically:

  1. Experiment Results JSON  (e.g. results/E7_final_testing_results.json)
     - Contains computed Sr, Sc, Ss, Token F1, BERTScore, Faithfulness
     - Full correlation analysis is produced

  2. Benchmark Dataset JSON  (e.g. final_testing.json, testing_questions.json)
     - Contains questions, ground truth, supporting_chunks, annotation_confidence
     - Proxy metrics are derived automatically:
         Sr  = avg of top-3 supporting_chunk evidence_scores
         Sc  = annotation_confidence
         Ss  = 1.0 for non-OCR docs; top chunk evidence_score for OCR docs
     - Token F1, BERTScore, Faithfulness are not available -> correlations skipped

Usage:
    python ebcs_tester.py final_testing.json
    python ebcs_tester.py results/E7_final_testing_results.json
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.stats import pearsonr, spearmanr, wilcoxon
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("scipy not found. Spearman correlations and Wilcoxon tests will be skipped.")

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Weight Configurations
# ─────────────────────────────────────────────────────────────────────────────
WEIGHT_CONFIGS: dict[str, dict] = {
    "W1": {"sr": 0.50, "sc": 0.30, "ss": 0.20, "label": "Proposed (0.50/0.30/0.20)"},
    "W2": {"sr": 0.40, "sc": 0.40, "ss": 0.20, "label": "Retrieval=Context (0.40/0.40/0.20)"},
    "W3": {"sr": 0.33, "sc": 0.33, "ss": 0.34, "label": "Nearly Equal (0.33/0.33/0.34)"},
    "W4": {"sr": 0.60, "sc": 0.20, "ss": 0.20, "label": "Retrieval Dominant (0.60/0.20/0.20)"},
    "W5": {"sr": 0.40, "sc": 0.30, "ss": 0.30, "label": "More Source Consistency (0.40/0.30/0.30)"},
}
WEIGHT_NAMES = list(WEIGHT_CONFIGS.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def compute_ebcs(sr: float, sc: float, ss: float,
                 w_sr: float, w_sc: float, w_ss: float) -> float:
    """EBCS = w_Sr * Sr  +  w_Sc * Sc  +  w_Ss * Ss"""
    return round(sr * w_sr + sc * w_sc + ss * w_ss, 6)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce any value to float."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pearson_corr(x: list, y: list) -> float | None:
    arr_x = np.array(x, dtype=float)
    arr_y = np.array(y, dtype=float)
    if np.std(arr_x) < 1e-12 or np.std(arr_y) < 1e-12:
        return None
    if SCIPY_AVAILABLE:
        return float(round(pearsonr(arr_x, arr_y)[0], 6))
    return float(round(np.corrcoef(arr_x, arr_y)[0, 1], 6))


def spearman_corr(x: list, y: list) -> float | None:
    if not SCIPY_AVAILABLE:
        return None
    arr_x = np.array(x, dtype=float)
    arr_y = np.array(y, dtype=float)
    if np.std(arr_x) < 1e-12 or np.std(arr_y) < 1e-12:
        return None
    return float(round(spearmanr(arr_x, arr_y)[0], 6))


def fmt_corr(v) -> str:
    """Format a correlation value for Excel display."""
    if v is None:
        return "N/A"
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return "N/A"
    return str(round(v, 4))


def safe_json(v):
    """Make a value JSON-safe (replace NaN/inf with None)."""
    if v is None:
        return None
    if isinstance(v, float):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(v, 6)
    return v


# ─────────────────────────────────────────────────────────────────────────────
# Input Detection & Loading
# ─────────────────────────────────────────────────────────────────────────────
def load_records(path: Path) -> tuple[list[dict], str]:
    """
    Load JSON from path, unwrap dict wrappers, and detect whether this is
    a 'results' file (has reliability/answer keys) or a 'benchmark' dataset.

    Returns (records, mode) where mode is 'results' or 'benchmark'.
    """
    log.info("Loading Results...")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Unwrap common dict wrappers
    if isinstance(raw, dict):
        for key in ("results", "benchmark_questions", "questions", "data"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
        else:
            log.error("ERROR: Input is a dict but no known list key found.")
            sys.exit(1)

    if not isinstance(raw, list) or len(raw) == 0:
        log.error("ERROR: Input JSON is empty or not a list.")
        sys.exit(1)

    # Detect mode by inspecting the first record
    sample = raw[0]
    if "reliability" in sample or "answer" in sample:
        mode = "results"
        log.info(f"  Format detected : Experiment Results (Sr/Sc/Ss already computed)")
    else:
        mode = "benchmark"
        log.info(f"  Format detected : Benchmark Dataset (deriving proxy metrics)")
        log.info(f"    Sr  <- avg of top-3 supporting_chunk evidence_scores")
        log.info(f"    Sc  <- annotation_confidence")
        log.info(f"    Ss  <- 1.0 (non-OCR) or top chunk evidence_score (OCR)")

    log.info(f"  Records found   : {len(raw)}")
    return raw, mode


# ─────────────────────────────────────────────────────────────────────────────
# Metric Extraction – Results format
# ─────────────────────────────────────────────────────────────────────────────
def extract_from_results(item: dict, idx: int) -> dict:
    rel = item.get("reliability", {}) or {}
    ans = item.get("answer", {}) or {}

    sr = safe_float(rel.get("sr"))
    sc = safe_float(rel.get("sc"))
    ss = safe_float(rel.get("ss"))

    tf1_block = ans.get("token_f1") or {}
    token_f1 = safe_float(tf1_block.get("f1") if isinstance(tf1_block, dict) else tf1_block)
    bert_score   = safe_float(ans.get("bert_score_f1"))
    faithfulness = safe_float(rel.get("faithfulness_score"))

    raw_qid  = item.get("question_id", f"Q_{idx+1:03d}")
    doc_id   = item.get("document_id", "")
    uid      = f"{doc_id}::{raw_qid}" if doc_id else raw_qid

    return {
        "uid": uid, "question_id": raw_qid, "document_id": doc_id,
        "question": item.get("question", ""),
        "question_type": item.get("question_type", ""),
        "difficulty": item.get("difficulty", ""),
        "Sr": sr, "Sc": sc, "Ss": ss,
        "Token_F1": token_f1, "BERTScore": bert_score, "Faithfulness": faithfulness,
        "metric_source": "computed",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metric Extraction – Benchmark format  (proxy derivation)
# ─────────────────────────────────────────────────────────────────────────────
def derive_sr_from_chunks(item: dict) -> float:
    """
    Sr proxy: mean evidence_score of the top-3 supporting chunks.
    Falls back to annotation_confidence if no chunks present.
    """
    chunks = item.get("supporting_chunks", []) or []
    if not chunks:
        return safe_float(item.get("annotation_confidence", 0.0))
    scores = sorted(
        [safe_float(c.get("evidence_score", 0.0)) for c in chunks],
        reverse=True
    )
    top3 = scores[:3]
    return round(float(np.mean(top3)), 6)


def derive_ss_from_ocr(item: dict) -> float:
    """
    Ss proxy:
      - Non-OCR documents: 1.0  (source text is clean, full consistency assumed)
      - OCR documents:     top chunk evidence_score (OCR quality degrades consistency)
    """
    is_ocr = item.get("OCR_document", False)
    if not is_ocr:
        return 1.0
    chunks = item.get("supporting_chunks", []) or []
    if not chunks:
        return safe_float(item.get("annotation_confidence", 0.5))
    top_score = max(safe_float(c.get("evidence_score", 0.0)) for c in chunks)
    return round(top_score, 6)


def extract_from_benchmark(item: dict, idx: int) -> dict:
    """Derive proxy Sr, Sc, Ss from benchmark dataset fields."""
    sr = derive_sr_from_chunks(item)
    sc = safe_float(item.get("annotation_confidence", 0.0))   # context coverage proxy
    ss = derive_ss_from_ocr(item)

    raw_qid = item.get("question_id", f"Q_{idx+1:03d}")
    doc_id  = item.get("document_id", "")
    uid     = f"{doc_id}::{raw_qid}" if doc_id else raw_qid

    return {
        "uid": uid, "question_id": raw_qid, "document_id": doc_id,
        "question": item.get("question", ""),
        "question_type": item.get("question_type", ""),
        "difficulty": item.get("difficulty", ""),
        "Sr": sr, "Sc": sc, "Ss": ss,
        "Token_F1": None, "BERTScore": None, "Faithfulness": None,
        "metric_source": "proxy",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core Analysis
# ─────────────────────────────────────────────────────────────────────────────
def run_analysis(records: list[dict], mode: str) -> tuple[list[dict], dict, dict]:
    rows: list[dict] = []
    ebcs_by_weight: dict[str, list[float]] = {w: [] for w in WEIGHT_NAMES}
    f1_list, bert_list, faith_list = [], [], []

    extractor = extract_from_results if mode == "results" else extract_from_benchmark

    for i, item in enumerate(records):
        m = extractor(item, i)
        row = {**m}
        for w_name, wcfg in WEIGHT_CONFIGS.items():
            score = compute_ebcs(m["Sr"], m["Sc"], m["Ss"],
                                 wcfg["sr"], wcfg["sc"], wcfg["ss"])
            row[f"EBCS_{w_name}"] = score
            ebcs_by_weight[w_name].append(score)

        if m["Token_F1"] is not None:
            f1_list.append(m["Token_F1"])
            bert_list.append(m["BERTScore"] or 0.0)
            faith_list.append(m["Faithfulness"] or 0.0)

        rows.append(row)

    log.info(f"{len(rows)} Questions Loaded")

    # ── Summary stats + correlations ──────────────────────────────────────
    has_quality_metrics = len(f1_list) > 0
    summary: dict[str, dict] = {}

    for w_name in WEIGHT_NAMES:
        log.info(f"Computing {w_name}...")
        arr = np.array(ebcs_by_weight[w_name], dtype=float)

        if has_quality_metrics:
            pf1   = pearson_corr(arr.tolist(), f1_list)
            pbert = pearson_corr(arr.tolist(), bert_list)
            pfaith= pearson_corr(arr.tolist(), faith_list)
            sf1   = spearman_corr(arr.tolist(), f1_list)
            sbert = spearman_corr(arr.tolist(), bert_list)
            sfaith= spearman_corr(arr.tolist(), faith_list)
        else:
            pf1 = pbert = pfaith = sf1 = sbert = sfaith = None

        summary[w_name] = {
            "weight_label":          WEIGHT_CONFIGS[w_name]["label"],
            "sr_weight":             WEIGHT_CONFIGS[w_name]["sr"],
            "sc_weight":             WEIGHT_CONFIGS[w_name]["sc"],
            "ss_weight":             WEIGHT_CONFIGS[w_name]["ss"],
            "average":               float(round(np.mean(arr), 6)),
            "median":                float(round(np.median(arr), 6)),
            "std":                   float(round(np.std(arr), 6)),
            "variance":              float(round(np.var(arr), 6)),
            "min":                   float(round(np.min(arr), 6)),
            "max":                   float(round(np.max(arr), 6)),
            "pearson_f1":            pf1,
            "pearson_bert":          pbert,
            "pearson_faithfulness":  pfaith,
            "spearman_f1":           sf1,
            "spearman_bert":         sbert,
            "spearman_faithfulness": sfaith,
        }

    log.info("Running Correlation Analysis...")

    # ── Wilcoxon tests ────────────────────────────────────────────────────
    wilcoxon_results: dict[str, dict] = {}
    if SCIPY_AVAILABLE:
        w1_arr = np.array(ebcs_by_weight["W1"], dtype=float)
        for other in ["W2", "W3", "W4", "W5"]:
            o_arr = np.array(ebcs_by_weight[other], dtype=float)
            key   = f"W1 vs {other}"
            if np.allclose(w1_arr, o_arr):
                wilcoxon_results[key] = {
                    "statistic": 0.0, "p_value": 1.0,
                    "interpretation": "No significant difference (identical distributions)",
                }
            else:
                try:
                    stat, pval = wilcoxon(w1_arr, o_arr)
                    wilcoxon_results[key] = {
                        "statistic":      float(round(stat, 6)),
                        "p_value":        float(round(pval, 6)),
                        "interpretation": "Significant difference (p < 0.05)"
                                          if pval < 0.05
                                          else "No significant difference (p ≥ 0.05)",
                    }
                except Exception as exc:
                    wilcoxon_results[key] = {
                        "statistic": None, "p_value": None,
                        "interpretation": f"Error: {exc}",
                    }

    return rows, summary, wilcoxon_results


# ─────────────────────────────────────────────────────────────────────────────
# JSON Output
# ─────────────────────────────────────────────────────────────────────────────
def write_json(rows: list[dict], summary: dict, wilcoxon_results: dict,
               mode: str, out_path: Path) -> None:
    log.info("Generating JSON...")

    clean_summary = {
        w: {k: safe_json(v) for k, v in s.items()}
        for w, s in summary.items()
    }

    payload = {
        "metadata": {
            "title":            "EBCS Weight Sensitivity Analysis",
            "description":      "Empirical comparison of five EBCS weighting schemes.",
            "formula":          "EBCS = w_Sr*Sr + w_Sc*Sc + w_Ss*Ss",
            "input_mode":       mode,
            "metric_source":    "computed (from experiment results)"
                                if mode == "results"
                                else "proxy (derived from benchmark annotations)",
            "total_questions":  len(rows),
        },
        "weight_configurations": {
            w: {"sr": c["sr"], "sc": c["sc"], "ss": c["ss"], "label": c["label"]}
            for w, c in WEIGHT_CONFIGS.items()
        },
        "summary":          clean_summary,
        "wilcoxon_results": wilcoxon_results,
        "questions": [
            {
                "question_id":   r["uid"],
                "document_id":   r["document_id"],
                "question_type": r["question_type"],
                "difficulty":    r["difficulty"],
                "metric_source": r["metric_source"],
                "Sr":            r["Sr"],
                "Sc":            r["Sc"],
                "Ss":            r["Ss"],
                "EBCS_W1":       r["EBCS_W1"],
                "EBCS_W2":       r["EBCS_W2"],
                "EBCS_W3":       r["EBCS_W3"],
                "EBCS_W4":       r["EBCS_W4"],
                "EBCS_W5":       r["EBCS_W5"],
                "Token_F1":      safe_json(r["Token_F1"]),
                "BERTScore":     safe_json(r["BERTScore"]),
                "Faithfulness":  safe_json(r["Faithfulness"]),
            }
            for r in rows
        ],
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Excel Output
# ─────────────────────────────────────────────────────────────────────────────
def write_excel(rows: list[dict], summary: dict,
                wilcoxon_results: dict, mode: str, out_path: Path) -> None:
    log.info("Generating Excel...")

    # ── Sheet 1: Per Question Scores ───────────────────────────────────────
    sheet1_data = []
    for r in rows:
        entry = {
            "Question ID":   r["uid"],
            "Document":      r["document_id"],
            "Type":          r["question_type"],
            "Difficulty":    r["difficulty"],
            "Sr":            r["Sr"],
            "Sc":            r["Sc"],
            "Ss":            r["Ss"],
            "EBCS_W1":       r["EBCS_W1"],
            "EBCS_W2":       r["EBCS_W2"],
            "EBCS_W3":       r["EBCS_W3"],
            "EBCS_W4":       r["EBCS_W4"],
            "EBCS_W5":       r["EBCS_W5"],
        }
        if mode == "results":
            entry["Token F1"]    = r["Token_F1"]
            entry["BERTScore"]   = r["BERTScore"]
            entry["Faithfulness"]= r["Faithfulness"]
        else:
            entry["Metric Source"] = r["metric_source"]
        sheet1_data.append(entry)

    df_q = pd.DataFrame(sheet1_data)

    # ── Sheet 2: Weight Summary ────────────────────────────────────────────
    sum_rows = []
    for w in WEIGHT_NAMES:
        s = summary[w]
        sum_rows.append({
            "Weighting":    w,
            "Label":        s["weight_label"],
            "Sr Weight":    s["sr_weight"],
            "Sc Weight":    s["sc_weight"],
            "Ss Weight":    s["ss_weight"],
            "Average EBCS": round(s["average"], 4),
            "Median EBCS":  round(s["median"], 4),
            "Std Dev":      round(s["std"], 4),
            "Variance":     round(s["variance"], 6),
            "Min EBCS":     round(s["min"], 4),
            "Max EBCS":     round(s["max"], 4),
        })
    df_sum = pd.DataFrame(sum_rows).set_index("Weighting")

    # ── Sheet 3: Correlation Analysis ─────────────────────────────────────
    corr_rows = []
    for w in WEIGHT_NAMES:
        s = summary[w]
        corr_rows.append({
            "Weighting":              w,
            "Label":                  s["weight_label"],
            "Pearson(Token F1)":      fmt_corr(s["pearson_f1"]),
            "Pearson(BERTScore)":     fmt_corr(s["pearson_bert"]),
            "Pearson(Faithfulness)":  fmt_corr(s["pearson_faithfulness"]),
            "Spearman(Token F1)":     fmt_corr(s["spearman_f1"]),
            "Spearman(BERTScore)":    fmt_corr(s["spearman_bert"]),
            "Spearman(Faithfulness)": fmt_corr(s["spearman_faithfulness"]),
        })
    df_corr = pd.DataFrame(corr_rows).set_index("Weighting")

    # ── Sheet 4: Statistical Tests ─────────────────────────────────────────
    if wilcoxon_results:
        stat_rows = []
        for comparison, result in wilcoxon_results.items():
            stat_rows.append({
                "Comparison":     comparison,
                "Statistic":      result.get("statistic"),
                "p-value":        result.get("p_value"),
                "Interpretation": result.get("interpretation", ""),
            })
        df_stat = pd.DataFrame(stat_rows).set_index("Comparison")
    else:
        df_stat = pd.DataFrame(
            [{"Note": "scipy not installed — Wilcoxon tests were skipped."}]
        )

    # ── Write workbook ─────────────────────────────────────────────────────
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_q.to_excel(writer,    sheet_name="Per Question Scores",  index=False)
        df_sum.to_excel(writer,  sheet_name="Weight Summary",       index=True)
        df_corr.to_excel(writer, sheet_name="Correlation Analysis", index=True)
        df_stat.to_excel(writer, sheet_name="Statistical Tests",    index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="EBCS Weight Sensitivity Analysis Tool for SecureDocAI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input_json",
        help=(
            "Input JSON — either an experiment results file "
            "(e.g. results/E7_final_testing_results.json) "
            "OR a benchmark dataset file (e.g. final_testing.json)"
        ),
    )
    parser.add_argument(
        "--json-out",  default="ebcs_weight_analysis.json",
        help="Output JSON path (default: ebcs_weight_analysis.json)",
    )
    parser.add_argument(
        "--excel-out", default="ebcs_weight_analysis.xlsx",
        help="Output Excel path (default: ebcs_weight_analysis.xlsx)",
    )
    args = parser.parse_args()

    path = Path(args.input_json)
    if not path.exists():
        log.error(f"ERROR: File not found — {path}")
        sys.exit(1)

    records, mode = load_records(path)
    rows, summary, wilcoxon_results = run_analysis(records, mode)

    if not rows:
        log.error("ERROR: No valid records were found in the input file.")
        sys.exit(1)

    write_json(rows, summary, wilcoxon_results, mode, Path(args.json_out))
    write_excel(rows, summary, wilcoxon_results, mode, Path(args.excel_out))

    log.info("")
    log.info("=" * 55)
    log.info("Analysis Complete")
    log.info(f"  Input mode         : {mode}")
    log.info(f"  Questions analysed : {len(rows)}")
    log.info(f"  JSON output        : {args.json_out}")
    log.info(f"  Excel output       : {args.excel_out}")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
