"""
SecureDocAI -- Bulk Evaluation Runner (Orchestrator)
Runs the full RAG pipeline against every item in a structured JSON eval file,
computes per-question metrics, and writes results to the results/ directory.

Public API
----------
run_bulk_evaluation(eval_file_path, vectorstore, all_chunks, slm)

CLI output during run:
  - Rich progress bar with question #N / total, elapsed time, ETA
  - NO answers, NO metric values printed during the run
  - Final summary line after all questions complete

Eval JSON format (robust field mapping supported)
-------------------------------------------------
Top-level: list of items OR dict with any top-level key -> list of items.
Each item (all fields except question and ground_truth are optional):

{
  "question"         or "Question"              : str,   -- required
  "ground_truth_answer" or "ground_truth"
                     or "Ground_Truth_Answer"    : str,
  "question_type"    or "Question_Type"          : str,
  "document_id"      or "Document_ID"            : str,
  "domain"                                       : str,
  "ocr"              or "OCR_document"           : bool,
  "supporting_chunks"                            : [str, ...],
  "gold_citations"                               : [{document, page}, ...],
  "ocr_reference_text"                           : str,   -- for CER/WER
  ...
}
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ============================================================
# FIELD MAPPING HELPERS
# ============================================================

def _get_field(item: dict, *keys: str, default=None):
    """
    Return the value of the first key found in item (case-insensitive fallback).
    """
    for key in keys:
        if key in item:
            return item[key]
    # Case-insensitive fallback
    lower_map = {k.lower(): v for k, v in item.items()}
    for key in keys:
        val = lower_map.get(key.lower())
        if val is not None:
            return val
    return default


def _get_question(item: dict) -> str:
    return str(_get_field(item, "question", "Question") or "").strip()


def _get_ground_truth(item: dict) -> str:
    return str(
        _get_field(
            item,
            "ground_truth_answer",
            "ground_truth",
            "Ground_Truth_Answer",
            "GroundTruthAnswer",
        ) or ""
    ).strip()


def _get_question_type(item: dict) -> str:
    return str(
        _get_field(item, "question_type", "Question_Type", "QuestionType") or ""
    ).strip()


def _get_document_id(item: dict) -> str:
    return str(
        _get_field(item, "document_id", "Document_ID", "DocumentID") or ""
    ).strip()


def _get_ocr_flag(item: dict) -> bool:
    val = _get_field(item, "ocr", "OCR_document", "OCR", "is_ocr")
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def _get_ocr_reference(item: dict) -> str:
    return str(
        _get_field(item, "ocr_reference_text", "ocr_reference", "reference_text") or ""
    ).strip()


def _get_gold_citations(item: dict) -> list:
    val = _get_field(item, "gold_citations", "citations_gold", "gold_citation") or []
    return val if isinstance(val, list) else []


# ============================================================
# EVAL FILE LOADER
# ============================================================

def _load_eval_file(path) -> list:
    """
    Load and normalise the evaluation JSON file.

    Accepts:
      - A JSON list at the root level -> used directly.
      - A JSON dict -> values are flattened into a single list
        (supports any nesting depth one level deep).

    Raises:
        FileNotFoundError: when the file does not exist.
        ValueError:        when no valid eval items can be extracted.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Eval file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = []
        for v in raw.values():
            if isinstance(v, list):
                items.extend(v)
            elif isinstance(v, dict):
                items.append(v)
    else:
        raise ValueError("Eval file must be a JSON list or a JSON object at the root.")

    # Filter to only items that have a non-empty question
    valid = [
        item for item in items
        if isinstance(item, dict) and _get_question(item)
    ]
    if not valid:
        raise ValueError(
            "No valid evaluation items found "
            "(each item must have a non-empty 'question' / 'Question' field)."
        )

    return valid


# ============================================================
# ANSWER EXTRACTOR
# ============================================================

def _extract_answer_str(answer_payload: Any) -> str:
    """
    Normalise the answer returned by run_rag() to a plain string.

    Handles:
      - Plain str (E1/E2)
      - Dict {"phi3": ..., "mistral": ...} (E3-E7) -> concatenate both answers
    """
    if isinstance(answer_payload, str):
        return answer_payload.strip()
    if isinstance(answer_payload, dict):
        parts = []
        for key in ("phi3", "mistral"):
            val = answer_payload.get(key, "")
            if val and not str(val).startswith("["):
                parts.append(str(val).strip())
        return "\n\n".join(parts) if parts else str(answer_payload)
    return str(answer_payload).strip()


# ============================================================
# RETRIEVED IDS EXTRACTOR
# ============================================================

def _extract_retrieved_ids(result: dict) -> list:
    """
    Build an ordered list of source identifiers from the pipeline result.

    Uses the sources list from result -- each entry has a source key
    (filename) and optionally a page key. We use source::page as the
    chunk identifier for retrieval metric matching.
    """
    sources = result.get("sources", [])
    ids: list = []
    seen: set = set()
    for s in sources:
        src  = str(s.get("source", "")).strip()
        page = s.get("page", "")
        uid  = f"{src}::{page}" if page else src
        if uid and uid not in seen:
            ids.append(uid)
            seen.add(uid)
    return ids


def _extract_context_chunks(result: dict) -> list:
    """
    Extract context chunk texts from result sources for reliability scoring.
    Falls back to source file names when chunk text is unavailable.
    """
    sources = result.get("sources", [])
    return [str(s.get("chunk_text", s.get("source", ""))) for s in sources]


def _extract_raw_scores(result: dict) -> list:
    """
    Extract raw retrieval/reranker scores from sources[].score.
    Returns a list of floats (empty list if none available).
    """
    sources = result.get("sources", [])
    scores = []
    for s in sources:
        sc = s.get("score")
        if sc is not None:
            try:
                scores.append(float(sc))
            except (TypeError, ValueError):
                pass
    return scores


def _extract_chunk_id_strings_for_debug(supporting_chunks: list) -> list:
    """
    Extract raw chunk_id strings from supporting_chunks for debug logging.
    Accepts list-of-dicts (new format) or list-of-strings (legacy).
    """
    ids = []
    for item in (supporting_chunks or []):
        if isinstance(item, dict):
            cid = item.get("chunk_id", "")
            if cid:
                ids.append(str(cid))
        elif isinstance(item, str) and item.strip():
            ids.append(item.strip())
    return ids


def _rank_of_first_correct(retrieved_ids: list, supporting_chunks: list) -> Optional[int]:
    """
    Return the 1-based rank of the first retrieved chunk that matches
    any gold supporting chunk. Returns None when no match is found.
    """
    from evaluation.metrics.retrieval_metrics import (
        _extract_chunk_id_strings,
        _normalise_chunk_id,
        _to_norm_set,
        _normalise_list,
    )
    gold_strings = _extract_chunk_id_strings(supporting_chunks)
    if not gold_strings or not retrieved_ids:
        return None
    gold_norm_set  = _to_norm_set(gold_strings)
    retrieved_norm = _normalise_list(retrieved_ids)
    for rank, norm_id in enumerate(retrieved_norm, 1):
        if norm_id in gold_norm_set:
            return rank
    return None


# ============================================================
# SINGLE QUESTION EVALUATOR
# ============================================================

def _evaluate_item(
    item: dict,
    result: dict,
    latency: float,
    k: int,
) -> dict:
    """
    Compute all metrics for one (eval_item, rag_result) pair.

    Returns a fully populated per-question result dict.
    """
    from evaluation.metrics.ocr_metrics          import compute_ocr_metrics
    from evaluation.metrics.retrieval_metrics    import compute_retrieval_metrics
    from evaluation.metrics.answer_metrics       import compute_answer_metrics
    from evaluation.metrics.reliability_metrics  import compute_reliability_metrics

    # -- Extract benchmark fields (robust multi-name mapping) -----------------
    question       = _get_question(item)
    ground_truth   = _get_ground_truth(item)
    question_type  = _get_question_type(item)
    document_id    = _get_document_id(item)
    domain         = str(item.get("domain", "")).strip()
    ocr_flag       = _get_ocr_flag(item)
    ocr_reference  = _get_ocr_reference(item)
    supporting     = item.get("supporting_chunks", []) or []
    gold_citations = _get_gold_citations(item)
    question_id    = str(item.get("question_id", item.get("id", ""))).strip()

    # -- Extract pipeline outputs ---------------------------------------------
    answer_payload   = result.get("answer", "")
    answer_str       = _extract_answer_str(answer_payload)
    generated_cits   = result.get("sources", [])
    retrieved_ids    = _extract_retrieved_ids(result)
    context_chunks   = _extract_context_chunks(result)
    raw_scores       = _extract_raw_scores(result)

    # -- Metric computation ---------------------------------------------------
    ocr_m = compute_ocr_metrics(
        hypothesis = answer_str,
        reference  = ocr_reference,
        ocr_flag   = ocr_flag,
    )
    retrieval_m = compute_retrieval_metrics(retrieved_ids, supporting, k=k, debug=True)
    answer_m    = compute_answer_metrics(answer_str, ground_truth, question_type)
    reliability_m = compute_reliability_metrics(
        answer             = answer_str,
        generated_citations = generated_cits,
        raw_scores         = raw_scores,
        gold_citations     = gold_citations,
        context_chunks     = context_chunks,
    )

    # Build per-question retrieval debug record (Issue 8)
    retrieval_debug_record = {
        "question_id":           question_id,
        "question":              question[:200],
        "gold_chunk_ids":        _extract_chunk_id_strings_for_debug(supporting),
        "retrieved_chunk_ids":   retrieved_ids[:10],
        "gold_chunk_ids_norm":   retrieval_m.get("gold_chunk_ids_norm", []),
        "retrieved_ids_norm":    retrieval_m.get("retrieved_ids_norm", []),
        "matched_chunk_ids":     retrieval_m.get("matched_chunk_ids", []),
        "rank_of_first_correct": _rank_of_first_correct(retrieved_ids, supporting),
        "similarity_scores":     raw_scores[:10],
        "precision_at_k":        retrieval_m.get("precision_at_k"),
        "recall_at_k":           retrieval_m.get("recall_at_k"),
        "mrr":                   retrieval_m.get("mrr"),
        "ndcg_at_k":             retrieval_m.get("ndcg_at_k"),
        "retrieval_metric_status": retrieval_m.get("retrieval_metric_status"),
    }

    # -- Build output record --------------------------------------------------
    record: dict = {
        # Identity
        "question_id":          question_id,
        "question":             question,
        "ground_truth_answer":  ground_truth,
        "domain":               domain,
        "question_type":        question_type,
        "document_id":          document_id,
        "OCR_document":         ocr_flag,
        "supporting_chunks":    supporting,
        "gold_citations":       gold_citations,

        # Pipeline outputs
        "generated_answer": answer_str,
        "retrieved_ids":    retrieved_ids,
        "citations":        generated_cits,
        "retrieved_count":  result.get("retrieved", 0),
        "final_count":      result.get("final", 0),

        # Metrics
        "ocr":         ocr_m,
        "retrieval":   retrieval_m,
        "answer":      answer_m,
        "reliability": reliability_m,

        # Efficiency
        "latency_s": round(latency, 4),

        # Chunk metadata (pass-through from eval item)
        "chunk_id":    item.get("chunk_id", ""),
        "chunk_type":  item.get("chunk_type", ""),
        "chunk_title": item.get("chunk_title", ""),
        "metadata":    item.get("metadata", {}),
        "entities":    item.get("entities", []),
        "keywords":    item.get("keywords", []),

        # Retrieval debug (attached for report writing)
        "_retrieval_debug": retrieval_debug_record,
    }

    return record


# ============================================================
# MAIN ORCHESTRATOR
# ============================================================

def run_bulk_evaluation(
    eval_file_path,
    vectorstore,
    all_chunks: list,
    slm,
    k: int = 5,
) -> None:
    """
    Run bulk evaluation over every item in eval_file_path.

    Args:
        eval_file_path:  Path to the structured JSON evaluation file.
        vectorstore:     Loaded FAISS / Qdrant vectorstore from session.
        all_chunks:      All document chunks (for BM25 fallback).
        slm:             Loaded SLMHandler from session.
        k:               Cut-off rank K for @K retrieval metrics (default 5).

    Side-effects:
        Writes six files to results/:
          <experiment>_results.json
          <experiment>_results.csv
          <experiment>_results.xlsx
          <experiment>_summary.json
          <experiment>_summary_metrics.json
          <experiment>_experiment_report.json

    CLI output:
        - Rich progress bar (question count + ETA) -- NO answers printed.
        - Final summary line after completion.
    """
    from rich.progress import (
        Progress, BarColumn, TextColumn,
        TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
    )
    from rich.console import Console
    from backend.rag_pipeline import run_rag
    from evaluation.report import write_results
    import config

    console = Console()

    # -- Load eval file -------------------------------------------------------
    try:
        items = _load_eval_file(eval_file_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        console.print(f"\n  [bold red]Failed to load eval file:[/bold red] {e}")
        return

    total = len(items)
    if total == 0:
        console.print("\n  [yellow]Eval file contains no valid questions.[/yellow]")
        return

    # -- Derive experiment name from filename ---------------------------------
    stem       = Path(eval_file_path).stem
    experiment = f"{config.EXPERIMENT_MODE}_{stem}"

    # -- Output directory -----------------------------------------------------
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"\n  [bold cyan]Bulk Evaluation[/bold cyan]  "
        f"[dim]Experiment: {config.EXPERIMENT_MODE}  |  "
        f"Questions: {total}  |  K={k}[/dim]"
    )
    console.print(f"  [dim]Output -> results/{experiment}_results.*[/dim]\n")

    # -- Benchmark validation (Section 8) -------------------------------------
    try:
        from evaluation.benchmark_validator import validate_benchmark
        bv_report = validate_benchmark(
            benchmark_path = eval_file_path,
            results_dir    = results_dir,
        )
        invalid_ct  = bv_report.get("invalid_items", 0)
        total_ct    = bv_report.get("total_items", 0)
        impact      = bv_report.get("metric_impact_summary", {})
        console.print("  [bold]Benchmark Validation:[/bold]")
        console.print(
            f"    Items: {total_ct} total | "
            f"[{'red' if invalid_ct else 'green'}]{invalid_ct} invalid[/{'red' if invalid_ct else 'green'}]"
        )
        console.print(
            f"    Retrieval metrics at risk : "
            f"{impact.get('retrieval_metrics_at_risk', '?')} items (missing supporting_chunks)"
        )
        console.print(
            f"    Citation metrics at risk  : "
            f"{impact.get('citation_metrics_at_risk', '?')} items (missing gold_citations)"
        )
        console.print(
            f"    OCR metrics at risk       : "
            f"{impact.get('ocr_metrics_at_risk', '?')} items (missing ocr_reference_text)"
        )
        console.print()
    except Exception as e:
        logger.warning("Benchmark validation failed (non-critical): %s", e)

    # -- Initialise evaluation model manager (triggers cache discovery) -------
    from evaluation.model_manager import EvalModelManager
    eval_manager = EvalModelManager()
    eval_manager.print_model_status(console=console)

    per_question_results: list = []
    errors: list = []

    # -- Progress bar ---------------------------------------------------------
    with Progress(
        TextColumn("  [bold green]{task.description}[/bold green]"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.percentage:>5.1f}%[/cyan]"),
        TimeElapsedColumn(),
        TextColumn("ETA:"),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("Evaluating", total=total)

        for idx, item in enumerate(items, 1):
            question = _get_question(item)

            # -- Run RAG pipeline as black box --------------------------------
            t0 = time.perf_counter()
            try:
                result = run_rag(
                    query       = question,
                    vectorstore = vectorstore,
                    all_chunks  = all_chunks if all_chunks else None,
                    slm         = slm,
                )
            except Exception as e:
                latency = time.perf_counter() - t0
                logger.error("[Q%d] RAG pipeline error: %s", idx, e)
                errors.append({"index": idx, "question": question, "error": str(e)})
                result = {
                    "question": question, "answer": "",
                    "sources": [], "retrieved": 0, "final": 0,
                }

            latency = time.perf_counter() - t0

            # -- Compute metrics ----------------------------------------------
            try:
                record = _evaluate_item(item, result, latency, k=k)
            except Exception as e:
                logger.error("[Q%d] Metric computation error: %s", idx, e)
                record = {
                    "question":  question,
                    "error":     str(e),
                    "latency_s": round(latency, 4),
                }

            per_question_results.append(record)
            progress.advance(task)

    # -- Write all output files -----------------------------------------------
    console.print("\n  [dim]Writing results...[/dim]")
    try:
        summary = write_results(
            experiment           = experiment,
            per_question_results = per_question_results,
            results_dir          = results_dir,
        )
    except Exception as e:
        console.print(f"\n  [bold red]Failed to write results:[/bold red] {e}")
        logger.exception("write_results failed")
        return

    # -- Write retrieval_debug.json (Issue 8) ---------------------------------
    try:
        debug_records = [
            r.get("_retrieval_debug", {})
            for r in per_question_results
            if isinstance(r.get("_retrieval_debug"), dict)
        ]
        debug_path = results_dir / f"{experiment}_retrieval_debug.json"
        with open(debug_path, "w", encoding="utf-8") as _f:
            json.dump(
                {"experiment": experiment, "retrieval_debug": debug_records},
                _f, indent=2, ensure_ascii=False, default=str
            )
        console.print(f"  [dim]Retrieval debug → {debug_path.name}[/dim]")
    except Exception as e:
        logger.warning("Failed to write retrieval_debug.json: %s", e)

    # -- Write experiment_summary.json (Issue 10) -----------------------------
    try:
        from evaluation.report import write_experiment_summary
        write_experiment_summary(
            experiment           = experiment,
            per_question_results = per_question_results,
            summary              = summary,
            results_dir          = results_dir,
        )
    except Exception as e:
        logger.warning("Failed to write experiment_summary.json: %s", e)

    # -- Write evaluation environment log -------------------------------------
    try:
        env_log_path = eval_manager.write_environment_log(results_dir, experiment)
        logger.info("Evaluation environment log written -> %s", env_log_path)
    except Exception as e:
        logger.warning("Failed to write evaluation_environment.json: %s", e)

    # -- Result validation (Section 9) ----------------------------------------
    validation_report: dict = {}
    try:
        from evaluation.result_validator import validate_results
        validation_report = validate_results(
            per_question_results = per_question_results,
            results_dir          = results_dir,
            experiment           = experiment,
        )
        rv_status  = validation_report.get("results_validation_status", "unknown")
        rv_anomaly = validation_report.get("anomaly_counts", {})
        console.print("\n  [bold]Result Validation:[/bold]")
        if rv_status == "passed":
            console.print("    [green]All results passed consistency checks.[/green]")
        else:
            console.print(
                f"    [yellow]Status: {rv_status}[/yellow]  "
                f"| EBCS>1: {rv_anomaly.get('ebcs_exceeds_1', 0)} "
                f"| NaN: {rv_anomaly.get('nan_value', 0)} "
                f"| Negative: {rv_anomaly.get('negative_score', 0)} "
                f"| Missing fields: {rv_anomaly.get('missing_required_field', 0)}"
            )
    except Exception as e:
        logger.warning("Result validation failed (non-critical): %s", e)

    # -- Evaluation validator (Issue 9 -- comprehensive range checker) --------
    try:
        from evaluation.evaluation_validator import validate_evaluation
        ev_report = validate_evaluation(
            per_question_results = per_question_results,
            results_dir          = results_dir,
            experiment           = experiment,
        )
        ev_status = ev_report.get("validation_status", "unknown")
        ev_valid  = ev_report.get("questions_fully_valid", 0)
        clr = "green" if ev_status == "passed" else "yellow"
        console.print(
            f"  [bold]Metric Range Validation:[/bold] "
            f"[{clr}]{ev_status}[/{clr}] "
            f"| {ev_valid}/{total} questions fully valid"
        )
    except Exception as e:
        logger.warning("Evaluation validator failed (non-critical): %s", e)

    # -- Final summary --------------------------------------------------------
    agg   = summary.get("aggregate_metrics", {})
    f1    = agg.get("answer__token_f1__f1",     {}).get("mean")
    p_at_k = agg.get("retrieval__precision_at_k", {}).get("mean")
    lat   = agg.get("latency_s",                {}).get("mean")
    ebcs  = agg.get("reliability__ebcs",        {}).get("mean")

    console.print(
        f"\n  [bold green]Evaluation complete[/bold green]  "
        f"[dim]{total} questions | {len(errors)} errors[/dim]"
    )
    console.print(f"\n  [bold]Quick Summary:[/bold]")
    console.print(f"    Token F1 (mean)    : {f1:.4f}"    if f1    is not None else "    Token F1 (mean)    : N/A")
    console.print(f"    Precision@{k} (mean): {p_at_k:.4f}" if p_at_k is not None else f"    Precision@{k} (mean): N/A")
    console.print(f"    EBCS (mean)        : {ebcs:.4f}"  if ebcs  is not None else "    EBCS (mean)        : N/A")
    console.print(f"    Latency (mean)     : {lat:.2f}s"  if lat   is not None else "    Latency (mean)     : N/A")
    console.print(f"\n  [dim]Results saved to:[/dim]")
    console.print(f"    results/{experiment}_results.json")
    console.print(f"    results/{experiment}_results.csv")
    console.print(f"    results/{experiment}_results.xlsx")
    console.print(f"    results/{experiment}_summary.json")
    console.print(f"    results/{experiment}_summary_metrics.json")
    console.print(f"    results/{experiment}_experiment_report.json")
    console.print(f"    results/{experiment}_evaluation_environment.json")
    console.print(f"    results/{Path(eval_file_path).stem}_benchmark_validation.json")
    console.print(f"    results/{experiment}_results_validation.json")
    console.print(f"    results/{experiment}_retrieval_debug.json")
    console.print(f"    results/{experiment}_experiment_summary.json")

    if errors:
        console.print(
            f"\n  [yellow]{len(errors)} question(s) encountered pipeline errors "
            f"-- check logs for details.[/yellow]"
        )
