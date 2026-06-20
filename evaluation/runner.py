"""
SecureDocAI — Bulk Evaluation Runner (Orchestrator)
Runs the full RAG pipeline against every item in a structured JSON eval file,
computes per-question metrics, and writes results to the results/ directory.

Public API
----------
run_bulk_evaluation(eval_file_path, vectorstore, all_chunks, slm)

CLI output during run:
  - Rich progress bar with question #N / total, elapsed time, ETA
  - NO answers, NO metric values printed during the run
  - Final summary line after all questions complete

Eval JSON format
----------------
Top-level: list of items OR dict with any top-level key → list of items.
Each item (all fields except "question" and "ground_truth" are optional):

{
  "question":        str,          ← required
  "ground_truth_answer":    str,          ← required for answer metrics
  "document_id":     str,
  "domain":          str,
  "question_type":   str,          ← "summary" triggers ROUGE-L
  "supporting_chunks": [str, ...], ← required for retrieval metrics
  "ocr":             bool,         ← true → compute CER + WER

  "chunk_id":        str,
  "chunk_type":      str,
  "chunk_title":     str,
  "text":            str,
  "parent_chunk_id": str | null,
  "child_chunk_ids": [str, ...],

  "metadata": {
    "source_file":    str,
    "document_type":  str,
    "page_start":     int,
    "page_end":       int,
    "language":       str,
    "token_count":    int
  },

  "entities":  [str, ...],
  "keywords":  [str, ...]
}
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─── EVAL FILE LOADER ─────────────────────────────────────────────────────────

def _load_eval_file(path: str | Path) -> list[dict]:
    """
    Load and normalise the evaluation JSON file.

    Accepts:
      - A JSON list at the root level → used directly.
      - A JSON dict → values are flattened into a single list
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

    # Normalise to flat list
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

    # Filter to only items that have a non-empty question field
    valid = [item for item in items if isinstance(item, dict) and item.get("question", "").strip()]
    if not valid:
        raise ValueError("No valid evaluation items found (each item must have a non-empty 'question').")

    return valid


# ─── ANSWER EXTRACTOR ─────────────────────────────────────────────────────────

def _extract_answer_str(answer_payload: Any) -> str:
    """
    Normalise the answer returned by run_rag() to a plain string.

    Handles:
      - Plain str (E1/E2)
      - Dict {"phi3": ..., "mistral": ...} (E3–E7) → concatenate both answers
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


# ─── RETRIEVED IDS EXTRACTOR ─────────────────────────────────────────────────

def _extract_retrieved_ids(result: dict) -> list[str]:
    """
    Build an ordered list of source identifiers from the pipeline result.

    Uses the ``sources`` list from result — each entry has a ``source`` key
    (filename) and optionally a ``page`` key. We use ``source::page`` as the
    chunk identifier for retrieval metric matching.

    This matches how supporting_chunks are typically specified (by source file
    and page range). Falls back to just source filename when page is absent.
    """
    sources = result.get("sources", [])
    ids: list[str] = []
    seen: set[str] = set()
    for s in sources:
        src  = str(s.get("source", "")).strip()
        page = s.get("page", "")
        uid  = f"{src}::{page}" if page else src
        if uid and uid not in seen:
            ids.append(uid)
            seen.add(uid)
    return ids


def _extract_context_chunks(result: dict) -> list[str]:
    """
    Extract context chunk texts from result sources for faithfulness scoring.
    Falls back to source file names when chunk text is unavailable.
    """
    sources = result.get("sources", [])
    return [str(s.get("chunk_text", s.get("source", ""))) for s in sources]


# ─── SINGLE QUESTION EVALUATOR ────────────────────────────────────────────────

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
    from evaluation.metrics.ocr_metrics       import compute_ocr_metrics
    from evaluation.metrics.retrieval_metrics import compute_retrieval_metrics
    from evaluation.metrics.answer_metrics    import compute_answer_metrics
    from evaluation.metrics.reliability_metrics import compute_reliability_metrics

    question       = item.get("question", "")
    ground_truth   = item.get("ground_truth_answer", "")
    question_type  = item.get("question_type", "")
    domain         = item.get("domain", "")
    ocr_flag       = bool(item.get("OCR_document", False))
    supporting     = item.get("supporting_chunks", [])

    answer_payload = result.get("answer", "")
    answer_str     = _extract_answer_str(answer_payload)
    citations      = result.get("sources", [])
    retrieved_ids  = _extract_retrieved_ids(result)
    context_chunks = _extract_context_chunks(result)

    # ── Metric computation ────────────────────────────────────────────────────
    ocr_m        = compute_ocr_metrics(answer_str, ground_truth, ocr_flag)
    retrieval_m  = compute_retrieval_metrics(retrieved_ids, supporting, k=k)
    answer_m     = compute_answer_metrics(answer_str, ground_truth, question_type)
    reliability_m = compute_reliability_metrics(
        answer      = answer_str,
        citations   = citations,
        retrieved_ids = retrieved_ids,
        supporting_chunks = supporting,
        context_chunks = context_chunks,
        result_dict  = result,
    )

    # ── Build output record ───────────────────────────────────────────────────
    record: dict[str, Any] = {
        # Identity
        "question":       question,
        "ground_truth_answer":   ground_truth,
        "domain":         domain,
        "question_type":  question_type,
        "document_id":    item.get("document_id", ""),
        "OCR_document":            ocr_flag,
        "supporting_chunks": supporting,

        # Pipeline outputs
        "generated_answer": answer_str,
        "retrieved_ids":    retrieved_ids,
        "citations":        citations,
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
        "chunk_id":        item.get("chunk_id", ""),
        "chunk_type":      item.get("chunk_type", ""),
        "chunk_title":     item.get("chunk_title", ""),
        "metadata":        item.get("metadata", {}),
        "entities":        item.get("entities", []),
        "keywords":        item.get("keywords", []),
    }

    return record


# ─── MAIN ORCHESTRATOR ────────────────────────────────────────────────────────

def run_bulk_evaluation(
    eval_file_path: str | Path,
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
        Writes four files to results/:
          <experiment>_results.json
          <experiment>_results.csv
          <experiment>_results.xlsx
          <experiment>_summary.json

    CLI output:
        - Rich progress bar (question count + ETA) — NO answers printed.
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

    # ── Load eval file ────────────────────────────────────────────────────────
    try:
        items = _load_eval_file(eval_file_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        console.print(f"\n  [bold red]❌ Failed to load eval file:[/bold red] {e}")
        return

    total = len(items)
    if total == 0:
        console.print("\n  [yellow]⚠  Eval file contains no valid questions.[/yellow]")
        return

    # ── Derive experiment name from filename ──────────────────────────────────
    stem       = Path(eval_file_path).stem   # e.g. "E3_legal_eval"
    experiment = f"{config.EXPERIMENT_MODE}_{stem}"

    # ── Output directory ──────────────────────────────────────────────────────
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"\n  [bold cyan]🧪 Bulk Evaluation[/bold cyan]  "
        f"[dim]Experiment: {config.EXPERIMENT_MODE}  |  "
        f"Questions: {total}  |  K={k}[/dim]"
    )
    console.print(f"  [dim]Output → results/{experiment}_results.*[/dim]\n")

    per_question_results: list[dict] = []
    errors: list[dict] = []

    # ── Progress bar ──────────────────────────────────────────────────────────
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
            question = item.get("question", "").strip()

            # ── Run RAG pipeline as black box ──────────────────────────────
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
                logger.error(f"[Q{idx}] RAG pipeline error: {e}")
                errors.append({"index": idx, "question": question, "error": str(e)})
                # Record a null result so downstream metrics still run with empty values
                result = {
                    "question": question, "answer": "",
                    "sources": [], "retrieved": 0, "final": 0,
                }

            latency = time.perf_counter() - t0

            # ── Compute metrics ────────────────────────────────────────────
            try:
                record = _evaluate_item(item, result, latency, k=k)
            except Exception as e:
                logger.error(f"[Q{idx}] Metric computation error: {e}")
                record = {
                    "question": question,
                    "error":    str(e),
                    "latency_s": round(latency, 4),
                }

            per_question_results.append(record)
            progress.advance(task)

    # ── Write all output files ────────────────────────────────────────────────
    console.print("\n  [dim]Writing results...[/dim]")
    try:
        summary = write_results(
            experiment           = experiment,
            per_question_results = per_question_results,
            results_dir          = results_dir,
        )
    except Exception as e:
        console.print(f"\n  [bold red]❌ Failed to write results:[/bold red] {e}")
        logger.exception("write_results failed")
        return

    # ── Final summary ─────────────────────────────────────────────────────────
    agg   = summary.get("aggregate_metrics", {})
    f1    = agg.get("answer__token_f1__f1",     {}).get("mean")
    p_at_k = agg.get("retrieval__precision_at_k", {}).get("mean")
    lat   = agg.get("latency_s",                {}).get("mean")
    ebcs  = agg.get("reliability__ebcs",        {}).get("mean")

    console.print(
        f"\n  [bold green]✅ Evaluation complete[/bold green]  "
        f"[dim]{total} questions | {len(errors)} errors[/dim]"
    )
    console.print(f"\n  [bold]Quick Summary:[/bold]")
    console.print(f"    Token F1 (mean)    : {f1:.4f}"    if f1    is not None else "    Token F1 (mean)    : N/A")
    console.print(f"    Precision@{k} (mean): {p_at_k:.4f}" if p_at_k is not None else f"    Precision@{k} (mean): N/A")
    console.print(f"    EBCS (mean)        : {ebcs:.4f}"  if ebcs  is not None else "    EBCS (mean)        : N/A")
    console.print(f"    Latency (mean)     : {lat:.2f}s"  if lat   is not None else "    Latency (mean)     : N/A")
    console.print(f"\n  [dim]📁 Results saved to:[/dim]")
    console.print(f"    results/{experiment}_results.json")
    console.print(f"    results/{experiment}_results.csv")
    console.print(f"    results/{experiment}_results.xlsx")
    console.print(f"    results/{experiment}_summary.json")

    if errors:
        console.print(
            f"\n  [yellow]⚠  {len(errors)} question(s) encountered pipeline errors "
            f"— check logs for details.[/yellow]"
        )
