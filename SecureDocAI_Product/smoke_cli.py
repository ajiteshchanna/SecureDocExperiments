"""Temporary interactive smoke-test entry point for SecureDocAI Product."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from securedocai.core.knowledge_base import KnowledgeBaseService  # noqa: E402
from securedocai.core.rag_pipeline import ProductRAGService  # noqa: E402
from securedocai.domain.errors import SecureDocAIError  # noqa: E402
from securedocai.domain.models import KnowledgeBase, ProcessingJob  # noqa: E402
from securedocai.generation.service import ProductGenerationService  # noqa: E402
from securedocai.ingestion.service import ProductIngestionService  # noqa: E402
from securedocai.retrieval.service import ProductRetrievalService  # noqa: E402
from securedocai.storage.paths import ProductPaths  # noqa: E402

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


@dataclass
class SmokeServices:
    paths: ProductPaths
    knowledge_bases: KnowledgeBaseService
    ingestion: ProductIngestionService
    retrieval: ProductRetrievalService
    rag: ProductRAGService


def build_services(data_root: Path | None = None) -> SmokeServices:
    """Construct the existing product services for the smoke session."""
    paths = ProductPaths(data_root=data_root)
    knowledge_bases = KnowledgeBaseService(paths)
    ingestion = ProductIngestionService(paths)
    retrieval = ProductRetrievalService(paths)
    generation = ProductGenerationService()
    rag = ProductRAGService(knowledge_bases, retrieval, generation)
    return SmokeServices(paths, knowledge_bases, ingestion, retrieval, rag)


def run_session(
    services: SmokeServices,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    """Run one document-ingestion and interactive-query smoke session."""
    output_fn("SecureDocAI Product core smoke test")
    output_fn(f"Product data root: {services.paths.data_root}")
    output_fn(f"Embedding model directory: {services.paths.embedding_model_dir}")
    output_fn(f"Reranker model directory: {services.paths.reranker_model_dir}")

    document_path = _prompt_document(input_fn, output_fn)
    if document_path is None:
        return 0
    knowledge_base = _choose_knowledge_base(services, input_fn, output_fn)
    if knowledge_base is None:
        return 0

    job = ProcessingJob.create(knowledge_base.kb_id, "smoke_test")
    try:
        output_fn("[1/3] Ingesting document, extracting text/OCR, and chunking...")
        documents = services.ingestion.ingest(
            knowledge_base.kb_id,
            [document_path],
            job=job,
        )
        output_fn(
            f"      Ingestion complete: {len(documents)} document(s), "
            f"{sum(document.chunk_count or 0 for document in documents)} chunk(s)."
        )
        output_fn("[2/3] Building FAISS and BM25 indexes...")
        build_result = services.retrieval.build_indexes(knowledge_base.kb_id)
        output_fn(
            f"      Indexing complete: {build_result.chunk_count} chunk(s), "
            f"embedding dimension {build_result.embedding_dimension}."
        )
        ready = services.knowledge_bases.get(knowledge_base.kb_id)
        if not ready.is_queryable:
            output_fn(f"ERROR: Knowledge Base is not READY (status: {ready.status.value}).")
            return 1
        output_fn("[3/3] Knowledge Base is READY. Enter questions, or type :q to exit.")
    except SecureDocAIError as exc:
        output_fn(f"ERROR [{exc.error_code}]: {exc.message}")
        return 1
    except Exception as exc:
        output_fn(f"ERROR during processing: {type(exc).__name__}: {exc}")
        return 1

    _question_loop(services, knowledge_base.kb_id, input_fn, output_fn)
    return 0


def _prompt_document(input_fn: InputFn, output_fn: OutputFn) -> Path | None:
    while True:
        value = input_fn("Document path (.pdf/.docx/.txt), or :q to exit: ").strip()
        if value == ":q":
            return None
        path = Path(value).expanduser()
        if path.is_file() and path.suffix.lower() in {".pdf", ".docx", ".txt"}:
            return path
        output_fn("Please provide an existing PDF, DOCX, or TXT file.")


def _choose_knowledge_base(
    services: SmokeServices,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> KnowledgeBase | None:
    knowledge_bases = services.knowledge_bases.list_all()
    if knowledge_bases:
        output_fn("Existing Knowledge Bases:")
        for index, knowledge_base in enumerate(knowledge_bases, start=1):
            output_fn(
                f"  {index}. {knowledge_base.name} "
                f"[{knowledge_base.status.value}] ({knowledge_base.kb_id})"
            )
        selection = input_fn("Select a number, or type 'new' (':q' exits): ").strip()
        if selection == ":q":
            return None
        if selection.lower() != "new":
            try:
                selected = knowledge_bases[int(selection) - 1]
            except (ValueError, IndexError):
                output_fn("Invalid Knowledge Base selection.")
                return _choose_knowledge_base(services, input_fn, output_fn)
            output_fn(f"Selected Knowledge Base: {selected.name}")
            return selected
    name = input_fn("New Knowledge Base name (':q' exits): ").strip()
    if name == ":q":
        return None
    try:
        created = services.knowledge_bases.create(name)
    except SecureDocAIError as exc:
        output_fn(f"ERROR [{exc.error_code}]: {exc.message}")
        return None
    output_fn(f"Created Knowledge Base: {created.name} ({created.kb_id})")
    return created


def _question_loop(
    services: SmokeServices,
    kb_id: str,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    while True:
        question = input_fn("\nQuestion (:q to exit): ").strip()
        if question == ":q":
            output_fn("Smoke test finished.")
            return
        if not question:
            output_fn("Question must not be empty.")
            continue
        try:
            answer = services.rag.query(kb_id, question)
        except SecureDocAIError as exc:
            output_fn(f"ERROR [{exc.error_code}]: {exc.message}")
            continue
        except Exception as exc:
            output_fn(f"ERROR during query: {type(exc).__name__}: {exc}")
            continue
        output_fn("\n--- Phi-3 output ---")
        output_fn(answer.phi3_answer or "[Phi-3 unavailable]")
        output_fn("\n--- Mistral output ---")
        output_fn(answer.mistral_answer or "[Mistral unavailable]")
        output_fn("\n--- Evidence confidence ---")
        if answer.confidence_unavailable:
            output_fn("Unavailable: no positive normalized BGE scores.")
        else:
            output_fn(f"{answer.confidence_score:.1f}% ({answer.confidence_level.value})")
        output_fn("\n--- Citations ---")
        for source in answer.sources:
            page = f"page {source.page}" if source.page is not None else "page unavailable"
            output_fn(
                f"{source.final_rank}. {source.display_filename}, {page}, "
                f"chunk {source.chunk_id}, method={source.extraction_method.value}, "
                f"score={source.normalized_bge_score:.3f}"
            )
            output_fn(f"   {source.evidence_preview}")


if __name__ == "__main__":
    raise SystemExit(run_session(build_services()))
