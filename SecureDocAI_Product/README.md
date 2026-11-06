# SecureDocAI

**Offline, local document-intelligence for Windows.**

SecureDocAI lets you create local Knowledge Bases from PDF, DOCX, and TXT documents
and ask questions against them. All document text, chunks, indexes, model calls, and
answers remain on your machine — no cloud API is ever contacted during normal operation.

## Architecture overview

The product is built on the validated E5 pipeline:

```
Document → extraction / OCR fallback → legal-aware chunking
         → all-MiniLM-L6-v2 embeddings → FAISS (top-6) + BM25 (top-4)
         → RRF merge → BGE reranking (top-4)
         → Phi-3 + Mistral generation → EBCS confidence → answer + citations
```

The algorithm is **frozen**. No experiment flags, no runtime switching.

## Project layout

```
SecureDocAI_Product/
├── IMPLEMENTATION_PLAN.md
├── pyproject.toml
├── README.md
├── src/
│   └── securedocai/          # Installable product package
│       ├── domain/           # Core data models and errors
│       ├── core/              # Persistent Knowledge Base lifecycle services
│       ├── app/              # Application service contracts
│       ├── ingestion/         # Explicit-file extraction and corpus persistence
│       ├── storage/           # Product paths and metadata persistence
│       └── jobs/              # Background job contracts
└── tests/
    ├── unit/
    └── integration/
```

## Development phases

See `IMPLEMENTATION_PLAN.md` for the full phase breakdown.

Phase 1 established the product skeleton:
- Typed domain models (KnowledgeBase, Document, Chunk, Source, Answer, Job)
- Application service interfaces
- Product-owned path abstraction
- Phase-1 test suite

Phase 2 establishes the product runtime foundation:
- Frozen E5 configuration with no experiment switching
- Validated runtime settings and development environment overrides
- Product-owned rotating file logging
- Runtime path and model-cache metadata without loading models

Phase 3 establishes explicit-file ingestion and canonical KB corpus creation:
- PDF, DOCX, and TXT validation and extraction
- Product-side OCR fallback and legal-aware 800/150 chunking
- Atomic document, extraction, and chunk persistence

Phase 4 establishes persistent Knowledge Base management:
- Isolated create, select, list, rename, and delete operations
- Atomic KB metadata and lifecycle state
- Restart-safe status and processing-job state

Phase 5 establishes product-owned retrieval indexing and querying:
- Per-KB FAISS and persisted BM25 indexes
- Corpus fingerprints and compatibility manifests
- Hybrid RRF retrieval with lazy local embedding and BGE model loading
- Stale-index detection and typed retrieval contracts

The local generation layer establishes the provider boundary for the later
dual-model workflow:
- Product-owned Ollama client restricted to the local runtime
- Bounded grounded prompts built from typed `RetrievedChunk` values
- Independent Phi-3 and Mistral outputs returned in the existing `Answer`
  contract with no answer selection
- Explicit availability, timeout, malformed-response, and partial-failure
  handling

Ollama and the Phi-3/Mistral model files are provisioned separately; the
product does not install or download them automatically.

## Core smoke test

From the product directory, run the temporary interactive CLI:

```powershell
python smoke_cli.py
```

It uses the existing ingestion, FAISS/BM25 indexing, retrieval, reranking,
Phase 8 confidence/citation services, and local Ollama generation services.
It does not download models. Type `:q` at the document or question prompt to
exit. This entry point is for manual validation before the desktop UI and can
be removed later without changing the product services.

## Requirements

- Python 3.11+
- Retrieval dependencies are isolated in the optional `retrieval` extra

## Setup

```powershell
cd SecureDocAI_Product
pip install -e ".[dev]"
pip install -e ".[retrieval]"
pytest tests/
```
