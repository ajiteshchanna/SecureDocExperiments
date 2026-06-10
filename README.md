#  SecureDocAI

**Fully Offline, CLI-Based Document Intelligence System**  
Powered by Small Language Models (SLM) + Retrieval-Augmented Generation (RAG)

----

## 🧪 Experiment Framework

SecureDocAI is structured as a **reproducible research framework**. A single `EXPERIMENT_MODE` flag in `config.py` selects the active pipeline configuration. All feature code is always present — flags simply enable/disable stages at runtime. No code is deleted between experiments.

### Experiment Configurations

| ID | Name | BM25 | Reranker | Mistral | Confidence | Vector DB |
|----|------|:----:|:--------:|:-------:|:----------:|:---------:|
| **E1** | Baseline – FAISS + Phi3 only | ❌ | ❌ | ❌ | ❌ | FAISS |
| **E2** | Hybrid Retrieval | ✅ | ❌ | ❌ | ❌ | FAISS |
| **E3** | Dual Model + CrossEncoder Reranking | ✅ | CrossEncoder | ✅ | ❌ | FAISS |
| **E4** | Full Pipeline – EBCS Confidence | ✅ | CrossEncoder | ✅ | ✅ | FAISS |
| **E5** | BGE Reranker Evaluation | ✅ | **BGE** | ✅ | ✅ | FAISS |
| **E6** | No-Reranker Ablation Study | ✅ | **None** | ✅ | ✅ | FAISS |
| **E7** | Qdrant Vector DB Evaluation | ✅ | CrossEncoder | ✅ | ✅ | **Qdrant** |

### Switching Experiments

**Option A — Edit `config.py`** (permanent):
```python
# config.py
EXPERIMENT_MODE = "E5"   # Change to E1, E2, E3, E4, E5, E6, or E7
```

**Option B — CLI flag** (session-only override):
```bash
python main.py --experiment E5
python main.py --experiment E7 --backend ollama
```

---

## 🎯 What It Does

SecureDocAI lets organizations ingest private documents (PDF, DOCX, TXT) and ask natural language questions — with accurate, context-grounded answers and full source citations — **without any internet connection or cloud API**.

---

## 🧠 Architecture

### E1 — Baseline Pipeline (Current Default)

```
User Query
  ↓
Embedding (all-MiniLM-L6-v2)
  ↓
FAISS Semantic Search (Top-6)
  ↓
Context Construction
  ↓
Phi3 via Ollama
  ↓
{"question": "", "answer": "", "sources": []}
```

### E5 — BGE Reranker Evaluation

```
User Query
  ↓
Embedding (all-MiniLM-L6-v2)
  ↓
Hybrid Retrieval: FAISS (Top-6) + BM25 (Top-4)
  ↓
Merge + Deduplicate
  ↓
BGE Rerank (BAAI/bge-reranker-base, Top-4)   ← replaces CrossEncoder
  ↓
Context Construction
  ↓
Dual SLM Generation (Phi3 + Mistral via Ollama)
  ↓
EBCS Confidence Scoring
  ↓
{"experiment": "E5", "question": "", "answer": "", "sources": [], "confidence_level": "HIGH"}
```

### E6 — No-Reranker Ablation Study

```
User Query
  ↓
Embedding (all-MiniLM-L6-v2)
  ↓
Hybrid Retrieval: FAISS (Top-6) + BM25 (Top-4)
  ↓
Merge + Deduplicate
  ↓
[RERANKER BYPASSED — ablation study]          ← skip entirely
  ↓
Context Construction (top merged docs)
  ↓
Dual SLM Generation (Phi3 + Mistral via Ollama)
  ↓
EBCS Confidence Scoring
  ↓
{"experiment": "E6", "question": "", "answer": "", "sources": [], "confidence_level": "MEDIUM"}
```

### E7 — Qdrant Vector DB Evaluation

```
User Query
  ↓
Embedding (all-MiniLM-L6-v2)
  ↓
Hybrid Retrieval: Qdrant (Top-6) + BM25 (Top-4)  ← Qdrant replaces FAISS
  ↓
Merge + Deduplicate
  ↓
CrossEncoder Rerank (ms-marco-MiniLM-L-6-v2, Top-4)
  ↓
Context Construction
  ↓
Dual SLM Generation (Phi3 + Mistral via Ollama)
  ↓
EBCS Confidence Scoring
  ↓
{"experiment": "E7", "question": "", "answer": "", "sources": [], "confidence_level": "HIGH"}
```

### E4 — Full Pipeline (All Features Active)

```
User Query
  ↓
Embedding (all-MiniLM-L6-v2)
  ↓
Hybrid Retrieval:
  ├── Semantic Search (FAISS, Top-6)
  └── Keyword Search  (BM25,  Top-4)
  ↓
Merge + Deduplicate
  ↓
Re-rank (CrossEncoder: ms-marco-MiniLM-L-6-v2, Top-4)
  ↓
Context Construction
  ↓
Dual SLM Generation (Phi3 + Mistral via Ollama)
  ↓
EBCS Confidence Scoring
  ↓
{"experiment": "E4", "question": "", "answer": "", "sources": [], "confidence_level": "HIGH"}
```

---

## 📁 Project Structure

```
SecureDocAI/
├── main.py                  # CLI entry point (experiment-aware)
├── test.py                  # Full test suite
├── config.py                # Centralized configuration + experiment registry
├── requirements.txt
│
├── backend/
│   ├── __init__.py
│   ├── ingest.py            # Document loading & chunking
│   ├── embeddings.py        # HuggingFace embedding model
│   ├── vectorstore.py       # FAISS CRUD operations
│   ├── rag_pipeline.py      # Experiment-gated retrieval + generation pipeline
│   └── slm_handler.py       # Experiment-aware SLM: Ollama or Transformers backends
│
├── finetuning/
│   ├── __init__.py
│   ├── config.py            # LoRA/training configuration
│   ├── model_loader.py      # Base model + adapter loading
│   ├── train_lora.py        # LoRA fine-tuning script
│   └── dataset/
│       └── train.json       # Sample Q&A training data
│
├── data/
│   ├── raw_docs/            # Input documents
│   ├── vector_db/           # FAISS index
│   └── q_n_a/               # Saved Q&A JSON outputs (prefixed by experiment ID)
│
└── models/
    └── lora_adapters/       # Saved LoRA adapter weights
```

---

## ⚙️ Setup

### 1. Clone / create project
```bash
cd SecureDocAI
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup SLM backend (choose one)

**Option A — Ollama (recommended)**
```bash
# Install Ollama: https://ollama.ai/download
ollama serve          # Start Ollama server
ollama pull phi3      # Required for E1, E2, E3, E4

# Also pull for E3/E4 dual-model experiments:
# ollama pull mistral
```

**Option B — Transformers (no extra install)**
```python
# In config.py, set:
SLM_BACKEND = "transformers"
TRANSFORMERS_MODEL_NAME = "microsoft/phi-2"
```
The model downloads automatically on first run (~2GB).

---

## 🚀 Running the CLI

```bash
# Default experiment (as set in config.py — change EXPERIMENT_MODE)
python main.py

# Override experiment at runtime
python main.py --experiment E1   # Baseline
python main.py --experiment E2   # + BM25
python main.py --experiment E3   # + Reranker + Mistral
python main.py --experiment E4   # + EBCS Confidence
python main.py --experiment E5   # BGE Reranker (vs CrossEncoder)
python main.py --experiment E6   # No reranker ablation
python main.py --experiment E7   # Qdrant vector DB

# Combine flags
python main.py --experiment E5 --backend ollama
```

### CLI Menu

```
╔══════════════════════════════════════════════════════════╗
║              SecureDocAI v2.0.0                          ║
║        Fully Offline Document Intelligence | SLM + RAG   ║
║                   🔒 100% Offline & Private               ║
╚══════════════════════════════════════════════════════════╝

  🧪 Experiment: [E1] Baseline – FAISS + Phi3 only
  Index: ✓  |  SLM: ✓  |  Chunks: 158
  BM25:✗  |  Rerank:✗  |  Confidence:✗  |  Mistral:✗

  ────────────────────────────────────────────────────────
    1. Upload Document
    2. Process All Documents
    3. Ask Question
    4. System Status
    5. Exit
  ────────────────────────────────────────────────────────
```

### Example Flow (E1 Baseline)

```
▶ Select option: 3

  ASK A QUESTION  [E1: Baseline – FAISS + Phi3 only]
  Model: phi3  |  Experiment: E1  |  Indexed chunks: 158
  Pipeline: FAISS→Phi3

  🔍 [1/2] Semantic search (FAISS)...
  🤖 Generating answer (Experiment E1)...

  ┌─────────────────────────────────────────────────────────┐
  │  ANSWER  (E1)                                           │
  │                                                         │
  │  Article 21 guarantees the right to life and personal   │
  │  liberty...                                             │
  └─────────────────────────────────────────────────────────┘

  📎 SOURCES
    • constitution.pdf  (Page 12)

  Retrieved: 6 | Time: 3.2s
  💾 Saved → E1_qna_20260520_151800_What_does_Article_21_.json
```

---

## 📄 Output JSON Format

### E1 / E2 Output
```json
{
    "experiment": "E1",
    "question": "What does Article 21 guarantee?",
    "answer": "Article 21 guarantees the right to life and personal liberty...",
    "sources": [
        {"source": "constitution.pdf", "page": 12},
        {"source": "constitution.pdf", "page": 15}
    ]
}
```

### E4 Output (adds confidence fields)
```json
{
    "experiment": "E4",
    "question": "What does Article 21 guarantee?",
    "answer": "Article 21 guarantees the right to life and personal liberty...",
    "sources": [
        {"source": "constitution.pdf", "page": 12}
    ],
    "confidence": 0.8732,
    "confidence_percentage": 87.3,
    "confidence_level": "HIGH"
}
```

---

## ⚙️ Configuration Reference

### Experiment Flags (auto-resolved from `EXPERIMENT_MODE`)

| Flag | Type | Values | Description |
|------|------|--------|-------------|
| `EXPERIMENT_MODE` | `str` | `"E1"`–`"E7"` | Active experiment |
| `USE_BM25` | `bool` | — | Enable BM25 keyword retrieval |
| `USE_RERANKER` | `bool` | — | Enable reranking stage |
| `USE_MISTRAL` | `bool` | — | Enable Mistral as secondary model |
| `USE_CONFIDENCE` | `bool` | — | Enable EBCS confidence scoring |
| `RERANKER_TYPE` | `str` | `"crossencoder"` \| `"bge"` \| `"none"` | Active reranker backend |
| `VECTOR_DB` | `str` | `"faiss"` \| `"qdrant"` | Active vector database backend |
| `ACTIVE_MODEL` | `str` | `"phi3"` \| `"phi3+mistral"` | Model identifier |

### Core Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 800 | Characters per chunk |
| `CHUNK_OVERLAP` | 150 | Overlap between chunks |
| `FAISS_TOP_K` | 6 | Semantic search candidates |
| `BM25_TOP_K` | 4 | Keyword search candidates |
| `RERANKER_TOP_K` | 4 | Final chunks after re-ranking |
| `SLM_BACKEND` | `"ollama"` | `"ollama"` or `"transformers"` |
| `OLLAMA_MODEL` | `"phi3"` | Ollama model name |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Embedding model |

---

## 🧪 Testing

```bash
# Full test suite
python test.py

# Skip slow model loading
python test.py --quick

# Test specific component
python test.py --component ingest
python test.py --component retrieval
python test.py --component pipeline
```

---

## 🧠 Optional: LoRA Fine-tuning

Fine-tune the SLM's *behavior* (not its knowledge — RAG handles that).

```bash
# Add training examples to:
finetuning/dataset/train.json

# Train
python -m finetuning.train_lora

# Or with custom dataset:
python -m finetuning.train_lora --dataset my_data.json
```

**Training data format:**
```json
[
  {
    "instruction": "What is habeas corpus?",
    "context": "Habeas corpus is a legal writ...",
    "response": "Habeas corpus is a fundamental protection..."
  }
]
```

---

## 🔒 Privacy Guarantees

- ✅ No API calls — all inference is local
- ✅ No data leaves your machine
- ✅ No telemetry or logging to external services
- ✅ FAISS indices stored on local filesystem
- ✅ Models downloaded once and cached locally
- ✅ Windows, macOS, Linux compatible

---

## 🛠️ Troubleshooting

**Ollama not found:**
```
Cannot reach Ollama at http://localhost:11434
```
→ Run `ollama serve` in a separate terminal, then `ollama pull phi3`.

**Out of memory:**
→ Use `tinyllama` instead of `phi3`: set `OLLAMA_MODEL = "tinyllama"` in `config.py`.

**FAISS not found:**
→ Run `pip install faiss-cpu`

**BM25 warnings (E2–E7):**
→ Run `pip install rank-bm25`

**BGE reranker not loading (E5):**
→ The BGE reranker uses `sentence-transformers` (already installed).
→ On first run it will download `BAAI/bge-reranker-base` (~1.1GB) — set `TRANSFORMERS_OFFLINE=0` in config.py for the first run.

**Qdrant issues (E7):**
→ Run `pip install qdrant-client`
→ Qdrant runs fully offline — no Docker or network required.
→ Data stored at `data/qdrant_db/` in persistent mode.
→ Switch to memory mode: set `QDRANT_MODE = "memory"` in config.py (data lost on restart).
