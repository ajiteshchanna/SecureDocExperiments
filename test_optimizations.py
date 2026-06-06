import sys
sys.path.insert(0, '.')

# Test 1: config imports
from config import (
    CHUNK_SIZE, CHUNK_OVERLAP, MAX_CONTEXT_CHARS, MIN_CHUNK_CHARS,
    FAISS_TOP_K, BM25_TOP_K, RERANKER_TOP_K,
    DEBUG_RETRIEVAL, RRF_K, EXPERIMENT_MODE
)
print(f"[OK] config: CHUNK_SIZE={CHUNK_SIZE}, MAX_CONTEXT_CHARS={MAX_CONTEXT_CHARS}, RRF_K={RRF_K}, DEBUG={DEBUG_RETRIEVAL}")

# Test 2: query_processor
from backend.query_processor import normalize_query, tokenize_for_bm25, debug_query_normalization
r = debug_query_normalization("What does Article-21 state?")
print(f"[OK] query_processor: {r}")

# Test 3: BM25 tokenizer fix
tokens = tokenize_for_bm25("Article-21 protection of life")
print(f"[OK] tokenizer: Article-21 tokens = {tokens}")
assert "article" in tokens, "FAIL: article not in tokens"
assert "21" in tokens, "FAIL: 21 not in tokens"
assert "article-21" in tokens, "FAIL: article-21 not in tokens"
print("[OK] All tokenizer assertions passed")

# Test 4: normalize_query
n1 = normalize_query("Art. 21")
n2 = normalize_query("Article-21")
n3 = normalize_query("Sec. 5")
print(f"  Art. 21       -> {n1!r}")
print(f"  Article-21    -> {n2!r}")
print(f"  Sec. 5        -> {n3!r}")
assert n1 == "Article 21", f"FAIL: expected 'Article 21' got {n1!r}"
assert n2 == "Article 21", f"FAIL: expected 'Article 21' got {n2!r}"
assert n3 == "Section 5",  f"FAIL: expected 'Section 5' got {n3!r}"
print("[OK] normalize_query assertions passed")

# Test 5: rag_pipeline imports
from backend.rag_pipeline import _rrf_merge, _build_context, build_bm25_index, clear_bm25_index
print("[OK] rag_pipeline imports: _rrf_merge, _build_context, build_bm25_index, clear_bm25_index")

# Test 6: RRF merge logic
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

doc_a = Document(page_content="Article 21 protection of life and liberty", metadata={"source": "const.pdf", "page": 10})
doc_b = Document(page_content="Fundamental rights article 19 freedom", metadata={"source": "const.pdf", "page": 8})
doc_c = Document(page_content="Article 21 no person shall be deprived", metadata={"source": "const.pdf", "page": 11})

sem_results = [(doc_a, 0.92), (doc_b, 0.75), (doc_c, 0.70)]
bm25_results = [(doc_c, 3.2), (doc_a, 2.8)]

merged = _rrf_merge(sem_results, bm25_results)
print(f"[OK] RRF merge: {len(merged)} results")
for doc, score in merged:
    print(f"     score={score:.5f}: {doc.page_content[:50]}")

# doc_a should rank highest (appears in both FAISS #1 and BM25 #2)
assert merged[0][0].page_content == doc_a.page_content or merged[0][0].page_content == doc_c.page_content, \
    "FAIL: RRF should rank doc_a or doc_c highest (both in both lists)"
print("[OK] RRF merge ranking assertions passed")

# Test 7: ingest legal separators
from backend.ingest import _LEGAL_SEPARATORS, chunk_documents
print(f"[OK] ingest: {len(_LEGAL_SEPARATORS)} separators loaded")
assert "\nArticle " in _LEGAL_SEPARATORS, "FAIL: Article separator missing"
assert "\nSection " in _LEGAL_SEPARATORS, "FAIL: Section separator missing"
print("[OK] Legal separator assertions passed")

print()
print("=== ALL TESTS PASSED ===")
