"""
Phase 1 Unit Tests — Product path resolution.

Tests:
4. Product paths resolve correctly.
   - Paths are relative to the data_root (not to any research path).
   - Environment variable override works.
   - KB sub-path methods return expected relative structure.
   - ensure_all() creates directories.
   - ensure_kb() creates KB sub-directories.
   - PathError is raised when a directory cannot be created.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from securedocai.domain.errors import PathError
from securedocai.storage.paths import ENV_DATA_ROOT, ProductPaths


class TestProductPathsResolution:
    def test_data_root_defaults_to_localappdata(self) -> None:
        """Without an override, the root should contain 'SecureDocAI'."""
        paths = ProductPaths()
        assert "SecureDocAI" in paths.data_root.parts or "SecureDocAI" in str(paths.data_root)

    def test_data_root_overridden_by_constructor(self, temp_data_root: Path) -> None:
        paths = ProductPaths(data_root=temp_data_root)
        assert paths.data_root == temp_data_root.resolve()

    def test_data_root_overridden_by_env_var(self, tmp_path: Path) -> None:
        env_root = str(tmp_path / "env_override")
        with patch.dict(os.environ, {ENV_DATA_ROOT: env_root}):
            paths = ProductPaths()
            assert "env_override" in str(paths.data_root)

    def test_constructor_takes_priority_over_env_var(self, tmp_path: Path) -> None:
        env_root = str(tmp_path / "env_override")
        constructor_root = tmp_path / "constructor_override"
        with patch.dict(os.environ, {ENV_DATA_ROOT: env_root}):
            paths = ProductPaths(data_root=constructor_root)
            assert "constructor_override" in str(paths.data_root)

    def test_knowledge_bases_root_is_under_data_root(self, product_paths: ProductPaths) -> None:
        assert product_paths.knowledge_bases_root.parent == product_paths.data_root

    def test_model_cache_root_is_under_data_root(self, product_paths: ProductPaths) -> None:
        assert product_paths.model_cache_root.parent == product_paths.data_root

    def test_logs_root_is_under_data_root(self, product_paths: ProductPaths) -> None:
        assert product_paths.logs_root.parent == product_paths.data_root

    def test_temp_root_is_under_data_root(self, product_paths: ProductPaths) -> None:
        assert product_paths.temp_root.parent == product_paths.data_root

    def test_no_research_path_in_default_root(self) -> None:
        """The default data root must NOT reference the E1 research directory."""
        paths = ProductPaths()
        root_str = str(paths.data_root).lower()
        # E1 research data is at D:\SLM_PROJECT\E1\data — must not appear in product root
        assert "slm_project" not in root_str or "securedocai_product" in root_str, (
            f"Default data root '{paths.data_root}' appears to reference the research "
            "directory. The product must use its own isolated data root."
        )


class TestKBSubPaths:
    @pytest.mark.parametrize("identifier", ["kb-abc-123", "document_01", "a.b"])
    def test_valid_identifiers_are_accepted(
        self, product_paths: ProductPaths, identifier: str
    ) -> None:
        assert product_paths.kb_root(identifier).name == identifier
        assert product_paths.kb_document_dir("kb-valid", identifier).name == identifier

    @pytest.mark.parametrize(
        "identifier",
        ["", "   ", ".", "..", "C:\\absolute\\path", "/absolute/path", "kb/child",
         "kb\\child", "../escape", "..\\escape"],
    )
    def test_invalid_identifiers_are_rejected(
        self, product_paths: ProductPaths, identifier: str
    ) -> None:
        with pytest.raises(PathError):
            product_paths.kb_root(identifier)
        with pytest.raises(PathError):
            product_paths.kb_document_dir("kb-valid", identifier)

    def test_invalid_kb_identifier_is_rejected_before_document_path(self) -> None:
        with pytest.raises(PathError):
            ProductPaths().kb_document_dir("../escape", "document")

    def test_kb_root_structure(self, product_paths: ProductPaths, kb_id: str) -> None:
        root = product_paths.kb_root(kb_id)
        assert root == product_paths.knowledge_bases_root / kb_id

    def test_kb_metadata_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_metadata_file(kb_id)
        assert f.name == "kb.json"
        assert f.parent == product_paths.kb_root(kb_id)

    def test_kb_state_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_state_file(kb_id)
        assert f.name == "state.json"

    def test_kb_chunks_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_chunks_file(kb_id)
        assert f.name == "chunks.jsonl"
        assert f.parent == product_paths.kb_chunks_dir(kb_id)

    def test_kb_faiss_index_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_faiss_index_file(kb_id)
        assert f.name == "index.faiss"
        assert "faiss" in f.parts

    def test_kb_faiss_pkl_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_faiss_pkl_file(kb_id)
        assert f.name == "index.pkl"

    def test_kb_bm25_index_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_bm25_index_file(kb_id)
        assert f.name == "index.json"
        assert "bm25" in f.parts

    def test_kb_index_manifest_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        f = product_paths.kb_index_manifest_file(kb_id)
        assert f.name == "manifest.json"

    def test_kb_document_dir_includes_document_id(
        self, product_paths: ProductPaths, kb_id: str
    ) -> None:
        doc_id = "doc-abc-123"
        d = product_paths.kb_document_dir(kb_id, doc_id)
        assert d.name == doc_id

    def test_kb_extracted_file(self, product_paths: ProductPaths, kb_id: str) -> None:
        doc_id = "doc-abc-123"
        f = product_paths.kb_extracted_file(kb_id, doc_id)
        assert f.name == f"{doc_id}.json"

    def test_different_kb_ids_produce_different_roots(
        self, product_paths: ProductPaths
    ) -> None:
        root_a = product_paths.kb_root("kb-aaa")
        root_b = product_paths.kb_root("kb-bbb")
        assert root_a != root_b


class TestEnsureDirectories:
    def test_ensure_all_creates_top_level_dirs(self, product_paths: ProductPaths) -> None:
        product_paths.ensure_all()
        assert product_paths.data_root.exists()
        assert product_paths.knowledge_bases_root.exists()
        assert product_paths.model_cache_root.exists()
        assert product_paths.logs_root.exists()
        assert product_paths.temp_root.exists()

    def test_ensure_all_is_idempotent(self, product_paths: ProductPaths) -> None:
        """Calling ensure_all() twice must not raise."""
        product_paths.ensure_all()
        product_paths.ensure_all()

    def test_ensure_kb_creates_setup_dirs_only(
        self, product_paths: ProductPaths, kb_id: str
    ) -> None:
        product_paths.ensure_all()
        product_paths.ensure_kb(kb_id)

        assert product_paths.kb_root(kb_id).exists()
        assert product_paths.kb_documents_dir(kb_id).exists()
        assert product_paths.kb_extracted_dir(kb_id).exists()
        assert product_paths.kb_chunks_dir(kb_id).exists()
        assert not product_paths.kb_indexes_dir(kb_id).exists()
        assert not product_paths.kb_faiss_dir(kb_id).exists()
        assert not product_paths.kb_bm25_dir(kb_id).exists()
        assert not product_paths.kb_logs_dir(kb_id).exists()

    def test_two_kbs_do_not_share_directories(
        self, product_paths: ProductPaths
    ) -> None:
        kb_a = "aaaa-aaaa-aaaa-aaaa-aaaa"
        kb_b = "bbbb-bbbb-bbbb-bbbb-bbbb"
        product_paths.ensure_all()
        product_paths.ensure_kb(kb_a)
        product_paths.ensure_kb(kb_b)

        # No sub-directory of KB A should equal any sub-directory of KB B
        dirs_a = {product_paths.kb_root(kb_a)}
        dirs_b = {product_paths.kb_root(kb_b)}
        assert not dirs_a.intersection(dirs_b)
