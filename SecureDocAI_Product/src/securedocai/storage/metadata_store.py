"""Atomic persistence for Knowledge Base metadata and lifecycle state."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast

from securedocai.domain.errors import KnowledgeBaseNotFoundError, PathError
from securedocai.domain.models import KnowledgeBase, KnowledgeBaseStatus
from securedocai.storage.migrations import migrate_kb_metadata
from securedocai.storage.paths import ProductPaths


class MetadataStore:
    """Reads and atomically writes product-owned KB metadata files."""

    def __init__(self, paths: ProductPaths) -> None:
        self.paths = paths

    def save_kb(self, knowledge_base: KnowledgeBase) -> None:
        self.paths.ensure_kb(knowledge_base.kb_id)
        self._write_json(
            self.paths.kb_metadata_file(knowledge_base.kb_id),
            _jsonable(knowledge_base),
        )

    def load_kb(self, kb_id: str) -> KnowledgeBase:
        metadata_path = self.paths.kb_metadata_file(kb_id)
        if not metadata_path.is_file():
            raise KnowledgeBaseNotFoundError(kb_id)
        try:
            payload = migrate_kb_metadata(
                json.loads(metadata_path.read_text(encoding="utf-8"))
            )
            knowledge_base = _knowledge_base_from_json(payload)
            state_path = self.paths.kb_state_file(kb_id)
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                knowledge_base.status = KnowledgeBaseStatus(
                    state.get("status", knowledge_base.status.value)
                )
                knowledge_base.last_error = state.get(
                    "last_error", knowledge_base.last_error
                )
            return knowledge_base
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise PathError(
                str(metadata_path),
                "Knowledge Base metadata is missing or corrupted.",
            ) from exc

    def list_kbs(self) -> list[KnowledgeBase]:
        if not self.paths.knowledge_bases_root.exists():
            return []
        result: list[KnowledgeBase] = []
        for directory in sorted(self.paths.knowledge_bases_root.iterdir(), key=lambda p: p.name):
            if directory.is_dir() and (directory / "kb.json").is_file():
                result.append(self.load_kb(directory.name))
        return sorted(result, key=lambda item: (item.created_at, item.kb_id))

    def save_state(
        self,
        kb_id: str,
        status: KnowledgeBaseStatus,
        *,
        last_error: str | None = None,
        job_id: str | None = None,
        job_status: str | None = None,
    ) -> None:
        self.paths.kb_root(kb_id)
        if not self.paths.kb_metadata_file(kb_id).is_file():
            raise KnowledgeBaseNotFoundError(kb_id)
        payload = {
            "kb_id": kb_id,
            "status": status.value,
            "last_error": last_error,
            "job_id": job_id,
            "job_status": job_status,
        }
        self._write_json(self.paths.kb_state_file(kb_id), payload)

    def load_state(self, kb_id: str) -> dict[str, Any]:
        state_path = self.paths.kb_state_file(kb_id)
        if not state_path.is_file():
            raise KnowledgeBaseNotFoundError(kb_id)
        return json.loads(state_path.read_text(encoding="utf-8"))

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent, text=True
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except OSError as exc:
            raise PathError(str(path), "Could not atomically persist metadata.") from exc
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def _jsonable(value: object) -> object:
    if is_dataclass(value):
        return _jsonable(asdict(cast(Any, value)))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _knowledge_base_from_json(payload: dict[str, Any]) -> KnowledgeBase:
    return KnowledgeBase(
        kb_id=str(payload["kb_id"]),
        name=str(payload["name"]),
        status=KnowledgeBaseStatus(payload.get("status", KnowledgeBaseStatus.EMPTY.value)),
        created_at=datetime.fromisoformat(payload["created_at"]),
        updated_at=datetime.fromisoformat(payload["updated_at"]),
        schema_version=str(payload.get("schema_version", "1")),
        document_count=int(payload.get("document_count", 0)),
        last_error=payload.get("last_error"),
    )
