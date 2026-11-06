"""Small, explicit migrations for persisted Knowledge Base metadata."""

from __future__ import annotations

from typing import Any

CURRENT_SCHEMA_VERSION = "1"


def migrate_kb_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Return metadata upgraded to the current schema without mutating input."""
    migrated = dict(payload)
    migrated.setdefault("schema_version", CURRENT_SCHEMA_VERSION)
    migrated.setdefault("document_count", 0)
    migrated.setdefault("last_error", None)
    return migrated
