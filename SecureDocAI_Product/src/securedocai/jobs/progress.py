"""
SecureDocAI — Background job progress contract (Phase 1).

Declares typed progress event structures for background jobs so the UI can
subscribe to job updates without coupling to executor internals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from securedocai.domain.models import JobStatus


@dataclass(frozen=True)
class JobProgressEvent:
    """
    A snapshot of a job's current execution state.

    These events are emitted by the executor and consumed by the UI progress
    subscriber.  They are immutable (frozen dataclass) so they can safely
    cross thread boundaries without shared-state concerns.
    """

    job_id: str
    kb_id: str
    job_type: str
    status: JobStatus

    current_item: int = 0
    total_items: int = 0
    stage: str = ""

    error_code: Optional[str] = None
    error_message: Optional[str] = None

    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def progress_fraction(self) -> Optional[float]:
        """Completion fraction [0.0, 1.0] or None when total is unknown."""
        if self.total_items > 0:
            return min(self.current_item / self.total_items, 1.0)
        return None

    @property
    def is_terminal(self) -> bool:
        """True when the event represents a final job state."""
        return self.status in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        )
