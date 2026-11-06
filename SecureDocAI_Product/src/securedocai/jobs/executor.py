"""
SecureDocAI — Background job executor contract (Phase 1).

Declares the interface for running background jobs so that later phases
(ingestion, index building, generation) can plug in concrete executors
without changing the job-service protocol.

The executor is responsible for:
- Receiving job callables and tracking them by job ID.
- Running them in a bounded thread or process pool.
- Forwarding cancellation signals to running callables.
- Capturing exceptions and mapping them to structured job errors.

Concrete implementations (ThreadPoolExecutor-based, ProcessPoolExecutor-based)
are added when Phase 4 introduces the actual KB management and ingestion jobs.
"""

from __future__ import annotations

import abc
from typing import Callable, Optional

from securedocai.domain.models import ProcessingJob


class JobExecutorProtocol(abc.ABC):
    """
    Submits and manages background processing jobs.

    This is a thin scheduling layer.  The concrete executor receives a callable
    (the job function) and the associated ProcessingJob, executes it
    asynchronously, and manages lifecycle bookkeeping.
    """

    @abc.abstractmethod
    def submit(
        self,
        job: ProcessingJob,
        fn: Callable[..., None],
        *args: object,
        **kwargs: object,
    ) -> None:
        """
        Schedule *fn* to run with *args* / *kwargs* as the body of *job*.

        The executor must:
        1. Transition *job* to RUNNING before calling *fn*.
        2. Transition *job* to COMPLETED on clean return.
        3. Transition *job* to FAILED (with error code/message) on exception.
        4. Honour cancellation requests at checkpoints inside *fn* (which
           must periodically call ``JobServiceProtocol.is_cancellation_requested``).

        Parameters
        ----------
        job:
            A ProcessingJob in QUEUED state.
        fn:
            Callable that performs the actual work.  Must accept
            ``job: ProcessingJob`` as its first positional argument.
        *args, **kwargs:
            Additional arguments forwarded to *fn*.
        """

    @abc.abstractmethod
    def shutdown(self, wait: bool = True) -> None:
        """
        Stop accepting new jobs and (if *wait*) drain running jobs.

        Called during application shutdown to ensure clean process exit
        on Windows, where abrupt process kills can leave FAISS files locked.
        """

    @abc.abstractmethod
    def active_count(self) -> int:
        """Return the number of currently executing (RUNNING) jobs."""

    @abc.abstractmethod
    def max_workers(self) -> int:
        """Return the configured maximum number of concurrent worker slots."""
