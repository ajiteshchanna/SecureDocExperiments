"""
SecureDocAI — jobs package.
"""

from securedocai.jobs.executor import JobExecutorProtocol
from securedocai.jobs.progress import JobProgressEvent

__all__ = ["JobExecutorProtocol", "JobProgressEvent"]
