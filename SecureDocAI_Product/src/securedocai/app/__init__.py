"""
SecureDocAI — app package.
"""

from securedocai.app.service import (
    GenerationServiceProtocol,
    IngestionServiceProtocol,
    JobServiceProtocol,
    KnowledgeBaseServiceProtocol,
    RAGServiceProtocol,
    RetrievalServiceProtocol,
)

__all__ = [
    "GenerationServiceProtocol",
    "IngestionServiceProtocol",
    "JobServiceProtocol",
    "KnowledgeBaseServiceProtocol",
    "RAGServiceProtocol",
    "RetrievalServiceProtocol",
]
