"""Product-owned local language-model generation services."""

from securedocai.generation.client import OllamaClient, OllamaClientProtocol
from securedocai.generation.service import ProductGenerationService

__all__ = ["OllamaClient", "OllamaClientProtocol", "ProductGenerationService"]
