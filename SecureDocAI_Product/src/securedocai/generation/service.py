"""Typed dual-model local generation service."""

from __future__ import annotations

from securedocai.config import ProductSettings
from securedocai.domain.errors import GenerationError, JobCancelledError, ModelError
from securedocai.domain.models import Answer, JobStatus, ProcessingJob, RetrievedChunk
from securedocai.generation.client import OllamaClient, OllamaClientProtocol
from securedocai.generation.prompt import build_prompt


class ProductGenerationService:
    """Generate independent Phi-3 and Mistral answers from identical context."""

    def __init__(
        self,
        settings: ProductSettings | None = None,
        client: OllamaClientProtocol | None = None,
    ) -> None:
        self.settings = settings or ProductSettings.from_env()
        self.settings.validate()
        self.client = client or OllamaClient(
            self.settings.ollama_base_url,
            timeout_seconds=self.settings.generation_timeout_seconds,
            temperature=self.settings.generation_temperature,
            max_tokens=self.settings.generation_max_tokens,
        )

    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        job: ProcessingJob | None = None,
    ) -> Answer:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if not context:
            raise ValueError("At least one retrieved chunk is required.")
        kb_ids = {chunk.kb_id for chunk in context}
        if len(kb_ids) != 1:
            raise ValueError("Retrieved context must belong to one Knowledge Base.")
        prompt = build_prompt(query, context, self.settings.generation_context_chars)
        outputs: dict[str, str | None] = {"phi3": None, "mistral": None}
        failures: dict[str, str] = {}
        for model_name, enabled in (
            (self.settings.ollama_phi3_model, self.settings.enable_phi3),
            (self.settings.ollama_mistral_model, self.settings.enable_mistral),
        ):
            if not enabled:
                continue
            if job is not None and job.status is JobStatus.CANCELLING:
                raise JobCancelledError(job.job_id)
            key = "phi3" if model_name == self.settings.ollama_phi3_model else "mistral"
            try:
                outputs[key] = self.client.generate(model_name, prompt)
            except ModelError as exc:
                failures[key] = exc.error_code
        if not outputs["phi3"] and not outputs["mistral"]:
            raise GenerationError(
                "phi3+mistral",
                "Both configured local generation models failed.",
            )
        return Answer(
            query=query,
            kb_id=next(iter(kb_ids)),
            phi3_answer=outputs["phi3"],
            mistral_answer=outputs["mistral"],
            phi3_failed="phi3" in failures,
            mistral_failed="mistral" in failures,
            model_status={"failures": failures},
        )
