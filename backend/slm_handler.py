"""
SecureDocAI - SLM Handler
Singleton SLM — loaded once, reused for every query.
Supports Ollama (preferred) with auto-fallback to Transformers.
Model selection driven by ACTIVE_MODEL from config (experiment-aware).
Active for all experiments E1–E7.
"""

import logging
from typing import Optional
from config import (
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    TRANSFORMERS_MODEL_NAME, TRANSFORMERS_MAX_NEW_TOKENS,
    TRANSFORMERS_TEMPERATURE, TRANSFORMERS_DO_SAMPLE,
    SLM_BACKEND, SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE,
    USE_MISTRAL, ACTIVE_MODEL, EXPERIMENT_MODE,
    RERANKER_TYPE, VECTOR_DB,
)

logger = logging.getLogger(__name__)


# ─── OLLAMA BACKEND ───────────────────────────────────────────────────────────

class OllamaBackend:
    """
    Ollama backend. Uses OLLAMA_MODEL from config (phi3 in E1/E2).
    When USE_MISTRAL=True (E3/E4), a second Mistral instance can be
    instantiated alongside this one.
    """
    def __init__(self, model: str = OLLAMA_MODEL):
        from langchain_community.llms import Ollama
        self._model = model
        self._check_server()
        self._llm = Ollama(
            model=model,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1,
            num_predict=512,
            system=SYSTEM_PROMPT,
        )
        print(f"  ✓ Ollama ready  (model: {model})")

    def _check_server(self):
        import urllib.request
        try:
            urllib.request.urlopen(OLLAMA_BASE_URL, timeout=3)
        except Exception:
            raise ConnectionError(
                f"Ollama not reachable at {OLLAMA_BASE_URL}.\n"
                f"Run: ollama serve   then   ollama pull {self._model}"
            )

    def generate(self, prompt: str) -> str:
        return self._llm.invoke(prompt).strip()

    def info(self) -> dict:
        return {"backend": "ollama", "model": self._model}


# ─── TRANSFORMERS BACKEND ─────────────────────────────────────────────────────

class TransformersBackend:
    """Offline HuggingFace Transformers backend. Fallback when Ollama unavailable."""
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        print(f"  🔧 Loading SLM: {TRANSFORMERS_MODEL_NAME}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if device == "cuda" else torch.float32

        tok = AutoTokenizer.from_pretrained(
            TRANSFORMERS_MODEL_NAME, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            TRANSFORMERS_MODEL_NAME, torch_dtype=dtype,
            trust_remote_code=True, low_cpu_mem_usage=True)

        self._pipe = pipeline(
            "text-generation", model=model, tokenizer=tok,
            device=0 if device == "cuda" else -1,
            max_new_tokens=TRANSFORMERS_MAX_NEW_TOKENS,
            temperature=TRANSFORMERS_TEMPERATURE,
            do_sample=TRANSFORMERS_DO_SAMPLE,
            pad_token_id=tok.eos_token_id,
            return_full_text=False,
        )
        print(f"  ✓ Transformers SLM ready  ({TRANSFORMERS_MODEL_NAME} on {device})")

    def generate(self, prompt: str) -> str:
        out = self._pipe(f"{SYSTEM_PROMPT}\n\n{prompt}")
        return out[0]["generated_text"].strip()

    def info(self) -> dict:
        return {"backend": "transformers", "model": TRANSFORMERS_MODEL_NAME}


# ─── UNIFIED SLM HANDLER ──────────────────────────────────────────────────────

class SLMHandler:
    """
    Experiment-aware SLM handler.

    E1 / E2 (USE_MISTRAL=False):
        Single model — phi3 via Ollama (or Transformers fallback).

    E3 / E4 (USE_MISTRAL=True):
        Dual model — phi3 primary + mistral secondary.
        Both are loaded; generation uses phi3 primary by default.
        Mistral backend is available as self._mistral for dual-model logic.
    """

    def __init__(self, backend: str = SLM_BACKEND):
        print(f"\n  🧪 Experiment {EXPERIMENT_MODE} | Model: {ACTIVE_MODEL}")
        self._backend = self._load_primary(backend)

        # ── Mistral secondary (E3, E4 only) ───────────────────────────────────
        self._mistral = None
        if USE_MISTRAL:
            print("  🔧 Loading secondary model (Mistral)...")
            try:
                self._mistral = OllamaBackend(model="mistral")
            except Exception as e:
                logger.warning(f"Mistral load failed ({e}) — single-model fallback.")

    def _load_primary(self, backend: str):
        """Load the primary model (phi3 in all experiments)."""
        if backend == "ollama":
            try:
                return OllamaBackend(model=OLLAMA_MODEL)
            except Exception as e:
                print(f"\n  ⚠  Ollama failed: {e}")
                print("  🔄 Falling back to Transformers...")
                return TransformersBackend()
        elif backend == "transformers":
            return TransformersBackend()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def generate_answer(self, question: str, context: str):
        """
        Generate an answer using the active model configuration.

        E1/E2 (USE_MISTRAL=False):
            Returns a plain ``str`` — the Phi3 answer. No change from baseline.

        E3–E7 (USE_MISTRAL=True):
            Both Phi3 and Mistral are queried with the same prompt.
            Returns a ``dict`` with keys ``"phi3"`` and ``"mistral"`` so the
            caller (main.py) can display each model's response separately.
            If Mistral is unavailable (load failed), the dict still contains
            a meaningful fallback string under ``"mistral"``.
        """
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
        try:
            phi3_answer = self._backend.generate(prompt)

            # ── Dual-model path (E3–E7): both answers returned separately ─────
            if USE_MISTRAL:
                if self._mistral is not None:
                    try:
                        mistral_answer = self._mistral.generate(prompt)
                    except Exception as me:
                        logger.error(f"Mistral generation error: {me}")
                        mistral_answer = f"[Mistral generation failed: {me}]"
                else:
                    mistral_answer = "[Mistral model unavailable — load failed at startup]"

                # Return both answers as a dict for split display in main.py
                return {"phi3": phi3_answer, "mistral": mistral_answer}

            # ── Single-model path (E1/E2): plain string as before ─────────────
            return phi3_answer

        except Exception as e:
            logger.error(f"Generation error: {e}")
            # Return a consistent type depending on active experiment
            if USE_MISTRAL:
                return {"phi3": f"Error generating answer: {e}", "mistral": "[Not run]"}
            return f"Error generating answer: {e}"

    def info(self) -> dict:
        base = self._backend.info()
        base["experiment"]    = EXPERIMENT_MODE
        base["active_model"]  = ACTIVE_MODEL
        base["reranker_type"] = RERANKER_TYPE
        base["vector_db"]     = VECTOR_DB
        if USE_MISTRAL and self._mistral:
            base["secondary_model"] = self._mistral.info().get("model", "mistral")
        return base


# ─── SINGLETON ────────────────────────────────────────────────────────────────

_slm: Optional[SLMHandler] = None

def get_slm() -> SLMHandler:
    """Return the singleton SLM — initialized only on first call."""
    global _slm
    if _slm is None:
        print(f"\n  🤖 Initializing SLM (backend: {SLM_BACKEND}, experiment: {EXPERIMENT_MODE})...")
        _slm = SLMHandler()
    return _slm