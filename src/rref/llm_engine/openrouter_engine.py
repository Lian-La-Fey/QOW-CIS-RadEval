"""
OpenRouterEngine
================

Calls models through OpenRouter's OpenAI-compatible `/chat/completions`
endpoint with Zero Data Retention (ZDR) enforced on EVERY request.

ZDR guarantees in this engine (intentionally NOT configurable):
    - provider.zdr = True
        OpenRouter routes only to endpoints that do not retain prompts or
        responses. If no ZDR endpoint is available, the request FAILS (HTTP
        404) instead of silently falling back to a retaining endpoint.
    - provider.data_collection = "deny"
        Never route to endpoints that may store or train on the data.
    - No native batch API
        Batch jobs would upload the data as files. With use_batch=True the
        thread-pool fallback in BaseLLMEngine is used (one request per prompt).

Optional extra guard (--openrouter_providers "openai,azure"):
    - Sent as provider.only, so routing is limited to those providers.
    - After every response the serving provider is checked against the list.
      On a mismatch a ZDRViolationError is raised and the run stops, so no
      further records are sent.

Account-level settings (openrouter.ai/settings/privacy) must ALSO have ZDR
enabled; the request-level flags here can only tighten, never loosen them.
"""

import os
import re
import logging
from typing import Optional

import openai
from openai import OpenAI

from src.rref.llm_engine.base import BaseLLMEngine
from src.rref.config import ProviderConfig, GenerationConfig, BatchConfig
from src.rref.utils.retry import api_retry

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# HTTP status codes where retrying cannot help:
# 400 bad request, 401 bad key, 402 no credits, 403 forbidden,
# 404 "no endpoints found matching your data policy" (no ZDR endpoint).
_NON_RETRYABLE_STATUS = {400, 401, 402, 403, 404}

# OpenRouter reasoning.effort values; "max" in this project maps to "xhigh".
_EFFORT_MAP = {
    "none": "none",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "xhigh",
}


class ZDRViolationError(RuntimeError):
    """A response was served by a provider outside the allowed list."""


def _is_retryable(exc: BaseException) -> bool:
    """Used with api_retry. A ZDR violation is NEVER retried: retrying would
    send the same record again to a provider outside the allowed list."""
    if isinstance(exc, ZDRViolationError):
        return False
    if isinstance(exc, openai.APIStatusError) and exc.status_code in _NON_RETRYABLE_STATUS:
        return False
    return True


def _norm(name: str) -> str:
    """'Azure' / 'azure' / 'Azure OpenAI' -> 'azure' / 'azure' / 'azureopenai'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class OpenRouterEngine(BaseLLMEngine):
    supports_native_batch = False

    def __init__(
        self,
        provider_config: ProviderConfig,
        gen_config: GenerationConfig,
        batch_config: Optional[BatchConfig] = None,
    ):
        self.provider_cfg = provider_config
        self.gen_cfg = gen_config
        self.batch_cfg = batch_config or BatchConfig()
        self.client: Optional[OpenAI] = None

        self.allowed_providers: list[str] = [
            p.strip() for p in (provider_config.allowed_providers or []) if p.strip()
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.client is not None:
            return

        if not self.provider_cfg.model_name:
            raise ValueError("--model_name is required for openrouter (e.g. 'openai/gpt-5.6-sol').")

        env_var = self.provider_cfg.api_key_env or "OPENROUTER_API_KEY"
        api_key = os.environ.get(env_var)
        if not api_key:
            raise ValueError(f"API key not found. Please set the '{env_var}' environment variable.")

        base_url = self.provider_cfg.base_url or OPENROUTER_BASE_URL
        if "openrouter.ai" not in base_url:
            raise ValueError(
                f"OpenRouterEngine refuses base_url '{base_url}': ZDR routing flags "
                "only have an effect on openrouter.ai."
            )

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=600)
        logger.info(
            "OpenRouterEngine ready: model=%s, ZDR enforced, allowed providers=%s",
            self.provider_cfg.model_name,
            self.allowed_providers or "any ZDR endpoint",
        )

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------
    def _build_messages(self, prompt: str, system_prompt: Optional[str] = None) -> list[dict]:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _provider_prefs(self) -> dict:
        prefs = {
            "zdr": True,
            "data_collection": "deny",
        }
        if self.allowed_providers:
            prefs["only"] = [p.lower() for p in self.allowed_providers]
        return prefs

    def _build_extra_body(self) -> dict:
        extra: dict = {"provider": self._provider_prefs()}
        effort = self.gen_cfg.reasoning_effort
        if effort:
            extra["reasoning"] = {"effort": _EFFORT_MAP.get(effort, effort)}
        return extra

    def _build_response_format(self) -> Optional[dict]:
        schema = self.gen_cfg.output_schema
        if schema is None:
            return None
        return {
            "type": "json_schema",
            "json_schema": {"name": "rref_output", "strict": True, "schema": schema},
        }

    # ------------------------------------------------------------------
    # Post-response checks
    # ------------------------------------------------------------------
    @staticmethod
    def _served_provider(response) -> Optional[str]:
        provider = getattr(response, "provider", None)
        if provider is None:
            provider = (getattr(response, "model_extra", None) or {}).get("provider")
        return provider

    def _check_provider(self, provider: Optional[str]) -> None:
        if not self.allowed_providers:
            return
        allowed = {_norm(p) for p in self.allowed_providers}
        if provider is None or _norm(provider) not in allowed:
            raise ZDRViolationError(
                f"Response served by provider '{provider}', which is not in the allowed "
                f"list {self.allowed_providers}. Stopping so no further data is sent."
            )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    @api_retry(max_attempts=5, should_retry=_is_retryable)
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self.client:
            self.load()

        kwargs = {}
        response_format = self._build_response_format()
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = self.client.chat.completions.create(
            model=self.provider_cfg.model_name,
            messages=self._build_messages(prompt, system_prompt),
            max_tokens=self.gen_cfg.max_tokens,
            extra_body=self._build_extra_body(),
            **kwargs,
        )
        provider = self._served_provider(response)
        self._check_provider(provider)

        if not response.choices:
            raise RuntimeError(f"OpenRouter returned no choices (provider={provider}).")

        return response.choices[0].message.content or ""