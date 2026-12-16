"""
LlamaServerEngine
=================

Engine connects to `llama-server` process running **externally**
(a Kaggle cell, a terminal, systemd, etc.) through its OpenAI-compatible
`/v1/chat/completions` endpoint.

This file does **not** start or stop the server. 
The server lifecycle is the user's responsibility. 
The goal: to experiment in constrained environments such as Kaggle, 
using a prebuilt binary and an external server, without hitting the 20GB `/kaggle/working` limit.

Why is `enable_thinking` NOT here?
----------------------------------
Different thinking-capable models disable their thinking behavior in different ways:

    - Qwen3          -> chat_template_kwargs: {"enable_thinking": false}
    - Granite 4.x    -> chat_template_kwargs: {"enable_thinking": false}
    - Some models    -> don't support it at all (sending the parameter returns a 400)

For this reason, instead of putting flags like `enable_thinking` / `reasoning_effort` into the request body, 
configure them correctly per model **when the server is started**, via `--chat-template-kwargs`.
Engine only sends a standard OpenAI request plus llama.cpp-specific samplers (such as top_k).
"""

import os
import logging
import time
import threading
from typing import Optional

from openai import OpenAI

from src.rref.llm_engine.base import BaseLLMEngine
from src.rref.config import ProviderConfig, GenerationConfig, BatchConfig

logger = logging.getLogger(__name__)


class LlamaServerEngine(BaseLLMEngine):
    """OpenAI-compatible llama.cpp server.
    No native batch API `use_batch=True`.
    """

    supports_native_batch = False

    DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
    DEFAULT_API_KEY = "sk-no-key-required"
    DEFAULT_MODEL_NAME = "local-model"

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

        self.request_metrics: list[dict] = []
        self._metrics_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        if self.client is not None:
            return

        base_url = self.provider_cfg.base_url or self.DEFAULT_BASE_URL
        
        api_key: Optional[str] = None
        if self.provider_cfg.api_key_env:
            api_key = os.environ.get(self.provider_cfg.api_key_env)
            if not api_key:
                logger.warning(
                    "api_key_env='%s' set but environment variable is empty; "
                    "falling back to dummy key for local llama-server.",
                    self.provider_cfg.api_key_env,
                )
        if not api_key:
            api_key = self.DEFAULT_API_KEY

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=3600)

        # engine does not implement ‘enable_thinking’ itself; 
        # it must be set using --chat-template-kwargs when the server is started. 
        if self.gen_cfg.enable_thinking:
            logger.warning(
                "LlamaServerEngine: 'enable_thinking' is ignored by this engine. "
                "Configure thinking behavior via llama-server's "
                "--chat-template-kwargs at server launch time."
            )
        if self.gen_cfg.reasoning_effort:
            logger.warning(
                "LlamaServerEngine: 'reasoning_effort' is ignored by this engine. "
                "Configure it at llama-server launch time if the model supports it."
            )

        logger.info("LlamaServerEngine connected to %s", base_url)

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------
    def _build_messages(self, prompt: str, system_prompt: Optional[str] = None) -> list[dict]:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _build_response_format(self) -> Optional[dict]:
        schema = self.gen_cfg.output_schema
        if schema is None:
            return None

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "rref_output",
                "strict": True,
                "schema": schema,
            },
        }

    def _build_extra_body(self) -> Optional[dict]:
        """Samplers that are not included in the OpenAI schema but are supported by llama.cpp.

        In the `llama.cpp` server body, it accepts `top_k`, `min_p`, `repeat_penalty`, `typical_p`,
        `tfs_z`, `mirostat`, etc. As the OpenAI SDK rejects unknown fields, we send them via `extra_body`.
        """
        extra: dict = {}

        # Specific to llama.cpp; if 0 or negative, do not send it
        # (In llama.cpp, 0 means ‘disabled’, but to avoid overriding the default,
        # we only send it when it is greater than 0).
        if self.gen_cfg.top_k is not None and self.gen_cfg.top_k > 0:
            extra["top_k"] = self.gen_cfg.top_k

        return extra or None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self.client:
            self.load()

        kwargs = {}
        response_format = self._build_response_format()
        if response_format is not None:
            kwargs["response_format"] = response_format

        t0 = time.perf_counter()
        if self.provider_cfg.raw_completion:
            response = self.client.completions.create(
                model=self.provider_cfg.model_name or self.DEFAULT_MODEL_NAME,
                prompt=prompt,                      # no system_prompt
                temperature=self.gen_cfg.temperature,
                top_p=self.gen_cfg.top_p,
                max_tokens=self.gen_cfg.max_tokens,
                seed=self.gen_cfg.seed,
                extra_body=self._build_extra_body(),
            )
            text = response.choices[0].text
        else:
            response = self.client.chat.completions.create(
                model=self.provider_cfg.model_name or self.DEFAULT_MODEL_NAME,
                messages=self._build_messages(prompt, system_prompt),
                temperature=self.gen_cfg.temperature,
                top_p=self.gen_cfg.top_p,
                max_tokens=self.gen_cfg.max_tokens,
                seed=self.gen_cfg.seed,
                extra_body=self._build_extra_body(),
                **kwargs,
            )
            text = response.choices[0].message.content
        latency = time.perf_counter() - t0

        usage = response.usage
        timings = (getattr(response, "model_extra", None) or {}).get("timings") or {}
        with self._metrics_lock:
            self.request_metrics.append({
                "latency_s": latency,
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "server_prompt_tok_s": timings.get("prompt_per_second"),
                "server_gen_tok_s": timings.get("predicted_per_second"),
            })
        return text