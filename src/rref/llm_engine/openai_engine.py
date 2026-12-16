import os
import json
import time
import logging
import tempfile

from typing import Optional
from openai import OpenAI

from src.rref.llm_engine.base import BaseLLMEngine
from src.rref.config import ProviderConfig, GenerationConfig, BatchConfig
from src.rref.utils.retry import api_retry

logger = logging.getLogger(__name__)

_COMPLETED_BATCH_STATES = {"completed", "failed", "expired", "cancelled"}
_DEFAULT_POLL_INTERVAL_SECONDS = 30

class OpenAIEngine(BaseLLMEngine):
    supports_native_batch = True
    
    def __init__(
        self, 
        provider_config: ProviderConfig, 
        gen_config: GenerationConfig,
        batch_config: Optional[BatchConfig] = None
    ):
        self.provider_cfg = provider_config
        self.gen_cfg = gen_config
        self.batch_cfg = batch_config or BatchConfig()
        self.client: Optional[OpenAI] = None

    def load(self):
        if self.client is not None:
            return
        
        env_var = self.provider_cfg.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_var)
        if not api_key:
            raise ValueError(f"API key not found. Please set the '{env_var}' environment variable.")
        
        self.client = OpenAI(api_key=api_key, base_url=self.provider_cfg.base_url or None)
        
    def _build_messages(self, prompt: str, system_prompt: Optional[str] = None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages
        
    def _extra_kwargs(self) -> dict:
        kwargs = {}
        if self.gen_cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.gen_cfg.reasoning_effort
        return kwargs
    
    @api_retry(max_attempts=5)
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self.client:
            self.load()
        response = self.client.chat.completions.create(
            model=self.provider_cfg.model_name,
            messages=self._build_messages(prompt, system_prompt),
            max_completion_tokens=self.gen_cfg.max_tokens,
            **self._extra_kwargs(),
        )
        return response.choices[0].message.content
    
    def _build_batch_request_line(
        self, custom_id: str, prompt: str, system_prompt: Optional[str] = None
    ) -> dict:
        body = {
            "model": self.provider_cfg.model_name,
            "messages": self._build_messages(prompt, system_prompt),
            "max_completion_tokens": self.gen_cfg.max_tokens,
            **self._extra_kwargs(),
        }
        return {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        }

    def _poll_until_complete(self, batch_id: str, poll_interval: int):
        logger.info(f"OpenAI batch job submitted: {batch_id}. Polling for completion...")
        batch = self.client.batches.retrieve(batch_id)
        while batch.status not in _COMPLETED_BATCH_STATES:
            logger.info(f"OpenAI batch job {batch_id} current status: {batch.status}")
            time.sleep(poll_interval)
            batch = self.client.batches.retrieve(batch_id)
        if batch.status != "completed":
            raise RuntimeError(
                f"OpenAI batch job {batch_id} finished with status: {batch.status}. "
                f"Errors: {getattr(batch, 'errors', None)}"
            )
        return batch

    def generate_native_batch(self, prompts: list[str], system_prompt: Optional[str] = None) -> list[str]:
        if not self.client:
            self.load()

        poll_interval = self.batch_cfg.poll_interval_seconds or _DEFAULT_POLL_INTERVAL_SECONDS
        completion_window = self.batch_cfg.completion_window or "24h"

        # 1. Build the .jsonl input file, one line per prompt, custom_id = index
        # so we can restore the original prompt order regardless of the
        # order OpenAI returns results in.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as tmp_file:
            tmp_path = tmp_file.name
            for idx, prompt in enumerate(prompts):
                line = self._build_batch_request_line(f"req-{idx}", prompt, system_prompt)
                tmp_file.write(json.dumps(line) + "\n")

        try:
            # 2. Upload the input file
            with open(tmp_path, "rb") as f:
                batch_input_file = self.client.files.create(file=f, purpose="batch")

            # 3. Create the batch job
            batch = self.client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions",
                completion_window=completion_window,
                metadata={"description": "rref-batch"},
            )

            # 4. Poll until completed/failed/expired/cancelled
            batch = self._poll_until_complete(batch.id, poll_interval)

            # 5. Download and parse the output file
            results_by_key: dict[str, str] = {}
            if batch.output_file_id:
                file_response = self.client.files.content(batch.output_file_id)
                output_text = file_response.text
                for line in output_text.splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    custom_id = record.get("custom_id", "")
                    response = record.get("response")
                    error = record.get("error")
                    if response and response.get("body"):
                        try:
                            content = response["body"]["choices"][0]["message"]["content"]
                        except (KeyError, IndexError, TypeError):
                            content = ""
                        results_by_key[custom_id] = content or ""
                    elif error:
                        logger.error(f"OpenAI batch request {custom_id} failed: {error}")
                        results_by_key[custom_id] = ""

            # 6. Errored/expired requests are only in the error file, not the output file
            if batch.error_file_id:
                error_file_response = self.client.files.content(batch.error_file_id)
                error_text = error_file_response.text
                for line in error_text.splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    custom_id = record.get("custom_id", "")
                    if custom_id not in results_by_key:
                        logger.error(
                            f"OpenAI batch request {custom_id} failed: {record.get('error')}"
                        )
                        results_by_key[custom_id] = ""

            # 7. Restore original prompt order
            return [results_by_key.get(f"req-{i}", "") for i in range(len(prompts))]
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass