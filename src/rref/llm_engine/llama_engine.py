import json
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download
from llama_cpp import Llama, LlamaGrammar

from src.rref.config import GenerationConfig, ModelConfig
from src.rref.llm_engine.base import BaseLLMEngine


class LlamaEngine(BaseLLMEngine):
    def __init__(self, model_config: ModelConfig, gen_config: GenerationConfig):
        self.model_config = model_config
        self.gen_config = gen_config
        self.llm: Optional[Llama] = None
        self._grammar: Optional[LlamaGrammar] = None
        self._grammar_schema_cache_key: Optional[str] = None

    def load(self) -> Llama:
        if self.llm is not None:
            return self.llm
        
        if self.model_config.model_path is None:
            if not (self.model_config.repo_id and self.model_config.filename):
                raise ValueError(
                    "Either model_path or both repo_id and filename must be provided."
                )
            self.model_config.model_path = hf_hub_download(
                repo_id=self.model_config.repo_id,
                filename=self.model_config.filename,
        )
        elif not Path(self.model_config.model_path).exists():
            raise FileNotFoundError(f"GGUF not found: {self.model_config.model_path}")
        self.llm = Llama(
            model_path=self.model_config.model_path,
            n_gpu_layers=self.model_config.n_gpu_layers,
            split_mode=self.model_config.split_mode,
            main_gpu=self.model_config.main_gpu,
            tensor_split=self.model_config.tensor_split,
            n_ctx=self.model_config.n_ctx,
            verbose=self.model_config.verbose,
        )
        return self.llm

    def _get_grammar(self) -> Optional[LlamaGrammar]:
        schema = self.gen_config.output_schema
        if schema is None:
            return None

        # If the schema changes (different scenarios within the same process may use different
        # GenerationConfig instances), recalculate the grammar.
        schema_str = json.dumps(schema, sort_keys=True)
        if self._grammar is None or schema_str != self._grammar_schema_cache_key:
            self._grammar = LlamaGrammar.from_json_schema(schema_str)
            self._grammar_schema_cache_key = schema_str
        return self._grammar

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if self.llm is None:
            self.load()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs = {}
        grammar = self._get_grammar()
        if grammar is not None:
            kwargs["grammar"] = grammar

        response = self.llm.create_chat_completion(
            messages=messages,
            temperature=self.gen_config.temperature,
            top_p=self.gen_config.top_p,
            top_k=self.gen_config.top_k,
            max_tokens=self.gen_config.max_tokens,
            seed=self.gen_config.seed,
            **kwargs,
        )

        return response["choices"][0]["message"]["content"]