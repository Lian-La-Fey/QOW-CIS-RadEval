from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional
from pathlib import Path

try:
    from llama_cpp import LLAMA_SPLIT_MODE_LAYER
except ImportError:
    LLAMA_SPLIT_MODE_LAYER = 1

class IOConfig(BaseModel):
    input_path: str
    output_path: Optional[str] = None
    output_dir: str = "./outputs" 
    output_format: str = "json"
    
    report_id_column: str = "report_id"
    reference_column: str = "reference_report"
    candidate_column: str = "candidate_report"

    head: Optional[int] = None
    tail: Optional[int] = None

    save_every: Optional[int] = None

    resume: bool = False
    raw_output_column: str = "llm_raw"
    parsed_output_column: str = "llm_parsed"

    @model_validator(mode="after")
    def _validate_head_tail(self):
        if self.head is not None and self.tail is not None:
            raise ValueError("--head and --tail cannot be used simultaneously.")
        return self
    
class ProviderConfig(BaseModel):
    provider: Literal["llama_cpp_python", "llama_server", "openai", "openrouter"] = Field(default="llama_server")
    model_name: Optional[str] = Field(default=None)
    base_url: Optional[str] = Field(default=None)
    api_key_env: Optional[str] = Field(default=None)
    
    raw_completion: bool = Field(default=False)

    # OpenRouter only: restrict routing to these provider slugs (e.g. ["openai", "azure"])
    allowed_providers: Optional[list[str]] = Field(default=None)

class ModelConfig(BaseModel):
    repo_id: Optional[str] = Field(default=None, description="HuggingFace repo ID, e.g. 'unsloth/gemma-4-12b-it-GGUF'")
    filename: Optional[str] = Field(default=None, description="GGUF filename, e.g. 'gemma-4-12b-it-Q4_0.gguf'")
    model_path: Optional[str | Path] = None
    
    n_gpu_layers: int = -1
    split_mode: int = LLAMA_SPLIT_MODE_LAYER
    main_gpu: int = 0
    tensor_split: Optional[list[float]] = None
    n_ctx: int = 65536
    verbose: bool = False
    
class GenerationConfig(BaseModel):
    max_tokens: int = 16384
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 1
    seed: int = 42
    
    enable_thinking: bool = False
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "max"]] = None
    
    output_schema: Optional[dict] = None
    
class BatchConfig(BaseModel):
    """Batch processing settings. If there is no native batch API, thread-pool fallback is used."""
    enabled: bool = False
    max_workers: int = 4
    poll_interval_seconds: int = 30
    completion_window: str = "24h"

class CrimsonConfig(BaseModel):
    """Flags that check the prompt content for the Crimson scenario.

    By default, all three sections are included in the prompt. 
    The user can disable them individually or all at once via the CLI using the
    --no-crimson_include_* options.
    """
    include_significance_examples: bool = True
    include_attribute_guidelines: bool = True
    include_context_guidelines: bool = True
    
class AppConfig(BaseModel):
    io: IOConfig
    model: ModelConfig
    provider: ProviderConfig
    generation: GenerationConfig
    batch: BatchConfig = BatchConfig()

    crimson: CrimsonConfig = CrimsonConfig()
    
    prompts_dir: str = "./prompts"
    custom_prompt_template: Optional[str] = None
    
    scenario: Literal[
        "custom_single_prompt",
        "crimson",
    ]