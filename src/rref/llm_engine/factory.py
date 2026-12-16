from src.rref.config import AppConfig
from src.rref.llm_engine.base import BaseLLMEngine
from src.rref.llm_engine.openai_engine import OpenAIEngine
from src.rref.llm_engine.openrouter_engine import OpenRouterEngine

def create_llm_engine(app_config: AppConfig) -> BaseLLMEngine:
    provider_type = app_config.provider.provider
    if provider_type == "llama_cpp_python":
        from src.rref.llm_engine.llama_engine import LlamaEngine
        return LlamaEngine(app_config.model, app_config.generation)
    elif provider_type == "llama_server":
            from src.rref.llm_engine.llama_server_engine import LlamaServerEngine
            return LlamaServerEngine(app_config.provider, app_config.generation, app_config.model)
    elif provider_type == "openai":
        return OpenAIEngine(app_config.provider, app_config.generation, app_config.batch)
    elif provider_type == "openrouter":
        return OpenRouterEngine(app_config.provider, app_config.generation, app_config.batch)
    else:
        raise ValueError(f"Unsupported Provider: {provider_type}")