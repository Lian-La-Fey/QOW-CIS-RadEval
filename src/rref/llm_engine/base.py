from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from tqdm import tqdm

class BaseLLMEngine(ABC):
    supports_native_batch: bool = False
    
    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        raise NotImplementedError
    
    def generate_native_batch(self, prompts: list[str], system_prompt: Optional[str] = None) -> list[str]:
        """
        It uses the provider's own batch API. 
        Classes with supports_native_batch=True should override this.
        """
        raise NotImplementedError(f"{self.__class__.__name__} native batch API not supported.")
    
    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: Optional[str] = None,
        use_batch: bool = False,
        max_workers: int = 4,
    ) -> list[str]:
        """
        Single entry point: use_batch=True and native batch is used if there is native support,
        otherwise, parallel request is made with ThreadPoolExecutor. 
        If use_batch=False, it runs sequentially.
        """
        if not prompts:
            return []

        if use_batch and self.supports_native_batch:
            return self.generate_native_batch(prompts, system_prompt=system_prompt)

        if use_batch:
            # Native batch yok -> thread-pool fallback
            if self.load is not None:
                self.load()
            results: list[Optional[str]] = [None] * len(prompts)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self.generate, p, system_prompt): i
                    for i, p in enumerate(prompts)
                }
                for future in tqdm(futures, total=len(futures), desc="Processing reports (Batch - Thread Pool)"):
                    idx = futures[future]
                    results[idx] = future.result()
            return results
        
        results = [
            self.generate(p, system_prompt)
            for p in tqdm(prompts, total=len(prompts), desc="Processing reports")
        ]
        
        return results