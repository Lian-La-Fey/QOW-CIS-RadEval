from pathlib import Path


class PromptLoader:
    def __init__(self, prompts_dir: str = "./prompts"):
        self.prompts_dir = Path(prompts_dir)
        self._cache: dict[str, str] = {}

    def load(self, filename: str) -> str:
        if filename in self._cache:
            return self._cache[filename]

        path = self.prompts_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")

        content = path.read_text(encoding="utf-8")
        self._cache[filename] = content
        return content

    def render(self, filename: str, **kwargs) -> str:
        template = self.load(filename)
        return template.format(**kwargs)