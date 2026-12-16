import pandas as pd

from typing import Optional
from pathlib import Path

from src.rref.config import IOConfig

class IOHandler:
    def __init__(self, io_config: IOConfig):
        self.cfg = io_config
        
    def read(self):
        path = Path(self.cfg.input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file is not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = self._read_csv(path)
        elif suffix == ".json":
            df = self._read_json(path)
        elif suffix == ".jsonl":
            df = self._read_json(path, lines=True)
        else:
            raise ValueError(
                f"Unsupported input format: {suffix} "
                "(expected .csv, .json or .jsonl)"
            )

        self._check_input(df)
        
        # Optional head / tail: get first/last N records
        if self.cfg.head is not None and self.cfg.tail is not None:
            raise ValueError("head and tail cannot be used at the same time.")

        if self.cfg.head is not None:
            df = df.head(self.cfg.head)

        if self.cfg.tail is not None:
            df = df.tail(self.cfg.tail)
        
        return df
    
    def write(self, df: pd.DataFrame) -> None:
        path = Path(self.cfg.output_path)
        if path.parent:
            path.parent.mkdir(parents=True, exist_ok=True)

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df.to_csv(path, index=False)
        elif suffix == ".json":
            df.to_json(path, orient="records", indent=2)
        elif suffix == ".jsonl":
            df.to_json(path, orient="records", lines=True)
        else:
            raise ValueError(
                f"Unsupported output format: {suffix} "
                "(expected .csv, .json or .jsonl)"
            )
    
    def _read_csv(self, path):
        return pd.read_csv(path, keep_default_na=False)

    def _read_json(self, path, lines=False):
        return pd.read_json(path, lines=lines)

    def _check_input(self, df):
        required_columns = [
            self.cfg.report_id_column,
            self.cfg.reference_column,
            self.cfg.candidate_column,
        ]

        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

    def read_output(self) -> Optional[pd.DataFrame]:
        """
        Reads the existing output for the CV. If the file does not exist or is in an unsupported format, it returns `None`.
        """
        path = Path(self.cfg.output_path)
        if not path.exists():
            return None

        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self._read_csv(path)
        elif suffix == ".json":
            return self._read_json(path)
        elif suffix == ".jsonl":
            return self._read_json(path, lines=True)
        return None