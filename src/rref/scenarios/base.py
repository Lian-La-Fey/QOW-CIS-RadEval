import pandas as pd

from abc import ABC, abstractmethod
from typing import Optional

from src.rref.config import AppConfig
from src.rref.io.handler import IOHandler
from src.rref.llm_engine.factory import create_llm_engine
from src.rref.prompt.template_loader import PromptLoader
from src.rref.scores.scorers import BaseScorer


class BaseScenario(ABC):
    def __init__(self, config: AppConfig):
        self.config = config
        self.io_handler = IOHandler(config.io)
        self.engine = create_llm_engine(config)
        self.prompt_loader = PromptLoader(config.prompts_dir)
        self.scorer: Optional[BaseScorer] = self._build_scorer()

    def _build_scorer(self) -> Optional[BaseScorer]:
        return None

    def _finalize(self, df: pd.DataFrame) -> None:
        if self.scorer is not None:
            df = self.scorer.score(
                df, self.config.io.raw_output_column, self.config.io.parsed_output_column
            )
        self.io_handler.write(df)
        if self.scorer is not None:
            self.scorer.report(df)

    @staticmethod
    def _is_valid_processed_value(value) -> bool:
        """Determines whether an output is considered to have been processed or not."""
        if value is None:
            return False

        try:
            if pd.isna(value):
                return False
        except (TypeError, ValueError):
            pass

        if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}:
            return False

        return True

    def _prepare_resume(self, df: pd.DataFrame):
        """
        It applies the resume logic.

        Dönüş:
        - df: complete DataFrame combined with previously processed results
        - unprocessed_indices: index list of only the rows to be processed
        """
        raw_col = self.config.io.raw_output_column
        parsed_col = self.config.io.parsed_output_column
        report_col = self.config.io.report_id_column

        if raw_col not in df.columns:
            df[raw_col] = None
        if parsed_col not in df.columns:
            df[parsed_col] = None

        if not self.config.io.resume:
            return df, df.index.tolist()

        existing = self.io_handler.read_output()
        if existing is None or report_col not in existing.columns:
            return df, df.index.tolist()

        if raw_col not in existing.columns or parsed_col not in existing.columns:
            return df, df.index.tolist()

        existing = existing.drop_duplicates(subset=[report_col], keep="last")
        existing = existing[existing[raw_col].apply(self._is_valid_processed_value)]

        if existing.empty:
            return df, df.index.tolist()

        # prevent potential type mismatches by converting `report_id` values to strings
        existing_map = existing.set_index(
            existing[report_col].astype(str)
        )[[raw_col, parsed_col]].to_dict(orient="index")

        for idx, rid in df[report_col].items():
            key = str(rid)
            if not self._is_valid_processed_value(df.loc[idx, raw_col]) and key in existing_map:
                # Using `.at` allows safely assign a scalar (including a dictionary or list) to a single cell
                df.at[idx, raw_col] = existing_map[key][raw_col]
                df.at[idx, parsed_col] = existing_map[key][parsed_col]

        unprocessed_indices = [
            idx for idx in df.index
            if not self._is_valid_processed_value(df.loc[idx, raw_col])
        ]

        return df, unprocessed_indices

    def _checkpoint(self, df, processed_count: int):
        save_every = self.config.io.save_every
        if not save_every:
            return
        if processed_count % save_every != 0:
            return
        partial_df = df.iloc[:processed_count].copy()
        self.io_handler.write(partial_df)

    def generate_all(self, prompts: list[str], system_prompt: Optional[str] = None) -> list[str]:
        return self.engine.generate_batch(
            prompts,
            system_prompt=system_prompt,
            use_batch=self.config.batch.enabled,
            max_workers=self.config.batch.max_workers,
        )

    @abstractmethod
    def run(self):
        raise NotImplementedError