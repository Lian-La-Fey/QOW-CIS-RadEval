from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import pandas as pd

from src.rref.scores.scores import ncs_dataset
from src.rref.utils.crimson_parser import score_record
from src.rref.utils.green_parser import LLM_KEYS, _clean_nan, parse_llm_counts


class BaseScorer(ABC):
    @abstractmethod
    def score(self, df: pd.DataFrame, raw_col: str, parsed_col: str) -> pd.DataFrame:
        pass

    @abstractmethod
    def report(self, df: pd.DataFrame) -> None:
        pass


class CrimsonScorer(BaseScorer):
    def score(self, df, raw_col, parsed_col):
        records = df.to_dict(orient="records")
        for rec in records:
            score_record(rec, raw_col=raw_col, parsed_col=parsed_col)
        return pd.DataFrame(records, index=df.index)

    def report(self, df):
        ok = df[df["crimson_parse_ok"] == True]
        masses = list(ok[["tp_w", "tp_pw", "fp_w", "fn_w"]].itertuples(index=False, name=None))
        ncs = ncs_dataset(masses) if masses else float("nan")
        print(f"[CRIMSON] parsed: {len(ok)}/{len(df)} | "
              f"CRIMSON (mean): {ok['crimson'].mean():.4f} | NCS (dataset): {ncs:.4f}")


class GreenScorer(BaseScorer):
    KEYS = LLM_KEYS + ["llm_green_score"]

    def score(self, df, raw_col, parsed_col):
        rows = []
        for raw in df[raw_col]:
            counts = parse_llm_counts(raw)
            rows.append(_clean_nan(counts) if counts is not None else dict.fromkeys(self.KEYS))
        scores = pd.DataFrame(rows, index=df.index, columns=self.KEYS)
        return df.drop(columns=self.KEYS, errors="ignore").join(scores)

    def report(self, df):
        green = pd.to_numeric(df["llm_green_score"], errors="coerce")
        print(f"[GREEN] scored: {green.notna().sum()}/{len(df)} | GREEN (mean): {green.mean():.4f}")


SCORER_REGISTRY: dict[str, type[BaseScorer]] = {
    "crimson": CrimsonScorer,
    "green": GreenScorer,
}


def scorer_for_template(template: Optional[str]) -> Optional[BaseScorer]:
    if not template:
        return None
    stem = Path(template).stem.lower()
    for key, cls in SCORER_REGISTRY.items():
        if key in stem:
            return cls()
    return None