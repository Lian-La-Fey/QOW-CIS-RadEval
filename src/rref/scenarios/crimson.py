import pandas as pd

from src.rref.scenarios.base import BaseScenario
from src.rref.utils.json_parser import extract_json
from src.rref.scores.scorers import CrimsonScorer
from src.rref.prompt.crimson_prompt_parts import build_prompt


class CrimsonScenario(BaseScenario):

    def _build_scorer(self):
        return CrimsonScorer()

    def _build_prompt(self, row):
        ref = row[self.config.io.reference_column]
        cand = row[self.config.io.candidate_column]
        crimson_cfg = self.config.crimson
        return build_prompt(
            reference_findings=ref,
            predicted_findings=cand,
            patient_context=None,
            include_significance_examples=crimson_cfg.include_significance_examples,
            include_attribute_guidelines=crimson_cfg.include_attribute_guidelines,
            include_context_guidelines=crimson_cfg.include_context_guidelines,
        )

    def run(self):
        self.engine.load()
        df = self.io_handler.read()

        raw_col = self.config.io.raw_output_column
        parsed_col = self.config.io.parsed_output_column

        df, unprocessed_indices = self._prepare_resume(df)

        if len(unprocessed_indices) == 0:
            self._finalize(df)
            return

        prompts = []
        for idx in unprocessed_indices:
            row = df.loc[idx]
            prompts.append(self._build_prompt(row))

        save_every = self.config.io.save_every
        use_native_batch = self.config.batch.enabled and self.engine.supports_native_batch

        if not save_every or save_every <= 0 or use_native_batch:
            raw_results = self.generate_all(prompts)

            df.loc[unprocessed_indices, raw_col] = raw_results
            parsed_results = [extract_json(r) for r in raw_results]
            df.loc[unprocessed_indices, parsed_col] = pd.Series(
                parsed_results, index=unprocessed_indices, dtype=object
            )
            self._finalize(df)
        else:
            for start in range(0, len(prompts), save_every):
                end = min(start + save_every, len(prompts))
                chunk_indices = unprocessed_indices[start:end]

                chunk_results = self.generate_all(prompts[start:end])
                df.loc[chunk_indices, raw_col] = chunk_results
                chunk_parsed = [extract_json(r) for r in chunk_results]
                df.loc[chunk_indices, parsed_col] = pd.Series(
                    chunk_parsed, index=chunk_indices, dtype=object
                )

                self.io_handler.write(df)

            self._finalize(df)
