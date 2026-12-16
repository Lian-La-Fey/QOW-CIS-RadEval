import pandas as pd

SAMPLES_PATH = "50_samples_gt_and_candidates.csv"
ERRORS_PATH = "6_valid_raters_per_rater_error_categories.csv"
OUTPUT_PATH = "rexval_error_statistics.csv"

CANDIDATE_TYPES = ["radgraph", "bertscore", "s_emb", "bleu"]


def average_errors_over_raters(errors: pd.DataFrame) -> pd.DataFrame:
    return errors.pivot_table(
        index=["study_number", "candidate_type"],
        columns=["clinically_significant", "error_category"],
        values="num_errors",
        aggfunc="mean",
    )


def build_error_statistics(mean_errors: pd.DataFrame) -> pd.DataFrame:
    significant = mean_errors[True]
    insignificant = mean_errors[False]
    total = significant + insignificant

    stats = pd.concat(
        [
            significant.add_prefix("cat").add_suffix("_significant"),
            insignificant.add_prefix("cat").add_suffix("_insignificant"),
            total.add_prefix("cat").add_suffix("_total"),
        ],
        axis=1,
    )

    stats["avg_total_significant"] = significant.sum(axis=1)
    stats["avg_total_insignificant"] = insignificant.sum(axis=1)
    stats["avg_total_errors"] = total.sum(axis=1)

    return stats.reset_index()


def reshape_candidates(samples: pd.DataFrame) -> pd.DataFrame:
    samples = samples.reset_index(names="study_number")
    return samples.melt(
        id_vars=["study_number", "study_id", "gt_report"],
        value_vars=CANDIDATE_TYPES,
        var_name="candidate_type",
        value_name="candidate",
    )


def main():
    samples = pd.read_csv(SAMPLES_PATH)
    errors = pd.read_csv(ERRORS_PATH)

    mean_errors = average_errors_over_raters(errors)
    error_stats = build_error_statistics(mean_errors)
    candidates = reshape_candidates(samples)

    result = candidates.merge(error_stats, on=["study_number", "candidate_type"])
    
    result["candidate_type"] = pd.Categorical(
        result["candidate_type"], categories=CANDIDATE_TYPES, ordered=True
    )
    result = result.sort_values(["candidate_type", "study_number"])

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(result)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()