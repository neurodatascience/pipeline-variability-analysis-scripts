"""Nadeau–Bengio (2003) corrected paired t-tests for seven-fold CV MAEs.

Usage: python3 05_corrected_t_test.py results.csv
Output: results_corrected_tests.csv (next to the input file)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

FOLDS = [f"mae_fold_{i}" for i in range(1, 8)]
K = len(FOLDS)
CORRECTION = 1 / K + 1 / (K - 1)  # 1/k + n_test/n_train


def compare(tested, reference, family, best_single=False):
    """Positive difference means the tested pipeline has lower MAE."""
    differences = reference[FOLDS].to_numpy(dtype=float) - tested[FOLDS].to_numpy(dtype=float)
    mean = differences.mean()
    variance = differences.var(ddof=1)
    se_corrected = np.sqrt(CORRECTION * variance)
    se_naive = np.sqrt(variance / K)

    def two_sided_p(se):
        if se == 0:
            return 1.0 if mean == 0 else 0.0
        return 2 * t.sf(abs(mean / se), df=K - 1)

    margin = t.ppf(0.975, df=K - 1) * se_corrected
    return {
        "family": family,
        "model": tested["model"],
        "sex": tested["sex"],
        "tested_pipeline": tested["pipeline"],
        "reference_pipeline": reference["pipeline"],
        "tested_mae": tested["mean_mae"],
        "reference_mae": reference["mean_mae"],
        "mean_difference": mean,
        "ci95_lower": mean - margin,
        "ci95_upper": mean + margin,
        "folds_favouring_tested": int((differences > 0).sum()),
        "p_naive_t": two_sided_p(se_naive),
        "p_nadeau_bengio": two_sided_p(se_corrected),
        "best_single_reference": best_single,
    }


def main(csv_file):
    input_path = Path(csv_file)
    df = pd.read_csv(input_path)
    required = ["pipeline", "model", "sex", "mean_mae", *FOLDS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    df = df[~df["model"].str.contains("dummy|baseline", case=False, na=False)].copy()
    # Subcortical ensemble: pipeline='ensemble', model='ensemble_elasticnet'.
    # Cortical ensemble: pipeline='ensemble_4_components', model='elasticnet'.
    ensemble_mask = df["pipeline"].str.startswith("ensemble", na=False)
    df.loc[ensemble_mask, "model"] = df.loc[ensemble_mask, "model"].str.replace(
        r"^ensemble_", "", regex=True
    )

    if df[required].isna().any().any():
        raise ValueError("Missing values in model, sex, pipeline, or fold MAEs.")
    if df.duplicated(["model", "sex", "pipeline"]).any():
        raise ValueError("Duplicate model/sex/pipeline rows in input.")

    rows = []
    for (model, sex), group in df.groupby(["model", "sex"]):
        aggregated = group[group["pipeline"] == "all_pipelines"]
        ensembles = group[group["pipeline"].str.startswith("ensemble")]
        singles = group[
            (group["pipeline"] != "all_pipelines")
            & ~group["pipeline"].str.startswith("ensemble")
        ]
        if len(aggregated) != 1 or len(ensembles) != 1 or singles.empty:
            raise ValueError(
                f"Expected one all_pipelines, one ensemble, and at least one single "
                f"pipeline for {model}, {sex}. Found: {list(group['pipeline'])}"
            )

        aggregation = aggregated.iloc[0]
        ensemble = ensembles.iloc[0]
        best_single_name = singles.loc[singles["mean_mae"].idxmin(), "pipeline"]

        for _, single in singles.iterrows():
            best = single["pipeline"] == best_single_name
            rows.append(compare(aggregation, single, "aggregation_vs_single", best))
            rows.append(compare(ensemble, single, "ensemble_vs_single", best))
        rows.append(compare(aggregation, ensemble, "aggregation_vs_ensemble"))

    if not rows:
        raise ValueError("No comparisons could be made.")
    results = pd.DataFrame(rows)
    # Bonferroni adjustment within each separately defined comparison family.
    results["tests_in_family"] = results.groupby("family")["family"].transform("size")
    results["p_bonferroni"] = (
        results["p_nadeau_bengio"] * results["tests_in_family"]
    ).clip(upper=1)
    results.sort_values(["family", "model", "sex", "reference_pipeline"], inplace=True)

    output_path = input_path.with_name(input_path.stem + "_corrected_tests.csv")
    results.to_csv(output_path, index=False)
    print(f"Saved {len(results)} comparisons to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 05_corrected_t_test.py input.csv")
    main(sys.argv[1])
