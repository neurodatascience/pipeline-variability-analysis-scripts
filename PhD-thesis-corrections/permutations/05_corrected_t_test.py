"""Nadeau-Bengio (2003) corrected t-tests for seven-fold MAE results.

Change INPUT_CSV below, then run: python 05_corrected_t_test.py
The output CSV is written next to the input CSV.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

# CHANGE THIS FILE NAME FOR EACH ANALYSIS (subcortical / cortical+subcortical)
INPUT_CSV = "brain_age_results_sex_split_and_correct_ensembles_subcort.csv"

FOLDS = [f"mae_fold_{i}" for i in range(1, 8)]
K = len(FOLDS)
CORRECTION = 1 / K + 1 / (K - 1)  # 1/k + n_test/n_train; 7-fold CV


def test(tested, reference, family, best_single=False):
    """Positive MAE difference means the tested configuration has lower MAE."""
    d = reference[FOLDS].to_numpy(dtype=float) - tested[FOLDS].to_numpy(dtype=float)
    mean_diff = d.mean()
    variance = d.var(ddof=1)
    se_corrected = np.sqrt(CORRECTION * variance)
    se_naive = np.sqrt(variance / K)

    # Both tests are TWO-SIDED, with k-1 degrees of freedom.
    p_corrected = (2 * t.sf(abs(mean_diff / se_corrected), K - 1)
                   if se_corrected > 0 else np.nan)
    p_naive = (2 * t.sf(abs(mean_diff / se_naive), K - 1)
               if se_naive > 0 else np.nan)
    margin = t.ppf(0.975, K - 1) * se_corrected

    return {
        "family": family,
        "model": tested["model"],
        "sex": tested["sex"],
        "tested_pipeline": tested["pipeline"],
        "reference_pipeline": reference["pipeline"],
        "tested_mae": tested["mean_mae"],
        "reference_mae": reference["mean_mae"],
        "mean_difference": mean_diff,  # reference MAE - tested MAE
        "ci95_lower": mean_diff - margin,
        "ci95_upper": mean_diff + margin,
        "folds_favouring_tested": int((d > 0).sum()),
        "p_naive_t": p_naive,
        "p_nadeau_bengio": p_corrected,
        "best_single_reference": best_single,
    }


df = pd.read_csv(INPUT_CSV)
df = df[~df["model"].str.contains("dummy|baseline", case=False, na=False)].copy()
# Ensemble rows use model names such as 'ensemble_extratrees'.
df["model"] = df["model"].str.replace(r"^ensemble_", "", regex=True)

required = ["pipeline", "model", "sex", "mean_mae", *FOLDS]
if df[required].isna().any().any():
    raise ValueError("Missing values in required input columns or fold MAEs.")
if df.duplicated(["model", "sex", "pipeline"]).any():
    raise ValueError("Expected one row per model, sex and pipeline.")

rows = []
for (model, sex), group in df.groupby(["model", "sex"]):
    group = group.set_index("pipeline", drop=False)
    if not {"all_pipelines", "ensemble"}.issubset(group.index):
        raise ValueError(f"Missing all_pipelines or ensemble for {model}, {sex}.")

    aggregation = group.loc["all_pipelines"]
    ensemble = group.loc["ensemble"]
    singles = group.drop(index=["all_pipelines", "ensemble"])
    best_single = singles["mean_mae"].idxmin()

    for _, single in singles.iterrows():
        rows.append(test(aggregation, single, "aggregation_vs_single",
                         single["pipeline"] == best_single))
        rows.append(test(ensemble, single, "ensemble_vs_single",
                         single["pipeline"] == best_single))

    rows.append(test(aggregation, ensemble, "aggregation_vs_ensemble"))

results = pd.DataFrame(rows)
# Bonferroni adjustment is performed SEPARATELY for each comparison family.
results["tests_in_family"] = results.groupby("family")["family"].transform("size")
results["p_bonferroni"] = (results["p_nadeau_bengio"] * results["tests_in_family"]).clip(upper=1)
results = results.sort_values(["family", "model", "sex", "reference_pipeline"])

output = Path(INPUT_CSV).with_name(Path(INPUT_CSV).stem + "_corrected_tests.csv")
results.to_csv(output, index=False)
print(f"Saved {len(results)} comparisons to {output}")
