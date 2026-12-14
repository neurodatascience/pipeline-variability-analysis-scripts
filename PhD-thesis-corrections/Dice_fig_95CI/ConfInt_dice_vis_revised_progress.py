import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
INPUT_FILE = "dice_overlap_tidy.csv"
OUTPUT_FILE = "dice_overlap_summary_heatmap.png"
CI_OUTPUT_FILE = "dice_overlap_bootstrap_ci.csv"

# Bootstrap settings
N_BOOT = 2000        # number of bootstrap resamples
CI_LEVEL = 95        # confidence level (%)
RANDOM_SEED = 0      # for reproducibility

# -----------------------------------------------------------------------------
# Mappings & Helpers
# -----------------------------------------------------------------------------
def shorten_pipeline_name(pipeline_name):
    """Maps long pipeline names to short acronyms matching userscript3.py"""
    mapping = {
        'freesurfer741ants243': 'FS741',
        'samseg8001ants243': 'Samseg8', 
        'freesurfer8001ants243': 'FS8001',
        'fslanat6071ants243': 'FSL6071'
    }
    return mapping.get(pipeline_name, pipeline_name)

def clean_structure_names(df):
    """
    Normalizes structure names from the raw CSV (e.g., 'Left-Thalamus-Proper')
    to the cleaner style used in userscript3 (e.g., 'Left-Thalamus').
    """
    # Remove '-Proper' suffix
    df['structure'] = df['structure'].str.replace('-Proper', '', regex=False)
    # Rename Brain-Stem
    df['structure'] = df['structure'].replace('Brain-Stem/4thVentricle', 'Brainstem')
    return df

def get_structure_order():
    """Defines the standard anatomical order for the Y-axis."""
    base_structures = ['Thalamus', 'Caudate', 'Putamen', 'Pallidum', 'Hippocampus', 'Amygdala', 'Accumbens-area']
    ordered_structures = []
    for struct in base_structures:
        ordered_structures.extend([f'Left-{struct}', f'Right-{struct}'])
    ordered_structures.append('Brainstem')
    return ordered_structures

def bootstrap_dice_ci(df, subject_col, group_cols=('structure', 'pipeline_pair'),
                       n_boot=N_BOOT, ci=CI_LEVEL, seed=RANDOM_SEED):
    """
    Subject-cluster bootstrap CI for the original row/session-weighted mean Dice
    per structure and pipeline pair.

    The point estimate shown in the heatmap is the arithmetic mean across all
    available rows/sessions within each structure x pipeline-pair cell. To obtain
    a confidence interval for that same estimator while respecting repeated
    sessions within subjects, subjects are treated as bootstrap clusters.

    This implementation is optimized by storing, for each subject:
      - the sum of Dice values across that subject's sessions
      - the number of Dice observations for that subject

    For each bootstrap replicate, subjects are sampled with replacement. The
    replicate mean is then computed from the sampled subject-level sums and
    counts, which is mathematically equivalent to concatenating all sampled
    session rows but substantially faster.
    """
    rng = np.random.default_rng(seed)
    lo_pct, hi_pct = (100 - ci) / 2, 100 - (100 - ci) / 2
    records = []

    grouped = list(df.groupby(list(group_cols)))

    iterator = grouped
    if tqdm is not None:
        iterator = tqdm(grouped, desc="Bootstrap groups", unit="group")

    for group_idx, (keys, sub_df) in enumerate(iterator, start=1):
        # Original estimator used by the heatmap: mean across all rows/sessions.
        mean_dice = sub_df['dice'].mean()

        # One row per subject containing the total Dice sum and number of rows.
        subject_stats = (
            sub_df.groupby(subject_col)['dice']
            .agg(['sum', 'count'])
            .dropna()
        )

        n_subjects = len(subject_stats)

        if n_subjects < 2:
            lo, hi = np.nan, np.nan
        else:
            sums = subject_stats['sum'].to_numpy(dtype=float)
            counts = subject_stats['count'].to_numpy(dtype=float)

            boot_means = np.empty(n_boot, dtype=float)

            # Chunking avoids constructing one very large bootstrap index matrix.
            chunk_size = 250
            for start in range(0, n_boot, chunk_size):
                stop = min(start + chunk_size, n_boot)
                m = stop - start

                sampled_idx = rng.integers(
                    0, n_subjects,
                    size=(m, n_subjects)
                )

                sampled_sums = sums[sampled_idx].sum(axis=1)
                sampled_counts = counts[sampled_idx].sum(axis=1)
                boot_means[start:stop] = sampled_sums / sampled_counts

            lo, hi = np.percentile(boot_means, [lo_pct, hi_pct])

        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        record = dict(zip(group_cols, key_tuple))
        record.update(
            mean_dice=mean_dice,
            ci_lo=lo,
            ci_hi=hi,
            n_subjects=n_subjects,
            n_observations=len(sub_df)
        )
        records.append(record)

        # Fallback progress reporting when tqdm is unavailable.
        if tqdm is None:
            print(
                f"Completed bootstrap group {group_idx}/{len(grouped)}: "
                f"{record['structure']} | {record['pipeline_pair']}"
            )

    return pd.DataFrame(records)


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    file_path = Path(INPUT_FILE)
    if not file_path.exists():
        print(f"Error: Could not find {INPUT_FILE} in the current directory.")
        return

    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(file_path)

    # --- Calculate N (Total Scans/Sessions) ---
    if 'session' in df.columns:
        n_scans = df[['subject', 'session']].drop_duplicates().shape[0]
    else:
        print("Warning: 'session' column not found. Counting unique 'subject' entries.")
        n_scans = df['subject'].nunique()

    # 1. Clean Data
    df = clean_structure_names(df)
    
    # 2. Create Short Pipeline Pair Names (X-Axis)
    df['p1_short'] = df['pipeline1'].apply(shorten_pipeline_name)
    df['p2_short'] = df['pipeline2'].apply(shorten_pipeline_name)
    df['pipeline_pair'] = df['p1_short'] + "_vs_" + df['p2_short']

    # 3. Aggregate: Calculate Mean Dice per Structure per Pair
    mean_dice_df = df.groupby(['structure', 'pipeline_pair'])['dice'].mean().reset_index()

    # 3b. Subject-cluster bootstrap CIs for the same row/session-weighted mean
    #     displayed in the heatmap. Subjects are resampled as clusters so
    #     repeated sessions within a subject remain together.
    print(f"Computing {N_BOOT}-iteration subject-level bootstrap CIs...")
    ci_df = bootstrap_dice_ci(df, subject_col='subject')
    ci_df.to_csv(CI_OUTPUT_FILE, index=False)
    print(f"Saved bootstrap CI table to: {CI_OUTPUT_FILE}")

    # 4. Pivot for Heatmap
    heatmap_data = mean_dice_df.pivot(index='structure', columns='pipeline_pair', values='dice')

    # 5. Sort Rows (Structures)
    structure_order = get_structure_order()
    existing_structures = [s for s in structure_order if s in heatmap_data.index]
    heatmap_data = heatmap_data.reindex(existing_structures)

    # 6. Plotting
    # --- MODIFIED: height bumped slightly (6 -> 7.5) to fit two-line annotations ---
    plt.figure(figsize=(10, 7.5))
    sns.set_style("white")

    # Format annotations: original row/session-weighted mean Dice plus its
    # subject-cluster bootstrap 95% CI below. The bootstrap targets the same
    # estimator as the displayed heatmap mean.
    ci_lo_pivot = ci_df.pivot(index='structure', columns='pipeline_pair', values='ci_lo') \
                       .reindex(index=heatmap_data.index, columns=heatmap_data.columns)
    ci_hi_pivot = ci_df.pivot(index='structure', columns='pipeline_pair', values='ci_hi') \
                       .reindex(index=heatmap_data.index, columns=heatmap_data.columns)

    annot_data = heatmap_data.copy().astype(object)
    for r in heatmap_data.index:
        for c in heatmap_data.columns:
            mean_v = heatmap_data.loc[r, c]
            if pd.isna(mean_v):
                annot_data.loc[r, c] = ""
                continue
            lo_v, hi_v = ci_lo_pivot.loc[r, c], ci_hi_pivot.loc[r, c]
            if pd.isna(lo_v) or pd.isna(hi_v):
                annot_data.loc[r, c] = f"{mean_v:.2f}"
            else:
                annot_data.loc[r, c] = f"{mean_v:.2f}\n[{lo_v:.2f},{hi_v:.2f}]"

    # Create Heatmap
    ax = sns.heatmap(
        heatmap_data, 
        annot=annot_data, 
        fmt='', 
        annot_kws={'size': 7.5, 'linespacing': 1.4},
        cmap='viridis', 
        vmin=0.5, vmax=1.0,
        cbar_kws={'label': 'Mean Dice Score'},
        linewidths=0.5
    )

    # Title with Mean and Correct N
    plt.title(f'Mean Pairwise Dice Overlap by Structure (n={n_scans})\n'
              f'[95% CI], subject-cluster bootstrap, {N_BOOT} resamples',
              fontsize=13, fontweight='bold', pad=20)
    plt.ylabel('')
    plt.xlabel('')
    
    # Rotate X-axis labels for readability
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    output_path = Path(OUTPUT_FILE)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Successfully saved heatmap to: {output_path}")

if __name__ == "__main__":
    main()
