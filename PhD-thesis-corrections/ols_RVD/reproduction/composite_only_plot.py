"""Generate only the three-panel composite summary figure on a local laptop.

Input: df_tidy.csv alongside this script and dataset TSVs under TABULAR_DIRS.
Output: composite_summary_figure.png alongside this script.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind
import seaborn as sns
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DF_TIDY_PATH = SCRIPT_DIR / "df_tidy.csv"
OUTPUT_DIR = SCRIPT_DIR

# Dataset name -> tabular directory
TABULAR_DIRS = {
    "ds002345": Path("/home/jacob/Desktop/duckysets/ds002345_nipoppy/ds002345_nipoppy/tabular"),
    "ds003592": Path("/home/jacob/Desktop/duckysets/ds003592_nipoppyy/ds003592_nipoppy/tabular"),
    "ds005752": Path("/home/jacob/Desktop/duckysets/ds005752_nipoppy/ds005752_nipoppy/tabular"),
    "Rockland": Path("/home/jacob/Desktop/duckysets/NKI_nipoppy/NKI_nipoppy/tabular"),
    "preventAD": Path("/home/jacob/Desktop/duckysets/preventAD/preventAD/tabular"),
}

def load_tabular_data(tabular_path: Path):
    """Load all TSV files inside a dataset's tabular directory."""
    dfs = {}

    if not tabular_path.exists():
        print(f"Warning: tabular directory does not exist: {tabular_path}")
        return dfs

    for tsv in tabular_path.glob("*.tsv"):
        try:
            dfs[tsv.stem] = pd.read_csv(tsv, sep="\t")
        except Exception as exc:
            print(f"Warning: could not read {tsv}: {exc}")

    return dfs


def extract_demographics(dataset_name: str, dfs: dict):
    """Dataset-specific logic to extract age and sex information."""
    df_demo = None
    dataset_lower = dataset_name.lower()

    # PREVENT-AD logic
    if dataset_lower == 'preventad':
        # --- 1. Extract Sex (Subject-Level) ---
        df_sex = pd.DataFrame(columns=['subject', 'sex'])
        if 'demographics' in dfs:
            d = dfs['demographics'].copy()
            if 'participant_id' in d.columns and 'Sex' in d.columns:
                d['participant_id'] = d['participant_id'].astype(str).str.strip().apply(
                    lambda x: f"sub-{x}" if not x.startswith('sub-') else x
                )
                df_sex = d[['participant_id', 'Sex']].rename(columns={'participant_id': 'subject', 'Sex': 'sex'})

        # --- 2. Extract Age (Session-Level) ---
        age_dfs = []

        # Source A: mci_status.tsv
        if 'mci_status' in dfs:
            mci = dfs['mci_status'].copy()
            if 'participant_id' in mci.columns:
                mci['subject'] = mci['participant_id'].astype(str).str.strip().apply(
                    lambda x: f"sub-{x}" if not x.startswith('sub-') else x
                )
            
            age_col = None
            if 'Candidate_Age' in mci.columns: age_col = 'Candidate_Age'
            elif 'Age' in mci.columns: age_col = 'Age'
            elif 'age_months' in mci.columns: age_col = 'age_months'
            elif len(mci.columns) > 3 and mci.iloc[:, 3].dtype.kind in 'fi':
                 if 'Unnamed: 3' in mci.columns: age_col = 'Unnamed: 3'
            
            if age_col and 'subject' in mci.columns and 'visit_id' in mci.columns:
                mci['age'] = pd.to_numeric(mci[age_col], errors='coerce') / 12.0
                
                v1 = mci[['subject', 'visit_id', 'age']].copy()
                v1['session'] = v1['visit_id'].astype(str).str.strip().apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                v2 = mci[['subject', 'visit_id', 'age']].copy()
                v2['session'] = v2['visit_id'].astype(str).str.strip().apply(lambda x: x.replace('PREFU', 'FU')).apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                v3 = mci[['subject', 'visit_id', 'age']].copy()
                v3['session'] = v3['visit_id'].astype(str).str.strip().apply(lambda x: x.replace('NAPFU', 'FU')).apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)

                age_dfs.extend([v1[['subject', 'session', 'age']], v2[['subject', 'session', 'age']], v3[['subject', 'session', 'age']]])

        # Source B: mri_sessions-phase1.tsv
        if 'mri_sessions-phase1' in dfs:
            mri = dfs['mri_sessions-phase1'].copy()
            if 'participant_id' in mri.columns:
                mri['subject'] = mri['participant_id'].astype(str).str.strip().apply(
                    lambda x: f"sub-{x}" if not x.startswith('sub-') else x
                )
            
            if 'age' in mri.columns and 'subject' in mri.columns and 'session_id' in mri.columns:
                mri['age_years'] = pd.to_numeric(mri['age'], errors='coerce') / 12.0
                
                v1 = mri[['subject', 'session_id', 'age_years']].copy()
                v1['session'] = v1['session_id'].astype(str).str.strip().apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                v2 = mri[['subject', 'session_id', 'age_years']].copy()
                v2['session'] = v2['session_id'].astype(str).str.strip().apply(lambda x: x.replace('PREFU', 'FU')).apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                v3 = mri[['subject', 'session_id', 'age_years']].copy()
                v3['session'] = v3['session_id'].astype(str).str.strip().apply(lambda x: x.replace('NAPFU', 'FU')).apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                
                age_dfs.extend([v1[['subject', 'session', 'age_years']].rename(columns={'age_years':'age'}), 
                                v2[['subject', 'session', 'age_years']].rename(columns={'age_years':'age'}), 
                                v3[['subject', 'session', 'age_years']].rename(columns={'age_years':'age'})])

        if age_dfs:
            df_combined_ages = pd.concat(age_dfs, ignore_index=True)
            df_combined_ages = df_combined_ages.drop_duplicates(subset=['subject', 'session'], keep='first')
            if not df_sex.empty:
                df_demo = df_combined_ages.merge(df_sex, on='subject', how='left')
            else:
                df_demo = df_combined_ages
                df_demo['sex'] = np.nan
        else:
            df_demo = pd.DataFrame(columns=['subject', 'session', 'age', 'sex'])

    elif dataset_lower == 'ds005752':
        df = dfs.get('participants', pd.DataFrame())
        if not df.empty:
            df_demo = df[['participant_id', 'age', 'sex']].rename(columns={'participant_id': 'subject'})
    elif dataset_lower == 'ds003592':
        df = dfs.get('participants', pd.DataFrame())
        if not df.empty:
            df_demo = df[['participant_id', 'age', 'sex']].rename(columns={'participant_id': 'subject'})
    elif 'rockland' in dataset_lower or 'nki' in dataset_lower:
        key = next((k for k in dfs.keys() if 'participants' in k), None)
        if key:
            df = dfs[key]
            if 'participant_id' in df.columns:
                df_demo = df.rename(columns={'participant_id': 'subject'})
                if 'subject' in df_demo.columns:
                    df_demo['subject'] = df_demo['subject'].astype(str).apply(lambda x: f"sub-{x}" if not x.startswith('sub-') else x)
                if 'session_id' in df_demo.columns:
                    df_demo = df_demo.rename(columns={'session_id': 'session'})
                    df_demo['session'] = df_demo['session'].astype(str).apply(lambda x: f"ses-{x}" if not x.startswith('ses-') else x)
                cols = ['subject']
                if 'session' in df_demo.columns: cols.append('session')
                if 'age' in df_demo.columns: cols.append('age')
                if 'sex' in df_demo.columns: cols.append('sex')
                df_demo = df_demo[cols]
    else:
        if 'participants' in dfs:
            df_demo = dfs['participants'].rename(columns={'participant_id': 'subject'})

    # Normalize Output Columns
    if df_demo is not None and not df_demo.empty:
        for col in ['subject', 'session', 'age', 'sex']:
            if col not in df_demo.columns:
                df_demo[col] = np.nan
                
        # Value Cleanup
        if 'age' in df_demo.columns:
            df_demo['age'] = pd.to_numeric(df_demo['age'].astype(str).str.split(',').str[0].replace('n/a', np.nan), errors='coerce')
        if 'sex' in df_demo.columns:
            s = df_demo['sex'].astype(str).str.split(',').str[0].str.upper()
            s = s.replace({'MALE': 'M', 'FEMALE': 'F', 'nan': np.nan, 'N/A': np.nan})
            df_demo['sex'] = s
            
        return df_demo[['subject', 'session', 'age', 'sex']]
    else:
        return pd.DataFrame(columns=['subject', 'session', 'age', 'sex'])


def shorten_pipeline_name(pipeline_name):
    mapping = {
        'freesurfer741ants243': 'FS741',
        'samseg8001ants243': 'Samseg8', 
        'freesurfer8001ants243': 'FS8001',
        'fslanat6071ants243': 'FSL6071'
    }
    return mapping.get(pipeline_name, pipeline_name)


def get_structure_order():
    base_structures = ['Thalamus', 'Caudate', 'Putamen', 'Pallidum', 'Hippocampus', 'Amygdala', 'Accumbens-area']
    ordered_structures = []
    for struct in base_structures:
        ordered_structures.extend([f'Left-{struct}', f'Right-{struct}'])
    ordered_structures.append('Brainstem')
    return ordered_structures


def filter_complete_pipelines(df_tidy):
    """
    Return subset of df_tidy using STRICT Session-Level Complete Case Analysis.
    """
    required_pipelines = {
        'fslanat6071ants243',
        'freesurfer741ants243',
        'freesurfer8001ants243',
        'samseg8001ants243'
    }

    print(f"Applying Strict Filtering... Initial: {len(df_tidy)}")
    
    # 0. Sanitize: Drop rows with volume <= 0
    if 'volume_mm3' in df_tidy.columns:
        df_tidy = df_tidy[df_tidy['volume_mm3'] > 0]

    # 1. Filter to required pipelines ONLY first
    df_tidy = df_tidy[df_tidy['pipeline'].isin(required_pipelines)].copy()

    # 2. Count pipelines per structure per session
    counts = (
        df_tidy.groupby(['dataset', 'subject', 'session', 'structure'])['pipeline']
        .nunique()
        .reset_index(name='n_pipelines')
    )

    # 3. Identify "Bad Sessions": Any session that has at least one structure with < 4 pipelines
    incomplete_structures = counts[counts['n_pipelines'] < len(required_pipelines)]
    bad_sessions = incomplete_structures[['dataset', 'subject', 'session']].drop_duplicates()
    
    if len(bad_sessions) > 0:
        # 4. Perform Anti-Join to drop these bad sessions entirely
        merged = df_tidy.merge(bad_sessions, 
                               on=['dataset', 'subject', 'session'], 
                               how='left', 
                               indicator=True)
        df_filtered = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
        print(f"Dropped {len(bad_sessions)} incomplete sessions.")
    else:
        df_filtered = df_tidy.copy()
    
    print(f"Filtered: {len(df_filtered)}")
    return df_filtered


def create_composite_figure(mean_diff_df, corr_df, sex_df, output_dir):
    """
    Create a composite figure with 3 VERTICALLY arranged heatmaps.
    
    OPTIMIZED FOR MICCAI (LNCS Format):
    - Strict vertical stacking (3 rows, 1 col).
    - Shared X-axis (labels only on bottom).
    - Compact Height (approx 11 inches).
    - Includes 'A.', 'B.', 'C.' panel labels with ORIGINAL descriptive text.
    - REDUCED FONT SIZES to maximize whitespace.
    """
    print("Generating Composite MICCAI Figure (Vertical Compact + Small Fonts)...")
    
    structure_order = get_structure_order()
    
    # --- Prepare Matrices (Standard) ---
    # 1. Mean Diff
    md_sub = mean_diff_df[mean_diff_df['structure'].isin(structure_order)].copy()
    md_sub['structure'] = pd.Categorical(md_sub['structure'], categories=structure_order, ordered=True)
    md_sub = md_sub.sort_values('structure')
    md_pivot = md_sub.pivot(index='structure', columns='pipeline_pair', values='volume_diff')
    
    # 2. Age Correlation
    c_sub = corr_df[corr_df['structure'].isin(structure_order)].copy()
    c_sub['structure'] = pd.Categorical(c_sub['structure'], categories=structure_order, ordered=True)
    c_sub = c_sub.sort_values('structure')
    corr_pivot = c_sub.pivot(index='structure', columns='pipeline_pair', values='r')
    p_corr_pivot = c_sub.pivot(index='structure', columns='pipeline_pair', values='p_adj')
    
    # 3. Sex Effect
    s_sub = sex_df[sex_df['structure'].isin(structure_order)].copy()
    s_sub['structure'] = pd.Categorical(s_sub['structure'], categories=structure_order, ordered=True)
    s_sub = s_sub.sort_values('structure')
    sex_pivot = s_sub.pivot(index='structure', columns='pipeline_pair', values='cohen_d')
    p_sex_pivot = s_sub.pivot(index='structure', columns='pipeline_pair', values='p_adj')

    # Align columns
    all_cols = list(md_pivot.columns)
    md_pivot = md_pivot.reindex(columns=all_cols)
    corr_pivot = corr_pivot.reindex(columns=all_cols)
    p_corr_pivot = p_corr_pivot.reindex(columns=all_cols)
    sex_pivot = sex_pivot.reindex(columns=all_cols)
    p_sex_pivot = p_sex_pivot.reindex(columns=all_cols)

    # --- Annotation Logic ---

    def strict_fmt(x):
        return '{:.2f}'.format(x) if pd.notnull(x) else ''

    annot_md = md_pivot.applymap(strict_fmt)

    annot_corr = corr_pivot.applymap(strict_fmt)
    mask_corr = (p_corr_pivot >= 0.05) | (p_corr_pivot.isna())
    annot_corr = annot_corr.mask(mask_corr, '')
    
    annot_sex = sex_pivot.applymap(strict_fmt)
    mask_sex = (p_sex_pivot >= 0.05) | (p_sex_pivot.isna())
    annot_sex = annot_sex.mask(mask_sex, '')

    # --- Plotting ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    
    # Tight spacing between panels
    plt.subplots_adjust(hspace=0.15)

    # Common heatmap args
    heatmap_args = {
        'fmt': '',
        'annot_kws': {"size": 8},  # <--- CHANGED: Reduced from 9 to 8
        'cbar_kws': {'pad': 0.02, 'aspect': 30}
    }

    # Plot A: Mean Diff
    sns.heatmap(md_pivot, ax=axes[0], annot=annot_md, cmap='viridis', 
                cbar_kws={'label': 'Mean Rel. Diff', 'pad': 0.02, 'aspect': 30}, 
                fmt='', annot_kws={"size": 8})
    # <--- CHANGED: Title size 11 -> 10
    axes[0].set_title('A. Mean Relative Volume Difference by Structure', fontsize=10, loc='left', fontweight='bold')
    axes[0].set_ylabel('') 
    
    # Plot B: Age Correlation
    sns.heatmap(corr_pivot, ax=axes[1], annot=annot_corr, cmap='coolwarm', center=0, 
                cbar_kws={'label': 'Spearman r', 'pad': 0.02, 'aspect': 30},
                fmt='', annot_kws={"size": 8})
    # <--- CHANGED: Title size 11 -> 10, Y-label size 11 -> 10
    axes[1].set_title('B. Spearman Correlation of Relative Volume Differences with Age (significant only)', fontsize=10, loc='left', fontweight='bold')
    axes[1].set_ylabel('Structure', fontsize=10, fontweight='bold')
    
    # Plot C: Sex Effect
    sns.heatmap(sex_pivot, ax=axes[2], annot=annot_sex, cmap='vlag', center=0, 
                cbar_kws={'label': "Cohen's d", 'pad': 0.02, 'aspect': 30},
                fmt='', annot_kws={"size": 8})
    # <--- CHANGED: Title size 11 -> 10, Label size 11 -> 10
    axes[2].set_title("C. Sex Effect (Cohen's d) on Relative Volume Differences (significant only)", fontsize=10, loc='left', fontweight='bold')
    axes[2].set_xlabel('Pipeline Pair', fontsize=10)
    axes[2].set_ylabel('')

    # --- Global Formatting ---
    for i, ax in enumerate(axes):
        # Y-ticks <--- CHANGED: Reduced from 10 to 8
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
        
        # X-ticks (only visible on bottom plot due to sharex) <--- CHANGED: Reduced from 10 to 8
        if i == 2:
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
            
        # Gridlines for clarity
        ax.grid(False)
        ax.tick_params(which="major", bottom=False, left=False)

    plt.savefig(output_dir / 'composite_summary_figure.png', bbox_inches='tight', dpi=300)
    plt.close()


def resolve_tabular_dir(dataset_name):
    """Resolve df_tidy dataset labels to the configured tabular directories."""
    dataset_lower = str(dataset_name).lower()

    if dataset_lower == "ds002345":
        return TABULAR_DIRS["ds002345"]
    if dataset_lower == "ds003592":
        return TABULAR_DIRS["ds003592"]
    if dataset_lower == "ds005752":
        return TABULAR_DIRS["ds005752"]
    if dataset_lower == "preventad":
        return TABULAR_DIRS["preventAD"]
    if "rockland" in dataset_lower or "nki" in dataset_lower:
        return TABULAR_DIRS["Rockland"]

    return None


def main():
    if not DF_TIDY_PATH.is_file():
        raise FileNotFoundError(f"Missing input CSV: {DF_TIDY_PATH}")

    print(f"Loading: {DF_TIDY_PATH}")
    df = pd.read_csv(DF_TIDY_PATH)
    df["volume_mm3"] = pd.to_numeric(df["volume_mm3"], errors="coerce")
    df = df.dropna(subset=["volume_mm3"])
    df = filter_complete_pipelines(df)
    df = df[df["structure"].isin(get_structure_order())].copy()
    if df.empty:
        print("No valid rows remain after filtering; no figure created.")
        return

    # Match original CI demographic extraction, with paths from the laptop script.
    age_mapping = {}
    sex_mapping = {}
    for dataset_name in df["dataset"].dropna().unique():
        tabular_dir = resolve_tabular_dir(dataset_name)
        if tabular_dir is None:
            print(f"Warning: no tabular directory for {dataset_name}")
            continue
        dfs = load_tabular_data(tabular_dir)
        demographics = extract_demographics(dataset_name, dfs)
        if demographics.empty:
            print(f"Warning: no demographic data for {dataset_name}")
            continue
        for _, row in demographics.iterrows():
            subject = str(row["subject"]).strip()
            session = str(row["session"]).strip() if pd.notna(row["session"]) else np.nan
            if pd.notna(session) and session != "nan":
                age_mapping[(dataset_name, subject, session)] = row["age"]
                sex_mapping[(dataset_name, subject, session)] = row["sex"]
                sex_mapping[(dataset_name, subject)] = row["sex"]
            else:
                age_mapping[(dataset_name, subject)] = row["age"]
                sex_mapping[(dataset_name, subject)] = row["sex"]

    def demographic_value(row, mapping):
        value = mapping.get((row["dataset"], row["subject"], row["session"]), np.nan)
        if pd.isna(value):
            value = mapping.get((row["dataset"], row["subject"]), np.nan)
        return value

    df["age"] = df.apply(lambda row: demographic_value(row, age_mapping), axis=1)
    df["sex"] = df.apply(lambda row: demographic_value(row, sex_mapping), axis=1)
    print(f"Rows with demographics mapped: {len(df)}")

    # Pairwise relative differences (identical formula to the CI script).
    pairwise_diffs = []
    pipelines = df["pipeline"].unique()
    for pipe1, pipe2 in itertools.combinations(pipelines, 2):
        df1 = df[df["pipeline"] == pipe1]
        df2 = df[df["pipeline"] == pipe2]
        merged = df1.merge(df2, on=["dataset", "subject", "session", "structure"],
                           suffixes=(f"_{pipe1}", f"_{pipe2}"))
        mean_vol = (merged[f"volume_mm3_{pipe1}"] + merged[f"volume_mm3_{pipe2}"]) / 2.0
        abs_diff = (merged[f"volume_mm3_{pipe1}"] - merged[f"volume_mm3_{pipe2}"]).abs()
        merged["volume_diff"] = abs_diff / mean_vol.replace(0, np.nan)
        merged["pipeline_pair"] = f"{shorten_pipeline_name(pipe1)}_vs_{shorten_pipeline_name(pipe2)}"
        merged["age"] = merged[f"age_{pipe1}"].combine_first(merged[f"age_{pipe2}"])
        merged["sex"] = merged[f"sex_{pipe1}"].combine_first(merged[f"sex_{pipe2}"])
        pairwise_diffs.append(merged[["dataset", "subject", "session", "structure",
                                      "pipeline_pair", "volume_diff", "age", "sex"]])

    if not pairwise_diffs:
        print("No pairwise pipeline comparisons; no figure created.")
        return
    df_diff = pd.concat(pairwise_diffs, ignore_index=True)

    # A: Mean relative volume differences.
    mean_diff_df = df_diff.groupby(["pipeline_pair", "structure"])["volume_diff"].mean().reset_index()

    # B: Spearman age correlations and Bonferroni-adjusted p-values.
    df_age = df_diff[["dataset", "subject", "session", "pipeline_pair", "structure", "volume_diff", "age"]].copy()
    df_age["volume_diff"] = pd.to_numeric(df_age["volume_diff"], errors="coerce")
    df_age["age"] = pd.to_numeric(df_age["age"], errors="coerce")
    corr_results = []
    for (pair, struct), g in df_age.groupby(["pipeline_pair", "structure"]):
        g = g.dropna(subset=["volume_diff", "age"])
        n = g.groupby(["dataset", "subject", "session"]).ngroups
        if n < 3:
            continue
        try:
            r, p = spearmanr(g["volume_diff"], g["age"])
        except ValueError:
            r, p = np.nan, np.nan
        corr_results.append({"pipeline_pair": pair, "structure": struct, "r": r, "p": p, "n": n})
    corr_df = pd.DataFrame(corr_results, columns=["pipeline_pair", "structure", "r", "p", "n"]).dropna(subset=["r", "p"])
    if not corr_df.empty:
        corr_df["p_adj"] = np.minimum(corr_df["p"] * len(corr_df), 1.0)

    # C: Welch's t-test and Cohen's d for sex effects.
    df_sex = df_diff[["dataset", "subject", "session", "pipeline_pair", "structure", "volume_diff", "sex"]].copy()
    df_sex["volume_diff"] = pd.to_numeric(df_sex["volume_diff"], errors="coerce")
    sex_results = []
    for (pair, struct), g in df_sex.groupby(["pipeline_pair", "structure"]):
        g = g.dropna(subset=["volume_diff", "sex"])
        n = g.groupby(["dataset", "subject", "session"]).ngroups
        males = g[g["sex"].str.lower().str.startswith("m")]["volume_diff"]
        females = g[g["sex"].str.lower().str.startswith("f")]["volume_diff"]
        if len(males) < 2 or len(females) < 2:
            continue
        t, p = ttest_ind(males, females, equal_var=False)
        cohen_d = (males.mean() - females.mean()) / np.sqrt((males.std() ** 2 + females.std() ** 2) / 2)
        sex_results.append({"pipeline_pair": pair, "structure": struct,
                            "t": t, "p": p, "cohen_d": cohen_d, "n": n})
    sex_df = pd.DataFrame(sex_results, columns=["pipeline_pair", "structure", "t", "p", "cohen_d", "n"]).dropna(subset=["t", "p"])
    if not sex_df.empty:
        sex_df["p_adj"] = np.minimum(sex_df["p"] * len(sex_df), 1.0)

    if mean_diff_df.empty or corr_df.empty or sex_df.empty:
        print("Skipping composite figure: insufficient data for one or more panels.")
        return

    # Only output image; no separate heatmaps, CSV reports, or age figure.
    create_composite_figure(mean_diff_df, corr_df, sex_df, OUTPUT_DIR)
    print(f"Saved: {OUTPUT_DIR / 'composite_summary_figure.png'}")


if __name__ == "__main__":
    main()
