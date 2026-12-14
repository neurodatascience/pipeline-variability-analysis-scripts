"""Reproduce Figure 4 (A-C) and add demographic-adjusted panel D.

Inputs: df_tidy.csv and the original dataset TSVs (or --demographics-csv).
Outputs: four-panel composite_summary_figure.png/.pdf and analysis CSV files.

Run: python composite_figure_joint_age_sex.py
     python composite_figure_joint_age_sex.py --df-tidy ... --demographics-csv ...
"""
import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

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

def resolve_tabular_dir(dataset_name):
    """
    Resolve dataset names to their configured demographic TSV directories.
    Handles capitalization differences and alternate names for Rockland/NKI.
    """
    dataset_lower = str(dataset_name).strip().lower()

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
            s = s.replace({'MALE': 'M', 'FEMALE': 'F', 'NAN': np.nan, 'N/A': np.nan, 'NA': np.nan, 'NONE': np.nan, '': np.nan})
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



# Exactly six pipeline pairs x fifteen structures: 90 hypothesis tests per family.
N_COMPARISONS = 6 * len(get_structure_order())
ALPHA = 0.05
# Preserve the direction of names as printed in thesis Figure 4.
PIPELINE_ORDER = [
    'fslanat6071ants243', 'freesurfer8001ants243',
    'freesurfer741ants243', 'samseg8001ants243'
]
PAIRS = [f'{shorten_pipeline_name(a)}_vs_{shorten_pipeline_name(b)}'
         for a, b in itertools.combinations(PIPELINE_ORDER, 2)]
PAIR_ORDER = sorted(PAIRS)


def normalize_sex(value):
    """0=female, 1=male; unrecognized values are missing (never guessed)."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper().split(',')[0]
    if s in ('F', 'FEMALE', 'WOMAN', '0', '0.0'):
        return 0.0
    if s in ('M', 'MALE', 'MAN', '1', '1.0'):
        return 1.0
    return np.nan


def demographic_table(df, override_path=None):
    """Map demographics to each scan, retaining the existing TSV extraction rules.

    Optional CSV has columns dataset,subject,age,sex[,session]; age is in YEARS.
    TSV-based PREVENT-AD age extraction follows the original script's assumption
    that its source ages are in MONTHS. Verify this assumption for local TSVs.
    """
    if override_path is not None:
        demo = pd.read_csv(override_path)
        required = {'dataset', 'subject', 'age', 'sex'}
        if not required.issubset(demo.columns):
            raise ValueError(f'--demographics-csv must contain: {sorted(required)}')
        if 'session' not in demo.columns:
            demo['session'] = np.nan
        demo = demo[['dataset', 'subject', 'session', 'age', 'sex']].copy()
    else:
        parts = []
        for name in df['dataset'].dropna().unique():
            folder = resolve_tabular_dir(name)
            if folder is None:
                warnings.warn(f'No demographic TSV directory configured for {name}')
                continue
            source = load_tabular_data(folder)
            d = extract_demographics(name, source)
            if d.empty:
                warnings.warn(f'No demographic rows extracted for {name}')
                continue
            d = d.copy()
            d.insert(0, 'dataset', name)
            parts.append(d[['dataset', 'subject', 'session', 'age', 'sex']])
        demo = (pd.concat(parts, ignore_index=True) if parts
                else pd.DataFrame(columns=['dataset','subject','session','age','sex']))

    for col in ['dataset', 'subject']:
        demo[col] = demo[col].astype('string').str.strip()
    demo['session'] = demo['session'].astype('string').str.strip()
    demo.loc[demo['session'].str.lower().isin(['nan', 'none', 'n/a', '']).fillna(False),
             'session'] = pd.NA
    demo['age'] = pd.to_numeric(demo['age'], errors='coerce')
    demo['sex'] = demo['sex'].apply(normalize_sex)
    if (demo['age'] <= 0).any():
        warnings.warn('Non-positive ages found; verify source age units and demographics.')

    # Do not silently take an arbitrary row if demographic records disagree.
    for cols, sub in ((['dataset', 'subject', 'session'], demo.dropna(subset=['session'])),
                      (['dataset', 'subject'], demo[demo['session'].isna()])):
        for value in ['age', 'sex']:
            conflicts = sub.groupby(cols, dropna=False)[value].nunique(dropna=True)
            if (conflicts > 1).any():
                raise ValueError(f'Conflicting {value} values for {cols}; fix demographic TSV/CSV.')

    # Primary match at session level, then fallback to a subject-level record.
    # The original script similarly prioritizes matching the exact session.
    scans = df[['dataset', 'subject', 'session']].drop_duplicates().copy()
    for col in ['dataset', 'subject', 'session']:
        scans[col] = scans[col].astype('string').str.strip()
    scan_exact = demo.dropna(subset=['session']).drop_duplicates(
        ['dataset', 'subject', 'session'], keep='first')
    scans = scans.merge(scan_exact, on=['dataset', 'subject', 'session'], how='left')
    subject_demo = demo[demo['session'].isna()].drop_duplicates(['dataset', 'subject'])
    subject_demo = subject_demo.rename(columns={'age':'age_subject', 'sex':'sex_subject'})
    scans = scans.merge(subject_demo[['dataset','subject','age_subject','sex_subject']],
                        on=['dataset','subject'], how='left')
    scans['age'] = scans['age'].combine_first(scans['age_subject'])
    scans['sex'] = scans['sex'].combine_first(scans['sex_subject'])
    scans = scans.drop(columns=['age_subject', 'sex_subject'])
    return scans


def build_rvd_table(df, demographics):
    """One row per dataset / subject / session / structure / pipeline-pair."""
    keys = ['dataset', 'subject', 'session', 'structure']
    scan_keys = ['dataset', 'subject', 'session']
    df = df.copy()
    for col in ['dataset', 'subject', 'session']:
        df[col] = df[col].astype('string').str.strip()
    duplicated = df.duplicated(keys + ['pipeline'], keep=False)
    if duplicated.any():
        raise ValueError(f'{duplicated.sum()} duplicated structure/pipeline scan rows; '
                         'check input before constructing paired differences.')
    df = df.merge(demographics, on=scan_keys, how='left', validate='many_to_one')
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['male'] = df['sex'].apply(normalize_sex)
    diff_parts = []
    for p1, p2 in itertools.combinations(PIPELINE_ORDER, 2):
        a = df[df['pipeline'] == p1][keys + ['volume_mm3']]
        b = df[df['pipeline'] == p2][keys + ['volume_mm3']]
        paired = a.merge(b, on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        paired['rvd'] = (2 * (paired['volume_mm3_a']-paired['volume_mm3_b']).abs()
                         / (paired['volume_mm3_a']+paired['volume_mm3_b']))
        paired['pipeline_pair'] = f'{shorten_pipeline_name(p1)}_vs_{shorten_pipeline_name(p2)}'
        diff_parts.append(paired[keys + ['pipeline_pair', 'rvd']])
    differences = pd.concat(diff_parts, ignore_index=True)
    differences = differences.merge(
        df[scan_keys + ['age', 'male']].drop_duplicates(scan_keys),
        on=scan_keys, how='left', validate='many_to_one')
    differences = differences.rename(columns={'age': 'age_years'})
    differences['subject_cluster'] = (
        differences['dataset'].astype(str) + '::' + differences['subject'].astype(str))
    differences['sex'] = differences['male'].astype('Int64')
    if not np.isfinite(differences['rvd']).all() or (differences['rvd'] < 0).any():
        raise ValueError('RVD includes non-finite or negative values.')
    # Exact zeros can occur for equal outputs; use one data-wide, reported offset.
    n_zero = int((differences['rvd'] == 0).sum())
    positive = differences.loc[differences['rvd'] > 0, 'rvd']
    if positive.empty:
        raise ValueError('All relative volume differences are zero; model cannot be fit.')
    offset = float(0.5 * positive.min()) if n_zero else 0.0
    differences['log_rvd'] = np.log(differences['rvd'] + offset)
    return differences, offset, n_zero


def original_univariate_tests(diff):
    """Panels B/C reproduce the separate tests in the original script."""
    age_rows, sex_rows = [], []
    for (struct, pair), g in diff.groupby(['structure','pipeline_pair'], observed=True):
        ga = g.dropna(subset=['age_years', 'rvd'])
        if len(ga) >= 3 and ga['age_years'].nunique() >= 2 and ga['rvd'].nunique() >= 2:
            rho, p = spearmanr(ga['age_years'], ga['rvd'])
            if np.isfinite(rho) and np.isfinite(p):
                age_rows.append(dict(structure=struct,pipeline_pair=pair,r=float(rho),
                                     p=float(p), n=len(ga)))
        gs = g.dropna(subset=['male','rvd'])
        males = gs.loc[gs['male'] == 1, 'rvd']
        females = gs.loc[gs['male'] == 0, 'rvd']
        if len(males) >= 2 and len(females) >= 2:
            stat, p = ttest_ind(males, females, equal_var=False)
            denom = np.sqrt((males.std(ddof=1)**2 + females.std(ddof=1)**2)/2)
            d = (males.mean()-females.mean()) / denom if denom > 0 else np.nan
            if np.isfinite(p) and np.isfinite(d):
                sex_rows.append(dict(structure=struct,pipeline_pair=pair,
                                     t=float(stat),p=float(p), cohen_d=float(d),
                                     n=len(gs),n_male=len(males),n_female=len(females)))
    age = pd.DataFrame(age_rows, columns=['structure','pipeline_pair','r','p','n'])
    sex = pd.DataFrame(sex_rows, columns=['structure','pipeline_pair','t','p','cohen_d',
                                         'n','n_male','n_female'])
    for tab in (age, sex):
        tab['p_adj'] = (tab['p'] * N_COMPARISONS).clip(upper=1)
        tab['significant'] = tab['p_adj'] < ALPHA
    return age, sex


def partial_r2(full_ssr, reduced_ssr):
    """Fraction of variance LEFT after reduced model that full model explains."""
    if reduced_ssr <= 0 or not np.isfinite(reduced_ssr):
        return np.nan
    return float(np.clip((reduced_ssr - full_ssr) / reduced_ssr, 0, 1))


def robust_f_test(full, constraints):
    """Cluster-robust coefficient Wald F, not the ordinary nested-model F."""
    test = full.f_test(constraints)
    return (float(np.asarray(test.fvalue).item()),
            float(np.asarray(test.pvalue).item()),
            float(test.df_num), float(test.df_denom))


def fit_joint_models(diff, age_tests, sex_tests):
    """90 independent OLS fits, each clustered by dataset-specific subject ID."""
    records = []
    for structure in get_structure_order():
        for pair in PAIR_ORDER:
            row = dict(structure=structure, pipeline_pair=pair, status='not_fit',
                       n=0, n_subjects=0, n_datasets=0)
            g = diff[(diff['structure'] == structure) &
                     (diff['pipeline_pair'] == pair)].dropna(
                         subset=['age_years','male','log_rvd','dataset','subject_cluster']).copy()
            row.update(n=len(g), n_subjects=g['subject_cluster'].nunique(),
                       n_datasets=g['dataset'].nunique(), n_male=int((g['male']==1).sum()),
                       n_female=int((g['male']==0).sum()))
            if (len(g) < 12 or g['subject_cluster'].nunique() < 10 or
                    g['age_years'].nunique() < 2 or g['male'].nunique() != 2 or
                    g['log_rvd'].nunique() < 2):
                row['status'] = 'insufficient variation/observations/clusters'
                records.append(row)
                continue
            try:
                # Nested models use identical complete-case rows and response transform.
                f = 'log_rvd ~ age_years + male + C(dataset)'
                ordinary_full = smf.ols(f, data=g).fit()
                if (np.linalg.matrix_rank(ordinary_full.model.exog) !=
                        ordinary_full.model.exog.shape[1]):
                    row['status'] = 'non-identifiable coefficients (collinearity)'
                    records.append(row)
                    continue
                if g['subject_cluster'].nunique() <= ordinary_full.model.exog.shape[1]:
                    row['status'] = 'too few independent clusters for model complexity'
                    records.append(row)
                    continue
                full = smf.ols(f, data=g).fit(
                    cov_type='cluster', use_t=True,
                    cov_kwds=dict(groups=g['subject_cluster'], use_correction=True,
                                  df_correction=True))
                # Mean-square nested fits used ONLY for partial R2 (variance explained),
                # not for hypothesis testing. Testing uses robust F above.
                dataset_only = smf.ols('log_rvd ~ C(dataset)', data=g).fit()
                no_age = smf.ols('log_rvd ~ male + C(dataset)', data=g).fit()
                no_sex = smf.ols('log_rvd ~ age_years + C(dataset)', data=g).fit()
                age_f, age_fp, age_df1, age_df2 = robust_f_test(full, 'age_years = 0')
                sex_f, sex_fp, sex_df1, sex_df2 = robust_f_test(full, 'male = 0')
                joint_f, joint_fp, joint_df1, joint_df2 = robust_f_test(
                    full, 'age_years = 0, male = 0')
                age_ci = full.conf_int().loc['age_years']
                sex_ci = full.conf_int().loc['male']
                ab = float(full.params['age_years'])
                sb = float(full.params['male'])
                row.update(status='ok',
                           age_beta=ab, age_ci_low=float(age_ci.iloc[0]),
                           age_ci_high=float(age_ci.iloc[1]), age_p=age_fp,
                           age_f=age_f, age_df1=age_df1, age_df2=age_df2,
                           sex_beta=sb, sex_ci_low=float(sex_ci.iloc[0]),
                           sex_ci_high=float(sex_ci.iloc[1]), sex_p=sex_fp,
                           sex_f=sex_f, sex_df1=sex_df1, sex_df2=sex_df2,
                           joint_f=joint_f, joint_p=joint_fp,
                           joint_df1=joint_df1, joint_df2=joint_df2,
                           age_percent_per_year=float(100*np.expm1(ab)),
                           age_percent_per_year_ci_low=float(100*np.expm1(age_ci.iloc[0])),
                           age_percent_per_year_ci_high=float(100*np.expm1(age_ci.iloc[1])),
                           sex_percent_effect=float(100*np.expm1(sb)),
                           sex_percent_ci_low=float(100*np.expm1(sex_ci.iloc[0])),
                           sex_percent_ci_high=float(100*np.expm1(sex_ci.iloc[1])),
                           age_partial_r2_pct=100*partial_r2(full.ssr, no_age.ssr),
                           sex_partial_r2_pct=100*partial_r2(full.ssr, no_sex.ssr),
                           joint_partial_r2_pct=100*partial_r2(full.ssr,dataset_only.ssr),
                           age_delta_r2_pct=100*(full.rsquared-no_age.rsquared),
                           sex_delta_r2_pct=100*(full.rsquared-no_sex.rsquared),
                           joint_delta_r2_pct=100*(full.rsquared-dataset_only.rsquared),
                           full_r2=float(full.rsquared), dataset_only_r2=float(dataset_only.rsquared))
            except Exception as exc:
                row['status'] = f'fit failed: {type(exc).__name__}: {str(exc)[:150]}'
            records.append(row)

    results = pd.DataFrame(records)
    for component in ['age', 'sex', 'joint']:
        results[f'{component}_p_adj'] = (results[f'{component}_p'] * N_COMPARISONS).clip(upper=1)
        results[f'{component}_significant'] = results[f'{component}_p_adj'] < ALPHA
    original_age = age_tests.rename(columns={'r': 'original_age_r',
                                             'p':'original_age_p',
                                             'p_adj':'original_age_p_adj',
                                             'significant':'original_age_sig',
                                             'n':'original_age_n'})
    original_sex = sex_tests.rename(columns={'cohen_d':'original_sex_d',
                                             'p':'original_sex_p',
                                             'p_adj':'original_sex_p_adj',
                                             'significant':'original_sex_sig',
                                             'n':'original_sex_n'})
    results = results.merge(original_age[['structure','pipeline_pair','original_age_r',
                                          'original_age_p','original_age_p_adj',
                                          'original_age_sig','original_age_n']],
                            on=['structure','pipeline_pair'], how='left')
    results = results.merge(original_sex[['structure','pipeline_pair','original_sex_d',
                                          'original_sex_p','original_sex_p_adj',
                                          'original_sex_sig','original_sex_n']],
                            on=['structure','pipeline_pair'], how='left')
    results['age_retained_same_direction'] = (
        results['original_age_sig'].fillna(False).astype(bool) &
        results['age_significant'] &
        (np.sign(results['original_age_r']) == np.sign(results['age_beta'])))
    results['sex_retained_same_direction'] = (
        results['original_sex_sig'].fillna(False).astype(bool) &
        results['sex_significant'] &
        (np.sign(results['original_sex_d']) == np.sign(results['sex_beta'])))
    return results


def summary_table(models):
    good = models[models['status'] == 'ok'].copy()
    rows = []
    for term, original, coef, retained in [
        ('age', 'original_age_sig', 'age_beta','age_retained_same_direction'),
        ('sex', 'original_sex_sig', 'sex_beta','sex_retained_same_direction')]:
        good_sig = good[good[f'{term}_significant']]
        original_sig = models[original].fillna(False).astype(bool)
        rows.append(dict(component=term, total_tests=N_COMPARISONS,
                         models_fit=len(good), original_significant=int(original_sig.sum()),
                         adjusted_significant=len(good_sig),
                         adjusted_positive=int((good_sig[coef] > 0).sum()),
                         adjusted_negative=int((good_sig[coef] < 0).sum()),
                         retained_original_sign_and_significance=int(models[retained].sum()),
                         original_significant_lost=int(original_sig.sum()-models[retained].sum()),
                         median_adjusted_sex_percent=(float(good_sig['sex_percent_effect'].median())
                                                      if term=='sex' and len(good_sig) else np.nan),
                         median_male_higher_percent=(float(good_sig.loc[good_sig['sex_beta']>0,
                                                                        'sex_percent_effect'].median())
                                                     if term=='sex' else np.nan),
                         median_female_higher_percent=(float(good_sig.loc[good_sig['sex_beta']<0,
                                                                          'sex_percent_effect'].median())
                                                       if term=='sex' else np.nan)))
    rows.append(dict(component='age_and_sex_joint', total_tests=N_COMPARISONS,
                     models_fit=len(good), adjusted_significant=int(good['joint_significant'].sum()),
                     median_joint_partial_r2_pct=float(good['joint_partial_r2_pct'].median())
                     if len(good) else np.nan))
    return pd.DataFrame(rows)


def component_table(models):
    """One CSV row per model and tested component (age, sex, age+sex joint)."""
    parts = []
    for term in ['age','sex','joint']:
        d = models[['structure','pipeline_pair','status','n','n_subjects','n_datasets',
                    f'{term}_f',f'{term}_df1',f'{term}_df2',f'{term}_p',
                    f'{term}_p_adj',f'{term}_significant',
                    f'{term}_partial_r2_pct',f'{term}_delta_r2_pct']].copy()
        d.columns = ['structure','pipeline_pair','status','n','n_subjects','n_datasets',
                     'cluster_robust_f','f_df_num','f_df_den','p','p_bonferroni','significant',
                     'partial_r2_pct','delta_r2_pct']
        d.insert(2, 'component', 'age_and_sex_joint' if term=='joint' else term)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def create_composite_figure(mean_diff_df, corr_df, sex_df, models, output_dir):
    """Panels A-C are the original visual encodings; D adds joint partial R2."""
    order = get_structure_order()
    columns = PAIR_ORDER

    def make_grid(frame, value):
        return frame.pivot(index='structure', columns='pipeline_pair', values=value).reindex(
            index=order, columns=columns)

    a = make_grid(mean_diff_df, 'volume_diff')
    b = make_grid(corr_df, 'r')
    b_sig = make_grid(corr_df, 'p_adj') < ALPHA
    c = make_grid(sex_df, 'cohen_d')
    c_sig = make_grid(sex_df, 'p_adj') < ALPHA
    d = make_grid(models, 'joint_partial_r2_pct')
    d_sig = make_grid(models, 'joint_p_adj') < ALPHA

    def annotations(values, significance=None, digits=2):
        labels = values.apply(lambda column: column.map(
            lambda x: f'{x:.{digits}f}' if pd.notna(x) and np.isfinite(x) else ''))
        if significance is not None:
            labels = labels.where(significance, '')
        return labels.to_numpy(dtype=str)

    fig, axes = plt.subplots(4, 1, figsize=(10.4, 14.2), sharex=True)
    plt.subplots_adjust(hspace=0.18)
    panels = [
        (a, annotations(a), 'viridis', None,
         'A. Mean Relative Volume Difference by Structure', 'Mean Rel. Diff'),
        (b, annotations(b,b_sig), 'coolwarm', 0,
         'B. Spearman Correlation of RVD with Age (significant only)', 'Spearman r'),
        (c, annotations(c,c_sig), 'vlag', 0,
         "C. Sex Effect (Cohen's d) on RVD (significant only)", "Cohen's d"),
        (d, annotations(d,d_sig), 'mako', None,
         'D. Joint Age + Sex: Partial R² Adjusted for Dataset (significant only)',
         'Joint partial R² (%)'),
    ]
    for i, (values, labels, palette, center, heading, colorbar) in enumerate(panels):
        ax = axes[i]
        if values.notna().any().any():
            kw = dict(ax=ax, cmap=palette, annot=labels, fmt='',
                      annot_kws={'size':7.5}, cbar_kws={'label':colorbar,
                                                      'pad':0.02,'aspect':30})
            if center is not None:
                kw['center'] = center
            if i == 3:
                kw['vmin'] = 0
            sns.heatmap(values, **kw)
        else:
            ax.set_xlim(0,len(columns))
            ax.set_ylim(len(order),0)
            ax.text(0.5,0.5,'No estimable models',ha='center',va='center',
                    transform=ax.transAxes)
        ax.set_title(heading,fontsize=9.3,loc='left',fontweight='bold',pad=7)
        ax.set_ylabel('Structure' if i == 1 else '',fontsize=9.2)
        ax.set_xlabel('Pipeline Pair' if i == 3 else '',fontsize=9.2)
        ax.tick_params(which='major',bottom=False,left=False)
        plt.setp(ax.get_yticklabels(),rotation=0,fontsize=8)
        if i == 3:
            plt.setp(ax.get_xticklabels(),rotation=45,ha='right',fontsize=8)
        else:
            ax.tick_params(labelbottom=False)
    fig.savefig(output_dir/'composite_summary_figure.png',bbox_inches='tight',dpi=300)
    fig.savefig(output_dir/'composite_summary_figure.pdf',bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Figure 4: age + sex joint regression and CSVs')
    parser.add_argument('--df-tidy',type=Path,default=DF_TIDY_PATH)
    parser.add_argument('--demographics-csv',type=Path,default=None,
                        help='Alternative to configured dataset TSVs; columns dataset,subject,age,sex[,session]')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    args = parser.parse_args()
    if not args.df_tidy.exists():
        parser.error(f'Missing df_tidy.csv: {args.df_tidy} (not included with thesis/script attachment)')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    input_df = pd.read_csv(args.df_tidy)
    required = {'dataset','subject','session','structure','pipeline','volume_mm3'}
    if not required.issubset(input_df.columns):
        raise ValueError(f'Input is missing required columns: {sorted(required-set(input_df.columns))}')
    input_df['volume_mm3'] = pd.to_numeric(input_df['volume_mm3'],errors='coerce')
    input_df = input_df.dropna(subset=['volume_mm3'])
    input_df = filter_complete_pipelines(input_df)
    input_df = input_df[input_df['structure'].isin(get_structure_order())].copy()
    if input_df.empty:
        raise ValueError('No scans remain after filtering.')
    demographics = demographic_table(input_df,args.demographics_csv)
    diff, offset, n_zero = build_rvd_table(input_df,demographics)
    diff[['dataset','subject','session','structure','pipeline_pair','rvd','age_years',
          'sex','subject_cluster','log_rvd']].to_csv(
              args.output_dir/'rvd_joint_analysis_data.csv',index=False)
    print(f'RVD rows: {len(diff)}; exact zeros: {n_zero}; added log offset: {offset:.9g}')
    if n_zero:
        warnings.warn('Zero RVDs: exp(beta)-1 describes percent difference in RVD+offset, '
                      'not precisely the unshifted RVD. Assess sensitivity to offset.')
    original_age, original_sex = original_univariate_tests(diff)
    models = fit_joint_models(diff,original_age,original_sex)
    summary = summary_table(models)
    mean_diff = diff.groupby(['structure','pipeline_pair'],as_index=False)['rvd'].mean()
    mean_diff = mean_diff.rename(columns={'rvd':'volume_diff'})
    # Data availability by cohort, useful for the Methods and limitations writeup.
    qc_rows = []
    for dataset, group in diff.groupby('dataset', dropna=False):
        scans = group[['subject_cluster','session','age_years','male']].drop_duplicates(
            ['subject_cluster','session'])
        complete = scans.dropna(subset=['age_years','male'])
        qc_rows.append(dict(
            dataset=dataset, n_subjects=int(scans['subject_cluster'].nunique()),
            n_sessions=int(len(scans)), n_complete_sessions=int(len(complete)),
            n_subjects_complete=int(complete['subject_cluster'].nunique()),
            n_missing_age_sessions=int(scans['age_years'].isna().sum()),
            n_missing_sex_sessions=int(scans['male'].isna().sum()),
            n_male_sessions=int((scans['male']==1).sum()),
            n_female_sessions=int((scans['male']==0).sum()),
            age_mean_years=float(complete['age_years'].mean()) if len(complete) else np.nan,
            age_sd_years=float(complete['age_years'].std()) if len(complete)>1 else np.nan,
            age_min_years=float(complete['age_years'].min()) if len(complete) else np.nan,
            age_max_years=float(complete['age_years'].max()) if len(complete) else np.nan,
            n_rvd_rows=int(len(group)),
            n_zero_rvd=int((group['rvd']==0).sum()),
        ))
    pd.DataFrame(qc_rows).to_csv(args.output_dir/'rvd_dataset_quality_control.csv', index=False)
    # The number of complete observations and unique individuals in each dataset,
    # for each structure-pair fit. Useful to document differing model samples.
    eligible = diff.dropna(subset=['age_years','male','log_rvd','dataset','subject_cluster'])
    model_dataset_counts = eligible.groupby(
        ['structure','pipeline_pair','dataset'], as_index=False, observed=True).agg(
            n_sessions=('rvd','size'), n_subjects=('subject_cluster','nunique'),
            n_male_sessions=('male',lambda s: int((s==1).sum())),
            n_female_sessions=('male',lambda s: int((s==0).sum())))
    model_dataset_counts.to_csv(args.output_dir/'rvd_model_dataset_counts.csv', index=False)
    models.to_csv(args.output_dir/'rvd_joint_model_results.csv', index=False)
    summary.to_csv(args.output_dir/'rvd_joint_summary.csv',index=False)
    component_table(models).to_csv(args.output_dir/'rvd_component_tests.csv',index=False)
    original_age.to_csv(args.output_dir/'rvd_original_age_tests.csv',index=False)
    original_sex.to_csv(args.output_dir/'rvd_original_sex_tests.csv',index=False)
    pd.DataFrame([dict(rvd_rows=len(diff), zero_rvd_count=n_zero,
                       log_offset=offset, log_response='log(rvd+offset)',
                       sex_coding='0=female;1=male',
                       age_unit='years', correction_tests_per_family=N_COMPARISONS,
                       model='log_rvd ~ age_years + male + C(dataset)',
                       robust_se='cluster(dataset::subject)',
                       robust_tests='cluster Wald F (G-1 denominator df)',
                       partial_r2='(SSR_reduced-SSR_full)/SSR_reduced',
                       delta_r2='R2_full-R2_reduced')]).to_csv(
                           args.output_dir/'rvd_analysis_metadata.csv',index=False)
    create_composite_figure(mean_diff,original_age,original_sex,models,args.output_dir)
    print('\nSUMMARY (Bonferroni-corrected within each family of 90):')
    print(summary.to_string(index=False))
    failures = models.loc[models['status']!='ok',['structure','pipeline_pair','status']]
    if not failures.empty:
        print(f'\nWARNING: {len(failures)} of 90 models could not be estimated:')
        print(failures.to_string(index=False))
    print(f'\nSaved figure (PNG+PDF) and 8 CSVs to: {args.output_dir}')


if __name__ == '__main__':
    main()
