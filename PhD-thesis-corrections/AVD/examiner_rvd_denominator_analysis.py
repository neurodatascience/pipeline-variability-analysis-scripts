"""Examiner comment: does the positive age-RVD association (e.g. accumbens) reflect a
shrinking RVD denominator, or a genuine change in absolute disagreement between pipelines?

Applies the Fig 4B Spearman age test to (i) RVD, (ii) the raw non-normalised difference
|A-B| (mm3) and (iii) the mean pair volume (the RVD denominator); Bonferroni across 90 cells.

Inputs : df_tidy.csv + the same demographic TSVs (or --demographics-csv) as the Fig 4 script.
Outputs (./examiner_rvd_outputs/): age_associations_rvd_vs_raw_difference.csv,
         fig_age_rvd_vs_raw_difference_vs_volume.png/.pdf, SUMMARY.txt

Run: python examiner_rvd_denominator_analysis.py [--original-age-csv rvd_original_age_tests.csv]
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



# =============================================================================
# ANALYSIS: is the age-RVD association driven by the shrinking denominator?
# =============================================================================
# RVD = |A-B| / mean(A,B) = AVD / MV
#   AVD = raw (non-normalised) absolute volume difference, mm3
#   MV  = mean volume of the two pipelines, mm3 (the RVD denominator)
# Same Spearman test as Fig 4B, applied to all three quantities.
METRICS = [('rvd', 'RVD'), ('avd', 'Raw absolute difference |A-B| (mm3)'),
           ('mv', 'Mean pair volume (RVD denominator)')]
VALUE_COL = {'rvd': 'rvd', 'avd': 'avd', 'mv': 'mean_vol'}


def build_difference_table(df, demographics):
    keys = ['dataset', 'subject', 'session', 'structure']
    scan_keys = ['dataset', 'subject', 'session']
    df = df.copy()
    for col in scan_keys:
        df[col] = df[col].astype('string').str.strip()
    if df.duplicated(keys + ['pipeline']).any():
        raise ValueError('Duplicated structure/pipeline scan rows in input.')
    df = df.merge(demographics, on=scan_keys, how='left', validate='many_to_one')
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['male'] = df['sex'].apply(normalize_sex)
    parts = []
    for p1, p2 in itertools.combinations(PIPELINE_ORDER, 2):
        a = df[df['pipeline'] == p1][keys + ['volume_mm3']]
        b = df[df['pipeline'] == p2][keys + ['volume_mm3']]
        m = a.merge(b, on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        m['avd'] = (m['volume_mm3_a'] - m['volume_mm3_b']).abs()
        m['mean_vol'] = (m['volume_mm3_a'] + m['volume_mm3_b']) / 2
        m['rvd'] = m['avd'] / m['mean_vol']          # identical to 2|a-b|/(a+b) used in Fig 4
        m['pipeline_pair'] = f'{shorten_pipeline_name(p1)}_vs_{shorten_pipeline_name(p2)}'
        parts.append(m[keys + ['pipeline_pair', 'rvd', 'avd', 'mean_vol']])
    diff = pd.concat(parts, ignore_index=True)
    diff = diff.merge(df[scan_keys + ['age', 'male']].drop_duplicates(scan_keys),
                      on=scan_keys, how='left', validate='many_to_one')
    diff = diff.rename(columns={'age': 'age_years'})
    diff['subject_cluster'] = diff['dataset'].astype(str) + '::' + diff['subject'].astype(str)
    return diff


def spearman_age(g, col):
    ga = g.dropna(subset=['age_years', col])
    if len(ga) >= 3 and ga['age_years'].nunique() >= 2 and ga[col].nunique() >= 2:
        rho, p = spearmanr(ga['age_years'], ga[col])
        if np.isfinite(rho) and np.isfinite(p):
            return float(rho), float(p)
    return np.nan, np.nan


def classify(rvd_d, avd_d, mv_d):
    """Direction codes: +1/-1 = Bonferroni-significant positive/negative, 0 = n.s."""
    if rvd_d > 0:
        if avd_d > 0:
            return 'RVD+ | AVD+ : genuine increase in absolute disagreement'
        if mv_d < 0:
            return 'RVD+ | AVD n.s./- & volume falls : denominator-driven'
        return 'RVD+ | AVD n.s./- & volume not falling : other'
    if rvd_d < 0:
        if avd_d < 0:
            return 'RVD- | AVD- : absolute disagreement also decreases'
        return 'RVD- | AVD n.s./+ : relative-only decrease'
    if avd_d > 0:
        return 'RVD n.s. | AVD+ : absolute increase hidden by normalisation'
    if avd_d < 0:
        return 'RVD n.s. | AVD- : absolute decrease only'
    return 'RVD n.s. | AVD n.s. : no association'


def analyse_cells(diff):
    records = []
    for structure in get_structure_order():
        for pair in PAIR_ORDER:
            g = diff[(diff['structure'] == structure) & (diff['pipeline_pair'] == pair)]
            row = dict(structure=structure, pipeline_pair=pair, n_sessions=len(g),
                       n_participants=int(g['subject_cluster'].nunique()))
            for tag, _ in METRICS:
                r, p = spearman_age(g, VALUE_COL[tag])
                row[f'{tag}_r'], row[f'{tag}_p'] = r, p
            records.append(row)
    res = pd.DataFrame(records)
    for tag, _ in METRICS:      # Bonferroni across the 90 cells, as in the Fig 4 script
        res[f'{tag}_p_adj'] = (res[f'{tag}_p'] * N_COMPARISONS).clip(upper=1)
        res[f'{tag}_significant'] = res[f'{tag}_p_adj'] < ALPHA
        res[f'{tag}_dir'] = np.where(res[f'{tag}_significant'], np.sign(res[f'{tag}_r']), 0).astype(int)
    res['category'] = [classify(*t) for t in zip(res['rvd_dir'], res['avd_dir'], res['mv_dir'])]
    return res


def _grid(res, col):
    return res.pivot(index='structure', columns='pipeline_pair', values=col).reindex(
        index=get_structure_order(), columns=PAIR_ORDER)


def _labels(values, sig, digits=2):
    lab = values.apply(lambda c: c.map(lambda x: f'{x:.{digits}f}' if pd.notna(x) and np.isfinite(x) else ''))
    return lab.where(sig, '').to_numpy(dtype=str)


def make_figure(res, out):
    panels = [('A. RVD vs age (reproduces Fig 4B)', 'rvd'),
              ('B. Raw absolute difference |A-B| (mm3) vs age', 'avd'),
              ('C. Mean pair volume (RVD denominator) vs age', 'mv')]
    fig, axes = plt.subplots(3, 1, figsize=(10.4, 10.8), sharex=True)
    plt.subplots_adjust(hspace=0.16)
    for i, (title, tag) in enumerate(panels):
        vals = _grid(res, f'{tag}_r')
        sig = _grid(res, f'{tag}_p_adj') < ALPHA
        sns.heatmap(vals, ax=axes[i], cmap='coolwarm', center=0, vmin=-0.8, vmax=0.8,
                    annot=_labels(vals, sig), fmt='', annot_kws={'size': 7.5},
                    cbar_kws={'label': 'Spearman r', 'pad': 0.02, 'aspect': 30})
        axes[i].set_title(title + ' (significant only)', fontsize=9.3, loc='left',
                          fontweight='bold', pad=7)
        axes[i].set_ylabel('Structure' if i == 1 else '')
        axes[i].set_xlabel('Pipeline Pair' if i == 2 else '')
        axes[i].tick_params(which='major', bottom=False, left=False)
        plt.setp(axes[i].get_yticklabels(), rotation=0, fontsize=8)
        if i == 2:
            plt.setp(axes[i].get_xticklabels(), rotation=45, ha='right', fontsize=8)
        else:
            axes[i].tick_params(labelbottom=False)
    stem = out / 'fig_age_rvd_vs_raw_difference_vs_volume'
    fig.savefig(stem.with_suffix('.png'), bbox_inches='tight', dpi=300)
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def _fmt_p(x):
    return '' if pd.isna(x) else (f'{x:.1e}' if x < 0.001 else f'{x:.3f}')


def write_paste_back(res, diff, repro, out):
    sessions = diff[['dataset', 'subject', 'session']].drop_duplicates()
    L = ['=== SUMMARY FILE ===',
         f'Sessions: {len(sessions)}; participants: {diff["subject_cluster"].nunique()}; '
         f'datasets: {diff["dataset"].nunique()}; age range {diff["age_years"].min():.1f}-{diff["age_years"].max():.1f} y',
         f'Exact-zero raw differences: {int((diff["avd"] == 0).sum())}']
    if repro:
        L.append(f'Reproduction of original Fig 4B (max |r_new - r_orig|): {repro}')
    L += ['', '--- Bonferroni-significant Spearman age associations (of 90 cells) ---']
    for tag, label in METRICS:
        d = res[f'{tag}_dir']
        L.append(f'{label:40s} positive={int((d > 0).sum()):3d}  negative={int((d < 0).sum()):3d}')
    v = res.dropna(subset=['rvd_r', 'avd_r', 'mv_r'])
    L += ['', f'Agreement across the 90 cells (Spearman of r values): RVD vs raw diff = '
              f'{spearmanr(v["rvd_r"], v["avd_r"])[0]:.2f}; RVD vs mean volume = '
              f'{spearmanr(v["rvd_r"], v["mv_r"])[0]:.2f}',
          '', '--- Category counts ---', res['category'].value_counts().to_string()]

    def table(frame):
        return pd.DataFrame({
            'structure': frame['structure'], 'pair': frame['pipeline_pair'],
            'r_RVD': frame['rvd_r'].round(3), 'p_RVD': frame['rvd_p_adj'].map(_fmt_p),
            'r_AVD': frame['avd_r'].round(3), 'p_AVD': frame['avd_p_adj'].map(_fmt_p),
            'r_MV': frame['mv_r'].round(3), 'p_MV': frame['mv_p_adj'].map(_fmt_p),
            'category': frame['category']}).to_string(index=False)

    L += ['', '--- ACCUMBENS, all pairs (r = Spearman; p = Bonferroni-adjusted) ---',
          table(res[res['structure'].str.contains('Accumbens')]),
          '', '--- All cells with a significant POSITIVE RVD-age association ---']
    pos = res[res['rvd_dir'] > 0]
    L.append(table(pos) if len(pos) else 'none')
    L += ['', '--- Category counts for cells with a significant NEGATIVE RVD-age association ---',
          res[res['rvd_dir'] < 0]['category'].value_counts().to_string() if (res['rvd_dir'] < 0).any() else 'none']
    (out / 'SUMMARY.txt').write_text('\n'.join(L), encoding='utf-8')
    return '\n'.join(L)


def main():
    parser = argparse.ArgumentParser(
        description='Examiner comment on RVD-age associations: raw (non-normalised) difference vs RVD.')
    parser.add_argument('--df-tidy', type=Path, default=DF_TIDY_PATH)
    parser.add_argument('--demographics-csv', type=Path, default=None,
                        help='Alternative to the configured TSVs; columns dataset,subject,age,sex[,session]')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR / 'examiner_rvd_outputs')
    parser.add_argument('--original-age-csv', type=Path, default=None,
                        help='rvd_original_age_tests.csv from the Fig 4 run (optional reproduction check)')
    args = parser.parse_args()
    if not args.df_tidy.exists():
        parser.error(f'Missing df_tidy.csv: {args.df_tidy}')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.df_tidy)
    required = {'dataset', 'subject', 'session', 'structure', 'pipeline', 'volume_mm3'}
    if not required.issubset(data.columns):
        raise ValueError(f'Input is missing columns: {sorted(required - set(data.columns))}')
    data['volume_mm3'] = pd.to_numeric(data['volume_mm3'], errors='coerce')
    data = filter_complete_pipelines(data.dropna(subset=['volume_mm3']))
    data = data[data['structure'].isin(get_structure_order())].copy()
    if data.empty:
        raise ValueError('No scans remain after filtering.')
    demographics = demographic_table(data, args.demographics_csv)
    diff = build_difference_table(data, demographics)

    res = analyse_cells(diff)
    res.drop(columns=[c for c in res.columns if c.endswith('_dir')]).to_csv(
        out / 'age_associations_rvd_vs_raw_difference.csv', index=False)

    repro = None
    if args.original_age_csv is not None and args.original_age_csv.exists():
        orig = pd.read_csv(args.original_age_csv)[['structure', 'pipeline_pair', 'r']]
        m = res.merge(orig, on=['structure', 'pipeline_pair'])
        repro = f'{(m["rvd_r"] - m["r"]).abs().max():.2e} over {len(m)} cells'

    make_figure(res, out)
    print(write_paste_back(res, diff, repro, out))
    print(f'\nOutputs in: {out}')
    print('SEND BACK: SUMMARY.txt')


if __name__ == '__main__':
    main()
