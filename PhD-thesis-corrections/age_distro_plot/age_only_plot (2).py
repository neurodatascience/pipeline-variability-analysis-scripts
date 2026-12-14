import pandas as pd
import numpy as np
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Demographics helpers
# -----------------------------------------------------------------------------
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
    """Dataset-specific logic to extract age information."""
    df_demo = None
    dataset_lower = dataset_name.lower()

    # PREVENT-AD logic
    if dataset_lower == "preventad":
        age_dfs = []

        # Source A: mci_status.tsv
        if "mci_status" in dfs:
            mci = dfs["mci_status"].copy()

            if "participant_id" in mci.columns:
                mci["subject"] = (
                    mci["participant_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: f"sub-{x}" if not x.startswith("sub-") else x)
                )

            age_col = None
            if "Candidate_Age" in mci.columns:
                age_col = "Candidate_Age"
            elif "Age" in mci.columns:
                age_col = "Age"
            elif "age_months" in mci.columns:
                age_col = "age_months"
            elif (
                len(mci.columns) > 3
                and mci.iloc[:, 3].dtype.kind in "fi"
                and "Unnamed: 3" in mci.columns
            ):
                age_col = "Unnamed: 3"

            if age_col and "subject" in mci.columns and "visit_id" in mci.columns:
                mci["age"] = pd.to_numeric(mci[age_col], errors="coerce") / 12.0

                v1 = mci[["subject", "visit_id", "age"]].copy()
                v1["session"] = (
                    v1["visit_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                v2 = mci[["subject", "visit_id", "age"]].copy()
                v2["session"] = (
                    v2["visit_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: x.replace("PREFU", "FU"))
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                v3 = mci[["subject", "visit_id", "age"]].copy()
                v3["session"] = (
                    v3["visit_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: x.replace("NAPFU", "FU"))
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                age_dfs.extend(
                    [
                        v1[["subject", "session", "age"]],
                        v2[["subject", "session", "age"]],
                        v3[["subject", "session", "age"]],
                    ]
                )

        # Source B: mri_sessions-phase1.tsv
        if "mri_sessions-phase1" in dfs:
            mri = dfs["mri_sessions-phase1"].copy()

            if "participant_id" in mri.columns:
                mri["subject"] = (
                    mri["participant_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: f"sub-{x}" if not x.startswith("sub-") else x)
                )

            if (
                "age" in mri.columns
                and "subject" in mri.columns
                and "session_id" in mri.columns
            ):
                mri["age_years"] = pd.to_numeric(mri["age"], errors="coerce") / 12.0

                v1 = mri[["subject", "session_id", "age_years"]].copy()
                v1["session"] = (
                    v1["session_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                v2 = mri[["subject", "session_id", "age_years"]].copy()
                v2["session"] = (
                    v2["session_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: x.replace("PREFU", "FU"))
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                v3 = mri[["subject", "session_id", "age_years"]].copy()
                v3["session"] = (
                    v3["session_id"]
                    .astype(str)
                    .str.strip()
                    .apply(lambda x: x.replace("NAPFU", "FU"))
                    .apply(lambda x: f"ses-{x}" if not x.startswith("ses-") else x)
                )

                age_dfs.extend(
                    [
                        v1[["subject", "session", "age_years"]].rename(
                            columns={"age_years": "age"}
                        ),
                        v2[["subject", "session", "age_years"]].rename(
                            columns={"age_years": "age"}
                        ),
                        v3[["subject", "session", "age_years"]].rename(
                            columns={"age_years": "age"}
                        ),
                    ]
                )

        if age_dfs:
            df_demo = pd.concat(age_dfs, ignore_index=True)
            df_demo = df_demo.drop_duplicates(
                subset=["subject", "session"], keep="first"
            )
        else:
            df_demo = pd.DataFrame(columns=["subject", "session", "age"])

    elif dataset_lower in {"ds005752", "ds003592"}:
        df = dfs.get("participants", pd.DataFrame())
        if not df.empty and {"participant_id", "age"}.issubset(df.columns):
            df_demo = df[["participant_id", "age"]].rename(
                columns={"participant_id": "subject"}
            )

    elif "rockland" in dataset_lower or "nki" in dataset_lower:
        key = next((k for k in dfs if "participants" in k), None)
        if key:
            df = dfs[key].copy()
            if "participant_id" in df.columns:
                df_demo = df.rename(columns={"participant_id": "subject"})

                df_demo["subject"] = (
                    df_demo["subject"]
                    .astype(str)
                    .apply(lambda x: f"sub-{x}" if not x.startswith("sub-") else x)
                )

                if "session_id" in df_demo.columns:
                    df_demo = df_demo.rename(columns={"session_id": "session"})
                    df_demo["session"] = (
                        df_demo["session"]
                        .astype(str)
                        .apply(
                            lambda x: f"ses-{x}" if not x.startswith("ses-") else x
                        )
                    )

                cols = ["subject"]
                if "session" in df_demo.columns:
                    cols.append("session")
                if "age" in df_demo.columns:
                    cols.append("age")
                df_demo = df_demo[cols]

    else:
        # Covers ds002345 and any other dataset with a participants.tsv file.
        if "participants" in dfs:
            df_demo = dfs["participants"].rename(
                columns={"participant_id": "subject"}
            )

    if df_demo is None or df_demo.empty:
        return pd.DataFrame(columns=["subject", "session", "age"])

    for col in ["subject", "session", "age"]:
        if col not in df_demo.columns:
            df_demo[col] = np.nan

    df_demo["age"] = pd.to_numeric(
        df_demo["age"]
        .astype(str)
        .str.split(",")
        .str[0]
        .replace("n/a", np.nan),
        errors="coerce",
    )

    return df_demo[["subject", "session", "age"]]


# -----------------------------------------------------------------------------
# Filtering retained from the original script so the age figure uses the
# same complete-session population as before.
# -----------------------------------------------------------------------------
def get_structure_order():
    base_structures = [
        "Thalamus",
        "Caudate",
        "Putamen",
        "Pallidum",
        "Hippocampus",
        "Amygdala",
        "Accumbens-area",
    ]
    ordered_structures = []
    for struct in base_structures:
        ordered_structures.extend([f"Left-{struct}", f"Right-{struct}"])
    ordered_structures.append("Brainstem")
    return ordered_structures


def filter_complete_pipelines(df_tidy):
    """Keep sessions having all four required pipelines for every structure."""
    required_pipelines = {
        "fslanat6071ants243",
        "freesurfer741ants243",
        "freesurfer8001ants243",
        "samseg8001ants243",
    }

    print(f"Applying strict filtering... Initial rows: {len(df_tidy)}")

    if "volume_mm3" in df_tidy.columns:
        df_tidy = df_tidy[df_tidy["volume_mm3"] > 0]

    df_tidy = df_tidy[df_tidy["pipeline"].isin(required_pipelines)].copy()

    counts = (
        df_tidy.groupby(["dataset", "subject", "session", "structure"])["pipeline"]
        .nunique()
        .reset_index(name="n_pipelines")
    )

    incomplete_structures = counts[
        counts["n_pipelines"] < len(required_pipelines)
    ]
    bad_sessions = incomplete_structures[
        ["dataset", "subject", "session"]
    ].drop_duplicates()

    if not bad_sessions.empty:
        merged = df_tidy.merge(
            bad_sessions,
            on=["dataset", "subject", "session"],
            how="left",
            indicator=True,
        )
        df_tidy = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
        print(f"Dropped {len(bad_sessions)} incomplete sessions.")

    print(f"Filtered rows: {len(df_tidy)}")
    return df_tidy


# -----------------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------------
def create_age_distribution_plot(df, output_dir):
    """Create overlapping histograms with frequency polygons for each dataset."""
    subject_ages = (
        df[["dataset", "subject", "session", "age"]]
        .drop_duplicates()
        .dropna(subset=["age"])
    )

    if subject_ages.empty:
        print("No age data were found; no figure was created.")
        return

    sns.set_style("whitegrid")
    plt.rcParams["figure.dpi"] = 300
    plt.figure(figsize=(12, 8))

    datasets = subject_ages["dataset"].unique()
    palette = sns.color_palette("tab10", len(datasets))

    # Use identical bin edges for all datasets so the distributions
    # can be compared directly.
    all_ages = subject_ages["age"].to_numpy()
    bin_edges = np.histogram_bin_edges(all_ages, bins=20)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    for i, dataset in enumerate(datasets):
        dataset_ages = subject_ages.loc[
            subject_ages["dataset"] == dataset, "age"
        ].to_numpy()

        n_scans = len(dataset_ages)
        counts, _ = np.histogram(dataset_ages, bins=bin_edges)

        # Light transparent histogram underneath.
        plt.hist(
            dataset_ages,
            bins=bin_edges,
            alpha=0.15,
            color=palette[i],
            edgecolor="none",
        )

        # Frequency polygon drawn over the histogram.
        x = np.concatenate(([bin_edges[0]], bin_centers, [bin_edges[-1]]))
        y = np.concatenate(([0], counts, [0]))

        plt.plot(
            x,
            y,
            linewidth=2.2,
            color=palette[i],
            label=f"{dataset} (n={n_scans})",
        )

    plt.xlabel("Age (years)")
    plt.ylabel("Count")
    plt.title("Age Distribution by Dataset (Unique Scans)")
    plt.legend()
    plt.tight_layout()

    output_path = output_dir / "age_distribution_by_dataset.png"
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()

    print(f"Saved: {output_path}")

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
    print(f"Loading: {DF_TIDY_PATH}")
    df = pd.read_csv(DF_TIDY_PATH)

    if "volume_mm3" in df.columns:
        df["volume_mm3"] = pd.to_numeric(df["volume_mm3"], errors="coerce")
        df = df.dropna(subset=["volume_mm3"])

    # Preserve the population used for the original age-distribution figure.
    df = filter_complete_pipelines(df)

    required_structures = get_structure_order()
    df = df[df["structure"].isin(required_structures)].copy()

    print("Building age mapping...")
    age_mapping = {}

    for dataset_name in df["dataset"].dropna().unique():
        tabular_dir = resolve_tabular_dir(dataset_name)

        if tabular_dir is None:
            print(f"Warning: no tabular directory configured for dataset: {dataset_name}")
            continue

        dfs = load_tabular_data(tabular_dir)
        df_demo = extract_demographics(dataset_name, dfs)

        if df_demo.empty:
            print(f"Warning: no age data found for dataset: {dataset_name}")
            continue

        for _, row in df_demo.iterrows():
            subj = str(row["subject"]).strip()
            sess = (
                str(row["session"]).strip()
                if pd.notna(row["session"])
                else np.nan
            )

            if pd.notna(sess) and sess != "nan":
                age_mapping[(dataset_name, subj, sess)] = row["age"]
            else:
                age_mapping[(dataset_name, subj)] = row["age"]

    def get_age(row):
        val = age_mapping.get(
            (row["dataset"], row["subject"], row["session"]), np.nan
        )
        if pd.isna(val):
            val = age_mapping.get(
                (row["dataset"], row["subject"]), np.nan
            )
        return val

    df["age"] = df.apply(get_age, axis=1)

    n_unique_scans = (
        df[["dataset", "subject", "session", "age"]]
        .drop_duplicates()
        .dropna(subset=["age"])
        .shape[0]
    )
    print(f"Unique scans with age data: {n_unique_scans}")

    create_age_distribution_plot(df, OUTPUT_DIR)


if __name__ == "__main__":
    main()
