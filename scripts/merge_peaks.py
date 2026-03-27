#!/usr/bin/env python3
"""
merge_peaks.py — Merge per-sample peak CSV files into a single aligned feature table.

For a given study directory (containing a peaks/ subdirectory), this script:
  1. Loads all peak CSV files and detects ion mode from filename (NEG/POS)
  2. Filters features by a minimum quality score
  3. Aligns features across samples using mz (ppm) + RT (seconds) proximity;
     if MS2 fragmentation data is present, cosine similarity is used to
     further validate feature identity
  4. Keeps only features where at least one sample has MS2 fragmentation data
  5. Outputs a feature × sample intensity matrix as a single CSV, with a
     representative ms2 column (JSON) for each retained feature

Usage:
    python merge_peaks.py /path/to/study_dir [options]

    # Example:
    python merge_peaks.py result/studies/ST003882 --quality 0.3 --mz-ppm 10 --rt-tol 10
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ion mode detection
# ---------------------------------------------------------------------------

def detect_ion_mode(filename: str) -> str:
    """Infer ion mode from filename stem (case-insensitive)."""
    name = Path(filename).stem.upper()
    if "POS" in name:
        return "POS"
    if "NEG" in name:
        return "NEG"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# MS2 utilities
# ---------------------------------------------------------------------------

def parse_ms2(raw: str) -> list:
    """Parse an MS2 JSON string into a list of [mz, intensity] pairs."""
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def cosine_similarity(ms2_a: list, ms2_b: list, mz_tol: float = 0.02) -> float:
    """
    Compute cosine similarity between two MS2 spectra.

    Each spectrum is a list of [mz, intensity] pairs.
    Returns 0.0 if either spectrum is empty or no peaks match.
    """
    if not ms2_a or not ms2_b:
        return 0.0

    def to_array(ms2):
        pairs = [item for item in ms2 if isinstance(item, (list, tuple)) and len(item) >= 2]
        return np.array(pairs, dtype=float) if pairs else np.empty((0, 2))

    arr_a = to_array(ms2_a)
    arr_b = to_array(ms2_b)
    if arr_a.shape[0] == 0 or arr_b.shape[0] == 0:
        return 0.0

    matched_a, matched_b = [], []
    for mz_a, int_a in arr_a:
        diffs = np.abs(arr_b[:, 0] - mz_a)
        best = diffs.argmin()
        if diffs[best] <= mz_tol:
            matched_a.append(int_a)
            matched_b.append(arr_b[best, 1])

    if not matched_a:
        return 0.0

    va = np.array(matched_a, dtype=float)
    vb = np.array(matched_b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_peaks(peaks_dir: Path, quality_threshold: float = 0.0) -> pd.DataFrame:
    """
    Load all CSV files from peaks_dir into a single DataFrame.

    Adds columns: sample_id, ion_mode, MS2_parsed.
    Filters rows where quality < quality_threshold (if threshold > 0).
    """
    frames = []
    csv_files = sorted(peaks_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {peaks_dir}")

    for f in csv_files:
        df = pd.read_csv(f)
        df["sample_id"] = f.stem
        df["ion_mode"] = detect_ion_mode(f.name)

        # Parse MS2 strings
        if "MS2" in df.columns:
            df["MS2_parsed"] = df["MS2"].apply(parse_ms2)
        else:
            df["MS2_parsed"] = [[] for _ in range(len(df))]

        # Quality filter
        if quality_threshold > 0 and "quality" in df.columns:
            before = len(df)
            df = df[df["quality"] >= quality_threshold]
            logging.debug(
                f"  {f.name}: {len(df)}/{before} features kept (quality ≥ {quality_threshold})"
            )

        logging.info(f"Loaded {len(df):>7,} features  [{df['ion_mode'].iloc[0]}]  {f.name}")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    logging.info(f"Total features loaded: {len(combined):,} from {len(frames)} files")
    return combined


# ---------------------------------------------------------------------------
# Feature alignment
# ---------------------------------------------------------------------------

def _rt_cluster(rt_vals: np.ndarray, rt_tol: float) -> np.ndarray:
    """
    Greedy 1-D RT clustering for features already within the same mz bin.

    Features are sorted by RT; a new cluster starts whenever the current
    feature's RT exceeds the cluster's *start* RT by more than rt_tol.
    This is equivalent to the sliding-window approach used by XCMS/MZmine.
    """
    order = np.argsort(rt_vals)
    sorted_rt = rt_vals[order]
    labels = np.zeros(len(rt_vals), dtype=int)

    current_label = 0
    cluster_start_rt = sorted_rt[0]

    for j in range(1, len(sorted_rt)):
        if sorted_rt[j] - cluster_start_rt > rt_tol:
            current_label += 1
            cluster_start_rt = sorted_rt[j]
        labels[order[j]] = current_label

    return labels


def align_features(
    df: pd.DataFrame,
    mz_ppm_tol: float = 10.0,
    rt_tol: float = 10.0,
    use_ms2: bool = True,
    ms2_sim_threshold: float = 0.7,
) -> pd.DataFrame:
    """
    Assign each feature row an aligned_feature_id shared with features from
    other samples that represent the same compound.

    Algorithm:
      1. Sort all features by precursor_mz.
      2. Identify mz bins: consecutive break points where adjacent mz values
         differ by more than mz_ppm_tol ppm.
      3. Within each mz bin, cluster features by RT proximity (rt_tol seconds).
      4. (Optional) If MS2 data is available, split RT-clusters whose
         pairwise cosine similarity is below ms2_sim_threshold.

    Returns the input DataFrame with a new column 'aligned_feature_id'.
    """
    df = df.sort_values("precursor_mz").reset_index(drop=True)
    mz = df["precursor_mz"].values
    rt = df["rt"].values

    # --- Step 1: Build mz bin boundaries ---
    if len(mz) < 2:
        df["aligned_feature_id"] = 0
        return df

    ppm_diffs = np.diff(mz) / mz[:-1] * 1e6
    break_positions = np.where(ppm_diffs > mz_ppm_tol)[0] + 1
    bin_edges = np.concatenate([[0], break_positions, [len(mz)]])

    # --- Step 2 & 3: mz bin → RT clustering ---
    has_ms2 = use_ms2 and df["MS2_parsed"].apply(len).sum() > 0

    aligned_group = np.empty(len(df), dtype=int)
    global_gid = 0

    for i in range(len(bin_edges) - 1):
        start, end = bin_edges[i], bin_edges[i + 1]
        bin_size = end - start

        if bin_size == 1:
            aligned_group[start] = global_gid
            global_gid += 1
            continue

        bin_rt = rt[start:end]
        local_labels = _rt_cluster(bin_rt, rt_tol)
        n_rt_clusters = local_labels.max() + 1

        # --- Step 4: MS2 refinement within each RT cluster ---
        if has_ms2 and n_rt_clusters > 0:
            final_labels = local_labels.copy()
            offset = 0
            for rt_cid in range(n_rt_clusters):
                members = np.where(local_labels == rt_cid)[0]
                if len(members) <= 1:
                    final_labels[members] = global_gid + offset
                    offset += 1
                    continue

                # Greedy MS2 sub-clustering: build sub-groups where all members
                # have cosine similarity ≥ threshold to the group's first member.
                sub_labels = np.full(len(members), -1, dtype=int)
                sub_gid = 0
                for idx, m in enumerate(members):
                    if sub_labels[idx] >= 0:
                        continue
                    ms2_m = df.iloc[start + m]["MS2_parsed"]
                    sub_labels[idx] = sub_gid
                    for idx2 in range(idx + 1, len(members)):
                        if sub_labels[idx2] >= 0:
                            continue
                        ms2_m2 = df.iloc[start + members[idx2]]["MS2_parsed"]
                        # If both have MS2, require similarity; otherwise group together
                        if ms2_m and ms2_m2:
                            sim = cosine_similarity(ms2_m, ms2_m2)
                            if sim >= ms2_sim_threshold:
                                sub_labels[idx2] = sub_gid
                        else:
                            sub_labels[idx2] = sub_gid
                    sub_gid += 1

                for idx, m in enumerate(members):
                    final_labels[m] = global_gid + offset + sub_labels[idx]
                offset += sub_gid

            aligned_group[start:end] = final_labels
            global_gid += offset
        else:
            # No MS2: just map RT clusters to global IDs
            aligned_group[start:end] = local_labels + global_gid
            global_gid += n_rt_clusters

    df["aligned_feature_id"] = aligned_group
    return df


# ---------------------------------------------------------------------------
# Output construction
# ---------------------------------------------------------------------------

def _representative_ms2(ms2_series: pd.Series) -> str:
    """Return the MS2 spectrum with the most fragment ions as a JSON string."""
    best: list = []
    for ms2 in ms2_series:
        if isinstance(ms2, list) and len(ms2) > len(best):
            best = ms2
    return json.dumps(best)


def build_feature_matrix(df_aligned: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a feature × sample intensity matrix.

    Rows  = aligned features that have MS2 data in at least one sample.
    Columns = feature metadata (including representative ms2) +
              one intensity column per sample (NaN = not detected).
    """
    # Consensus feature properties
    agg = (
        df_aligned.groupby("aligned_feature_id")
        .agg(
            mz_mean=("precursor_mz", "mean"),
            mz_std=("precursor_mz", "std"),
            rt_mean=("rt", "mean"),
            rt_std=("rt", "std"),
            ion_mode=("ion_mode", lambda x: x.mode().iloc[0]),
            n_samples=("sample_id", "nunique"),
            quality_mean=("quality", "mean"),
            quality_max=("quality", "max"),
        )
        .reset_index()
    )
    agg["mz_std"] = agg["mz_std"].fillna(0.0)
    agg["rt_std"] = agg["rt_std"].fillna(0.0)
    agg["mz_ppm_spread"] = agg["mz_std"] / agg["mz_mean"] * 1e6

    # Representative MS2 per aligned group (most fragment ions wins)
    ms2_agg = (
        df_aligned.groupby("aligned_feature_id")["MS2_parsed"]
        .apply(_representative_ms2)
        .reset_index()
        .rename(columns={"MS2_parsed": "ms2"})
    )

    # Flag groups that have at least one non-empty MS2
    has_ms2 = (
        df_aligned.groupby("aligned_feature_id")["MS2_parsed"]
        .apply(lambda s: any(len(x) > 0 for x in s))
        .reset_index()
        .rename(columns={"MS2_parsed": "has_ms2"})
    )

    # Pivot: aligned_feature_id × sample_id → max intensity
    pivot = (
        df_aligned.pivot_table(
            index="aligned_feature_id",
            columns="sample_id",
            values="intensity",
            aggfunc="max",
        )
        .reset_index()
    )

    result = agg.merge(ms2_agg, on="aligned_feature_id")
    result = result.merge(has_ms2, on="aligned_feature_id")
    result = result.merge(pivot, on="aligned_feature_id")

    # Keep only features with MS2
    before = len(result)
    result = result[result["has_ms2"]].drop(columns=["has_ms2"])
    logging.info(f"MS2 filter: {len(result):,}/{before:,} aligned features retained")

    result = result.sort_values(["ion_mode", "mz_mean", "rt_mean"]).reset_index(drop=True)
    result.insert(0, "feature_id", range(1, len(result) + 1))
    result.drop(columns=["aligned_feature_id"], inplace=True)

    return result


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def print_summary(df_raw: pd.DataFrame, df_out: pd.DataFrame, args) -> None:
    samples = df_raw["sample_id"].unique()
    modes = df_raw["ion_mode"].value_counts().to_dict()

    print("\n" + "=" * 60)
    print("  MERGE SUMMARY")
    print("=" * 60)
    print(f"  Samples processed : {len(samples)}")
    print(f"  Ion modes         : {modes}")
    print(f"  Quality threshold : {args.quality}")
    print(f"  mz tolerance      : {args.mz_ppm} ppm")
    print(f"  RT tolerance      : {args.rt_tol} s")
    print(f"  MS2 refinement    : {'enabled' if not args.no_ms2 else 'disabled'} "
          f"(sim ≥ {args.ms2_sim})")
    print(f"  Aligned features  : {len(df_out):,}")
    if "ion_mode" in df_out.columns:
        for mode, cnt in df_out["ion_mode"].value_counts().items():
            print(f"    {mode:>8}: {cnt:,}")
    ubiq = (df_out["n_samples"] == len(samples)).sum()
    print(f"  Ubiquitous features (in all samples): {ubiq:,}")
    if "ms2" in df_out.columns:
        n_ms2 = (df_out["ms2"] != "[]").sum()
        print(f"  Features with MS2 : {n_ms2:,} (all retained features have MS2)")
    print(f"  Output            : {args.output}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def find_peaks_dir(study_dir: Path) -> Path:
    """Locate the peaks/ directory, tolerating one level of nesting."""
    direct = study_dir / "peaks"
    if direct.is_dir():
        return direct
    nested = sorted(study_dir.glob("*/peaks"))
    if nested:
        return nested[0]
    raise FileNotFoundError(
        f"Could not find a 'peaks/' directory under {study_dir}. "
        "Expected structure: <study_dir>/peaks/ or <study_dir>/<id>/peaks/"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge per-sample peak CSVs into an aligned feature × sample matrix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("study_dir", help="Path to study directory (contains peaks/ subdirectory)")
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output CSV path (default: <study_dir>/merged_peaks.csv)",
    )
    parser.add_argument(
        "--quality", "-q", type=float, default=0.0,
        help="Minimum quality score to retain a feature (0–1)",
    )
    parser.add_argument(
        "--mz-ppm", type=float, default=10.0,
        help="mz alignment tolerance in ppm",
    )
    parser.add_argument(
        "--rt-tol", type=float, default=10.0,
        help="RT alignment tolerance in seconds",
    )
    parser.add_argument(
        "--ms2-sim", type=float, default=0.7,
        help="MS2 cosine similarity threshold for feature identity confirmation",
    )
    parser.add_argument(
        "--no-ms2", action="store_true",
        help="Skip MS2-based alignment refinement even if MS2 data is present",
    )
    parser.add_argument(
        "--mode", default="all", choices=["all", "NEG", "POS", "UNKNOWN"],
        help="Process only a specific ion mode",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    study_dir = Path(args.study_dir).resolve()
    if not study_dir.is_dir():
        sys.exit(f"ERROR: study_dir not found: {study_dir}")

    peaks_dir = find_peaks_dir(study_dir)
    logging.info(f"Peaks directory: {peaks_dir}")

    # Determine output path (same level as peaks/)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = peaks_dir.parent / "merged_peaks.csv"
    args.output = str(output_path)

    # --- Load ---
    df = load_peaks(peaks_dir, quality_threshold=args.quality)

    # --- Ion mode filter ---
    if args.mode != "all":
        before = len(df)
        df = df[df["ion_mode"] == args.mode]
        logging.info(f"Ion mode filter '{args.mode}': {len(df):,}/{before:,} features retained")

    if df.empty:
        sys.exit("ERROR: No features remaining after filters.")

    # --- Align per ion mode (keep modes independent) ---
    aligned_frames = []
    for mode in sorted(df["ion_mode"].unique()):
        mode_df = df[df["ion_mode"] == mode].copy()
        logging.info(
            f"Aligning {len(mode_df):,} features across "
            f"{mode_df['sample_id'].nunique()} samples [{mode}] ..."
        )
        aligned = align_features(
            mode_df,
            mz_ppm_tol=args.mz_ppm,
            rt_tol=args.rt_tol,
            use_ms2=not args.no_ms2,
            ms2_sim_threshold=args.ms2_sim,
        )
        n_groups = aligned["aligned_feature_id"].nunique()
        logging.info(f"  → {n_groups:,} aligned feature groups [{mode}]")
        aligned_frames.append(aligned)

    df_aligned = pd.concat(aligned_frames, ignore_index=True)

    # --- Build output matrix ---
    logging.info("Building feature × sample intensity matrix ...")
    feature_matrix = build_feature_matrix(df_aligned)

    # --- Save ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_matrix.to_csv(output_path, index=False)
    logging.info(f"Saved {len(feature_matrix):,} features to {output_path}")

    print_summary(df, feature_matrix, args)


if __name__ == "__main__":
    main()
