#!/usr/bin/env python3
"""
analyze_peaks.py — Statistical analysis and visualization of merged peak data.

Reads merged_peaks.csv + factors.csv from a study directory and produces:
  1. sample_overview.png  — TIC per sample, colored by sample type / treatment
  2. missing_values.png   — Missing value rate per sample and feature distribution
  3. pca.png              — PCA of biological samples, colored by treatment
  4. heatmap.png          — Top variable features (log2 intensity, clustered)
  5. volcano_*.png        — Volcano plots for pairwise treatment comparisons

Usage:
    python analyze_peaks.py /path/to/study_dir [options]

    # Example:
    python analyze_peaks.py result/studies/ST003882 --ref-group C
"""

import argparse
import logging
import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

GROUP_PALETTE = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488",
    "#F39B7F", "#8491B4", "#91D1C2", "#DC0000",
    "#7E6148", "#B09C85",
]

SAMPLE_TYPE_COLORS = {
    "biological": "#4DBBD5",
    "_BLANK_":    "#AAAAAA",
    "_QC_":       "#F39B7F",
    "other":      "#CCCCCC",
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(study_dir: Path):
    """Return (feature_matrix, factors, sample_cols, meta_cols)."""
    # Find merged_peaks.csv (may be nested one level)
    merged = study_dir / "merged_peaks.csv"
    if not merged.exists():
        candidates = sorted(study_dir.glob("*/merged_peaks.csv"))
        if not candidates:
            sys.exit(f"ERROR: merged_peaks.csv not found under {study_dir}. "
                     "Run merge_peaks.py first.")
        merged = candidates[0]

    factors_path = study_dir / "factors.csv"
    if not factors_path.exists():
        candidates = sorted(study_dir.glob("*/factors.csv"))
        if not candidates:
            sys.exit(f"ERROR: factors.csv not found under {study_dir}.")
        factors_path = candidates[0]

    logging.info(f"Loading features: {merged}")
    feat = pd.read_csv(merged)

    logging.info(f"Loading factors: {factors_path}")
    factors = pd.read_csv(factors_path)

    # Parse treatment from the 'factors' column: "Treatment:XX | ..."
    factors["treatment"] = (
        factors["factors"]
        .str.extract(r"Treatment:([^|]+)")
        [0]
        .str.strip()
    )
    # Strip the filename extension from raw_data to get sample_id
    factors["sample_id"] = factors["raw_data"].str.replace(r"\.mzML$", "", regex=True)

    # Identify metadata vs intensity columns in feature matrix
    meta_cols = [c for c in feat.columns
                 if c in {"feature_id", "mz_mean", "mz_std", "rt_mean", "rt_std",
                          "ion_mode", "n_samples", "quality_mean", "quality_max",
                          "mz_ppm_spread", "ms2"}]
    sample_cols = [c for c in feat.columns if c not in meta_cols]

    logging.info(f"Features: {len(feat):,}  |  Samples: {len(sample_cols)}")
    return feat, factors, sample_cols, meta_cols


def build_sample_meta(sample_cols: list, factors: pd.DataFrame) -> pd.DataFrame:
    """
    Build a per-sample metadata DataFrame indexed by sample_id.
    Classifies each sample as biological / _BLANK_ / _QC_ / other.
    """
    meta = pd.DataFrame({"sample_id": sample_cols})
    meta = meta.merge(
        factors[["sample_id", "treatment", "sample_source"]],
        on="sample_id", how="left",
    )
    meta["treatment"] = meta["treatment"].fillna("unknown")
    meta["sample_source"] = meta["sample_source"].fillna("unknown")

    def classify(row):
        src = row["sample_source"]
        if src in ("_BLANK_",):
            return "_BLANK_"
        if src in ("_QC_",):
            return "_QC_"
        if src in ("Not applicable", "unknown"):
            return "other"
        return "biological"

    meta["sample_type"] = meta.apply(classify, axis=1)
    return meta.set_index("sample_id")


# ---------------------------------------------------------------------------
# Intensity matrix helpers
# ---------------------------------------------------------------------------

def intensity_matrix(feat: pd.DataFrame, sample_cols: list) -> pd.DataFrame:
    """Return the raw intensity sub-matrix (features × samples)."""
    return feat[sample_cols].copy()


def log2_imputed(intmat: pd.DataFrame) -> pd.DataFrame:
    """Log2-transform with half-minimum imputation per feature."""
    mat = intmat.copy().astype(float)
    # Half-minimum imputation per feature (row)
    row_min = mat.min(axis=1)
    for col in mat.columns:
        mask = mat[col].isna()
        mat.loc[mask, col] = row_min[mask] / 2.0
    # Guard against zeros / negatives after imputation
    mat = mat.clip(lower=1e-6)
    return np.log2(mat)


# ---------------------------------------------------------------------------
# Plot 1: Sample overview (TIC)
# ---------------------------------------------------------------------------

def plot_sample_overview(intmat: pd.DataFrame, sample_meta: pd.DataFrame,
                         out_path: Path) -> None:
    tic = intmat.sum(axis=0)  # total intensity per sample

    # Order: blanks → QC → biological (by treatment) → other
    order_priority = {"_BLANK_": 0, "_QC_": 1, "biological": 2, "other": 3}
    sorted_samples = (
        sample_meta.assign(prio=sample_meta["sample_type"].map(order_priority))
        .sort_values(["prio", "treatment"])
        .index.tolist()
    )
    tic = tic.reindex(sorted_samples)

    # Color by treatment for biological, else by type
    treatments = sample_meta.loc[sorted_samples, "treatment"]
    sample_types = sample_meta.loc[sorted_samples, "sample_type"]
    bio_treatments = sorted(sample_meta[sample_meta["sample_type"] == "biological"]["treatment"].unique())
    treat_color = {t: GROUP_PALETTE[i % len(GROUP_PALETTE)] for i, t in enumerate(bio_treatments)}

    colors = []
    for sid in sorted_samples:
        stype = sample_types[sid]
        if stype == "biological":
            colors.append(treat_color.get(treatments[sid], "#999999"))
        else:
            colors.append(SAMPLE_TYPE_COLORS.get(stype, "#CCCCCC"))

    fig, ax = plt.subplots(figsize=(max(12, len(sorted_samples) * 0.15), 5))
    ax.bar(range(len(tic)), tic.values / 1e6, color=colors, width=0.8, edgecolor="none")
    ax.set_xticks(range(len(sorted_samples)))
    ax.set_xticklabels(sorted_samples, rotation=90, fontsize=5)
    ax.set_ylabel("Total Ion Current (×10⁶)")
    ax.set_title("Sample Overview — Total Ion Current")

    # Legend
    legend_handles = [
        mpatches.Patch(color=treat_color[t], label=f"Treatment: {t}") for t in bio_treatments
    ]
    legend_handles += [
        mpatches.Patch(color=SAMPLE_TYPE_COLORS["_BLANK_"], label="Blank"),
        mpatches.Patch(color=SAMPLE_TYPE_COLORS["_QC_"], label="QC"),
        mpatches.Patch(color=SAMPLE_TYPE_COLORS["other"], label="Other"),
    ]
    ax.legend(handles=legend_handles, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Missing value analysis
# ---------------------------------------------------------------------------

def plot_missing_values(intmat: pd.DataFrame, sample_meta: pd.DataFrame,
                        out_path: Path) -> None:
    missing_per_sample = intmat.isna().mean(axis=0) * 100   # % missing per sample
    missing_per_feature = intmat.isna().mean(axis=1) * 100  # % missing per feature

    bio_samples = sample_meta[sample_meta["sample_type"] == "biological"].index.tolist()
    bio_samples = [s for s in bio_samples if s in intmat.columns]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel A: missing rate per sample (biological only)
    treatments = sample_meta.loc[bio_samples, "treatment"]
    bio_treatments = sorted(treatments.unique())
    treat_color = {t: GROUP_PALETTE[i % len(GROUP_PALETTE)] for i, t in enumerate(bio_treatments)}
    colors = [treat_color.get(treatments[s], "#999999") for s in bio_samples]

    ax = axes[0]
    ax.barh(range(len(bio_samples)),
            missing_per_sample.reindex(bio_samples).values,
            color=colors, height=0.8)
    ax.set_yticks(range(len(bio_samples)))
    ax.set_yticklabels(bio_samples, fontsize=6)
    ax.set_xlabel("Missing features (%)")
    ax.set_title("Missing rate per biological sample")
    ax.invert_yaxis()

    # Panel B: histogram of missing rate per feature
    ax = axes[1]
    ax.hist(missing_per_feature, bins=50, color="#4DBBD5", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Missing rate per feature (%)")
    ax.set_ylabel("Feature count")
    ax.set_title("Distribution of per-feature missing rate")
    for pct in [20, 50, 80]:
        ax.axvline(pct, color="red", linestyle="--", linewidth=0.8, alpha=0.6,
                   label=f"{pct}%")
    ax.legend(fontsize=8)

    # Panel C: cumulative features retained vs missing threshold
    ax = axes[2]
    thresholds = np.arange(0, 101, 1)
    retained = [(missing_per_feature <= t).sum() for t in thresholds]
    ax.plot(thresholds, retained, color="#E64B35", linewidth=2)
    ax.set_xlabel("Max allowed missing rate (%)")
    ax.set_ylabel("Features retained")
    ax.set_title("Feature retention vs missing threshold")
    ax.grid(True, alpha=0.3)
    for ref in [20, 50]:
        n = (missing_per_feature <= ref).sum()
        ax.axvline(ref, color="gray", linestyle="--", linewidth=0.8)
        ax.annotate(f"{n:,}", xy=(ref, n), fontsize=8, color="gray")

    plt.suptitle("Missing Value Analysis", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: PCA
# ---------------------------------------------------------------------------

def plot_pca(log2mat: pd.DataFrame, sample_meta: pd.DataFrame,
             out_path: Path, n_top: int = 2000) -> None:
    bio_samples = sample_meta[sample_meta["sample_type"] == "biological"].index.tolist()
    bio_samples = [s for s in bio_samples if s in log2mat.columns]
    if len(bio_samples) < 3:
        logging.warning("Not enough biological samples for PCA, skipping.")
        return

    sub = log2mat[bio_samples]

    # Select top variable features
    feature_var = sub.var(axis=1)
    top_idx = feature_var.nlargest(min(n_top, len(feature_var))).index
    sub = sub.loc[top_idx]

    # Center features
    X = sub.values.T  # samples × features
    X = X - X.mean(axis=0)

    # SVD-based PCA
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    explained = (S ** 2) / (S ** 2).sum() * 100
    scores = U * S  # sample scores

    treatments = sample_meta.loc[bio_samples, "treatment"]
    bio_treatments = sorted(treatments.unique())
    treat_color = {t: GROUP_PALETTE[i % len(GROUP_PALETTE)] for i, t in enumerate(bio_treatments)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax_idx, (pc_x, pc_y) in enumerate([(0, 1), (0, 2)]):
        ax = axes[ax_idx]
        for treat in bio_treatments:
            mask = [treatments[s] == treat for s in bio_samples]
            x = scores[mask, pc_x]
            y = scores[mask, pc_y]
            ax.scatter(x, y, label=treat,
                       color=treat_color[treat], s=60, alpha=0.85, edgecolors="white", linewidth=0.4)
        ax.set_xlabel(f"PC{pc_x+1} ({explained[pc_x]:.1f}%)")
        ax.set_ylabel(f"PC{pc_y+1} ({explained[pc_y]:.1f}%)")
        ax.set_title(f"PC{pc_x+1} vs PC{pc_y+1}")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        if ax_idx == 1:
            ax.legend(title="Treatment", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)

    plt.suptitle(f"PCA — Biological Samples (top {min(n_top, len(feature_var)):,} variable features)",
                 fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 4: Heatmap of top variable features
# ---------------------------------------------------------------------------

def plot_heatmap(log2mat: pd.DataFrame, sample_meta: pd.DataFrame,
                 out_path: Path, n_features: int = 50) -> None:
    bio_samples = sample_meta[sample_meta["sample_type"] == "biological"].index.tolist()
    bio_samples = [s for s in bio_samples if s in log2mat.columns]
    if not bio_samples:
        logging.warning("No biological samples for heatmap.")
        return

    sub = log2mat[bio_samples]

    # Top N most variable features
    top_feat = sub.var(axis=1).nlargest(n_features).index
    mat = sub.loc[top_feat]

    # Z-score per feature
    mat_z = mat.subtract(mat.mean(axis=1), axis=0).divide(mat.std(axis=1).clip(lower=1e-6), axis=0)

    # Cluster features
    row_link = linkage(pdist(mat_z.values, metric="euclidean"), method="ward")
    row_order = dendrogram(row_link, no_plot=True)["leaves"]

    # Order samples by treatment
    treatments = sample_meta.loc[bio_samples, "treatment"]
    bio_treatments = sorted(treatments.unique())
    treat_color = {t: GROUP_PALETTE[i % len(GROUP_PALETTE)] for i, t in enumerate(bio_treatments)}
    col_order = treatments.sort_values().index.tolist()
    sorted_treats = treatments.reindex(col_order)

    mat_plot = mat_z.iloc[row_order][col_order]

    fig_h = max(8, n_features * 0.18)
    fig_w = max(12, len(bio_samples) * 0.15)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(mat_plot.values, aspect="auto", cmap="RdBu_r",
                   vmin=-2.5, vmax=2.5, interpolation="none")

    # Sample annotation bar at top
    bar_h = 0.8
    bar_ax = ax.inset_axes([0, 1.01, 1, 0.03])
    bar_ax.set_xlim(0, len(col_order))
    bar_ax.set_yticks([])
    bar_ax.set_xticks([])
    for i, s in enumerate(col_order):
        bar_ax.add_patch(plt.Rectangle((i, 0), 1, bar_h,
                                       color=treat_color.get(sorted_treats[s], "#999999")))

    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels(col_order, rotation=90, fontsize=5)
    ax.set_yticks([])
    ax.set_ylabel(f"Top {n_features} variable features")

    plt.colorbar(im, ax=ax, shrink=0.4, label="Z-score (log₂ intensity)")

    legend_handles = [mpatches.Patch(color=treat_color[t], label=t) for t in bio_treatments]
    ax.legend(handles=legend_handles, title="Treatment",
              bbox_to_anchor=(1.12, 1), loc="upper left", fontsize=8)

    ax.set_title(f"Top {n_features} Variable Features — Biological Samples", pad=20)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 5: Volcano plots
# ---------------------------------------------------------------------------

def _bh_correct(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    adjusted = pvals * n / ranks
    # Enforce monotonicity (take cumulative minimum from the right)
    adjusted = np.minimum.accumulate(adjusted[order][::-1])[::-1]
    result = np.empty(n)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def plot_volcanos(log2mat: pd.DataFrame, sample_meta: pd.DataFrame,
                 out_dir: Path, comparisons: list,
                 fc_thresh: float = 1.0, p_thresh: float = 0.05) -> None:
    bio_meta = sample_meta[sample_meta["sample_type"] == "biological"]

    for ref, trt in comparisons:
        samples_ref = bio_meta[bio_meta["treatment"] == ref].index.tolist()
        samples_trt = bio_meta[bio_meta["treatment"] == trt].index.tolist()
        samples_ref = [s for s in samples_ref if s in log2mat.columns]
        samples_trt = [s for s in samples_trt if s in log2mat.columns]

        if len(samples_ref) < 2 or len(samples_trt) < 2:
            logging.warning(f"Skipping {trt} vs {ref}: not enough samples.")
            continue

        out_path = out_dir / f"volcano_{trt}_vs_{ref}.png"
        mat_a = log2mat[samples_ref].values.astype(float)
        mat_b = log2mat[samples_trt].values.astype(float)
        n_a, n_b = mat_a.shape[1], mat_b.shape[1]

        fc = mat_b.mean(axis=1) - mat_a.mean(axis=1)

        # Vectorised Welch t-test
        mean_a = mat_a.mean(axis=1)
        mean_b = mat_b.mean(axis=1)
        var_a = mat_a.var(axis=1, ddof=1)
        var_b = mat_b.var(axis=1, ddof=1)
        se = np.sqrt(var_a / n_a + var_b / n_b)
        se = np.clip(se, 1e-12, None)
        t_stat = (mean_b - mean_a) / se
        # Welch-Satterthwaite degrees of freedom
        df_w = se ** 4 / (
            (var_a / n_a) ** 2 / max(n_a - 1, 1) +
            (var_b / n_b) ** 2 / max(n_b - 1, 1)
        )
        df_w = np.clip(df_w, 1, None)
        pvals = 2 * stats.t.sf(np.abs(t_stat), df_w)
        pvals = np.nan_to_num(pvals, nan=1.0)

        adj_p = _bh_correct(pvals)
        neg_log_p = -np.log10(np.clip(adj_p, 1e-300, 1))

        sig_up   = (fc >=  fc_thresh) & (adj_p <= p_thresh)
        sig_down = (fc <= -fc_thresh) & (adj_p <= p_thresh)
        ns       = ~(sig_up | sig_down)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(fc[ns],       neg_log_p[ns],       c="#CCCCCC", s=8, alpha=0.6, linewidths=0)
        ax.scatter(fc[sig_up],   neg_log_p[sig_up],   c="#E64B35", s=12, alpha=0.8, linewidths=0,
                   label=f"Up in {trt} ({sig_up.sum()})")
        ax.scatter(fc[sig_down], neg_log_p[sig_down], c="#4DBBD5", s=12, alpha=0.8, linewidths=0,
                   label=f"Down in {trt} ({sig_down.sum()})")

        ax.axhline(-np.log10(p_thresh), color="gray", linestyle="--", linewidth=0.8,
                   label=f"p={p_thresh} (BH adj.)")
        ax.axvline( fc_thresh,  color="#999999", linestyle="--", linewidth=0.8)
        ax.axvline(-fc_thresh,  color="#999999", linestyle="--", linewidth=0.8)

        ax.set_xlabel(f"Log₂ FC  ({trt} / {ref})")
        ax.set_ylabel("−log₁₀ adjusted p-value (BH)")
        ax.set_title(f"Volcano: {trt} vs {ref}  (n={len(samples_trt)} vs {len(samples_ref)})")
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 6: Group-level summary (mean intensity per treatment, feature counts)
# ---------------------------------------------------------------------------

def plot_group_summary(intmat: pd.DataFrame, sample_meta: pd.DataFrame,
                       out_path: Path) -> None:
    bio_meta = sample_meta[sample_meta["sample_type"] == "biological"]
    bio_treatments = sorted(bio_meta["treatment"].unique())

    # Feature detection rate per treatment group
    detection_rate = {}
    sample_counts = {}
    for trt in bio_treatments:
        samples = bio_meta[bio_meta["treatment"] == trt].index.tolist()
        samples = [s for s in samples if s in intmat.columns]
        if not samples:
            continue
        rate = intmat[samples].notna().mean(axis=1).mean() * 100
        detection_rate[trt] = rate
        sample_counts[trt] = len(samples)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: detection rate
    ax = axes[0]
    colors = [GROUP_PALETTE[i % len(GROUP_PALETTE)] for i in range(len(bio_treatments))]
    treatments_with_data = [t for t in bio_treatments if t in detection_rate]
    rates = [detection_rate[t] for t in treatments_with_data]
    bars = ax.bar(treatments_with_data, rates, color=colors[:len(treatments_with_data)],
                  edgecolor="white")
    ax.set_xlabel("Treatment group")
    ax.set_ylabel("Mean feature detection rate (%)")
    ax.set_title("Feature Detection Rate per Group")
    ax.set_ylim(0, 105)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)

    # Panel B: sample count per group
    ax = axes[1]
    counts = [sample_counts[t] for t in treatments_with_data]
    bars = ax.bar(treatments_with_data, counts, color=colors[:len(treatments_with_data)],
                  edgecolor="white")
    ax.set_xlabel("Treatment group")
    ax.set_ylabel("Number of samples")
    ax.set_title("Sample Count per Treatment Group")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(cnt), ha="center", va="bottom", fontsize=10)

    plt.suptitle("Study Design Overview", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_comparisons(bio_treatments: list, ref_group: str) -> list:
    """Return list of (ref, trt) pairs."""
    others = [t for t in sorted(bio_treatments) if t != ref_group]
    return [(ref_group, t) for t in others]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Statistical analysis and visualization of merged peak data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("study_dir", help="Study directory (contains merged_peaks.csv and factors.csv)")
    parser.add_argument("--ref-group", default=None,
                        help="Reference treatment group for volcano plots (default: auto-detect 'C' or first group)")
    parser.add_argument("--fc-thresh", type=float, default=1.0,
                        help="Log2 fold-change threshold for significance")
    parser.add_argument("--p-thresh", type=float, default=0.05,
                        help="Adjusted p-value threshold for significance")
    parser.add_argument("--max-missing", type=float, default=50.0,
                        help="Max allowed missing rate (%%) per feature before analysis")
    parser.add_argument("--n-heatmap", type=int, default=50,
                        help="Number of top variable features in heatmap")
    parser.add_argument("--figures-dir", default=None,
                        help="Output directory for figures (default: <study_dir>/figures)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    study_dir = Path(args.study_dir).resolve()

    feat, factors, sample_cols, meta_cols = load_data(study_dir)
    sample_meta = build_sample_meta(sample_cols, factors)

    # Output directory — figures live next to merged_peaks.csv
    if args.figures_dir:
        fig_dir = Path(args.figures_dir)
    else:
        merged_candidates = (
            list(study_dir.glob("merged_peaks.csv")) +
            list(study_dir.glob("*/merged_peaks.csv"))
        )
        fig_dir = merged_candidates[0].parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Figures directory: {fig_dir}")

    intmat = intensity_matrix(feat, sample_cols)
    log2mat = log2_imputed(intmat)

    # Filter by missing rate for downstream analysis
    bio_samples = sample_meta[sample_meta["sample_type"] == "biological"].index.tolist()
    bio_samples = [s for s in bio_samples if s in intmat.columns]
    missing_rate = intmat[bio_samples].isna().mean(axis=1) * 100
    keep_mask = missing_rate <= args.max_missing
    logging.info(
        f"Missing rate filter (≤{args.max_missing}%): "
        f"{keep_mask.sum():,}/{len(keep_mask):,} features kept for analysis"
    )
    intmat_filt = intmat[keep_mask]
    log2mat_filt = log2mat[keep_mask]

    # Treatment groups
    bio_treatments = sorted(
        sample_meta[sample_meta["sample_type"] == "biological"]["treatment"].unique()
    )
    logging.info(f"Treatment groups: {bio_treatments}")

    ref_group = args.ref_group
    if ref_group is None:
        ref_group = "C" if "C" in bio_treatments else bio_treatments[0]
    if ref_group not in bio_treatments:
        logging.warning(f"--ref-group '{ref_group}' not in groups {bio_treatments}; using first.")
        ref_group = bio_treatments[0]
    logging.info(f"Reference group for volcano plots: {ref_group}")

    comparisons = build_comparisons(bio_treatments, ref_group)

    # --- Generate plots ---
    plot_sample_overview(intmat, sample_meta, fig_dir / "sample_overview.png")
    plot_missing_values(intmat, sample_meta, fig_dir / "missing_values.png")
    plot_pca(log2mat_filt, sample_meta, fig_dir / "pca.png")
    plot_heatmap(log2mat_filt, sample_meta, fig_dir / "heatmap.png", n_features=args.n_heatmap)
    plot_group_summary(intmat, sample_meta, fig_dir / "group_summary.png")
    plot_volcanos(log2mat_filt, sample_meta, fig_dir, comparisons,
                  fc_thresh=args.fc_thresh, p_thresh=args.p_thresh)

    print(f"\nAll figures saved to: {fig_dir}")
    print(f"Treatment groups: {bio_treatments}")
    print(f"Comparisons: {[f'{t} vs {ref_group}' for _, t in comparisons]}")


if __name__ == "__main__":
    main()
