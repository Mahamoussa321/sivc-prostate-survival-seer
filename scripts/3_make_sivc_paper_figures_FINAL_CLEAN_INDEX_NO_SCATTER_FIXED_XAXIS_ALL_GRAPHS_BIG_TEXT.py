#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Create PNG-only publication figures and clean tables for the SEER SIVC survival paper.

This updated version uses prettier publication-oriented colors, omits plot titles,
includes sample-size simulation figures designed for the new n-grid simulation runs,
forces simulation performance y-axes to start at zero, skips KM figures, removes time-based outputs, and restores the older pretty repeated-split boxplots
for the SEER real-data comparison figures.
It saves PNG files only.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# -----------------------------
# Global display names and style
# -----------------------------

MODEL_RENAME = {
    "Cox PH ridge": "Cox PH ridge",
    "Linear discrete-time hazard": "Linear discrete-time hazard",
    "Single-index varying-coefficient hazard": "Neural SIVC hazard",
    "Single-index no-VC ablation": "Single-index no-VC ablation",
}

MODEL_ORDER = [
    "Cox PH ridge",
    "Linear discrete-time hazard",
    "Neural SIVC hazard",
    "Single-index no-VC ablation",
]

MODEL_COLORS = {
    "Cox PH ridge": "#4C78A8",
    "Linear discrete-time hazard": "#F58518",
    "Neural SIVC hazard": "#54A24B",
    "Single-index no-VC ablation": "#B279A2",
}

SCENARIO_RENAME = {
    "complex_nonlinear": "Complex nonlinear",
    "near_linear": "Near-linear",
}

SCENARIO_COLORS = {
    "Complex nonlinear": "#E45756",
    "Near-linear": "#72B7B2",
}

# Larger global fonts for manuscript figures after LaTeX scaling.
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "axes.grid": False,
    "grid.color": "#D9D9D9",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "font.size": 16,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "figure.titlesize": 18,
    "axes.titlesize": 18,
    "savefig.facecolor": "white",
})

# -----------------------------
# Utility functions
# -----------------------------

def clean_label(value: str) -> str:
    return MODEL_RENAME.get(str(value), str(value))


def clean_scenario(value: str) -> str:
    return SCENARIO_RENAME.get(str(value), str(value).replace("_", " ").title())


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def finalize_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    if grid_axis in {"both", "x"}:
        ax.grid(True, axis="x", alpha=0.55)
    if grid_axis in {"both", "y"}:
        ax.grid(True, axis="y", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_png(fig: plt.Figure, out_dir: Path, name: str, dpi: int = 300) -> None:
    out = out_dir / f"{name}.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def set_performance_ylim_from_zero(ax: plt.Axes, values: Sequence[float], upper_floor: float = 0.90) -> None:
    """Force performance plots to start at 0 while keeping a clean upper bound."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        ax.set_ylim(0.0, upper_floor)
        return
    ymax = float(np.nanmax(vals))
    # AUC/C-index are bounded by 1; round upward to a clean tick.
    upper = max(upper_floor, math.ceil((ymax + 0.02) * 10.0) / 10.0)
    upper = min(1.0, upper)
    ax.set_ylim(0.0, upper)


def maybe_latest_dir(base: Path, pattern: str, required_file: str) -> Optional[Path]:
    candidates = []
    for d in base.glob(pattern):
        if d.is_dir() and (d / required_file).exists():
            candidates.append(d)
    if not candidates:
        return None
    return sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0]


def count_repeats_in_summary(folder: Path) -> int:
    """Return number of repeated splits in a SEER summary folder."""
    f = folder / "seer_sivc_summary_all.csv"
    if not f.exists():
        return 0
    try:
        df = pd.read_csv(f, usecols=["repeat"])
        return int(df["repeat"].nunique())
    except Exception:
        return 0


def maybe_latest_repeated_seer_dir(base: Path, min_repeats: int = 2) -> Optional[Path]:
    """Prefer a SEER folder with repeated splits, avoiding quick one-repeat test runs."""
    candidates = []
    for d in base.glob("seer_sivc_paper_comparison_*"):
        if not d.is_dir():
            continue
        if not (d / "seer_sivc_summary_all.csv").exists():
            continue
        n_rep = count_repeats_in_summary(d)
        if n_rep >= min_repeats:
            candidates.append((d, n_rep))
    if not candidates:
        return None

    # Prefer the highest repeat count; break ties by newest modified time.
    candidates = sorted(
        candidates,
        key=lambda x: (x[1], x[0].stat().st_mtime),
        reverse=True,
    )
    chosen, n_rep = candidates[0]
    print(f"Selected repeated SEER folder with {n_rep} repeats: {chosen}")
    return chosen


def all_dirs_with_file(base: Path, pattern: str, required_file: str) -> List[Path]:
    dirs = [d for d in base.glob(pattern) if d.is_dir() and (d / required_file).exists()]
    return sorted(dirs, key=lambda x: x.stat().st_mtime)


def order_model_rows(df: pd.DataFrame, model_col: str = "model_label") -> pd.DataFrame:
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    out = df.copy()
    out["_order"] = out[model_col].map(order).fillna(999)
    out = out.sort_values(["_order", model_col]).drop(columns=["_order"])
    return out


def add_ci_columns(df: pd.DataFrame, mean_col: str, std_col: str, n_col: str) -> pd.DataFrame:
    """Add Monte Carlo SE/CI columns.

    Robust to one-repeat quick tests: pandas reports SD as NaN when n=1, so we
    treat the SD and SE as zero for plotting. This lets the KM/prediction test
    run create figures while the final manuscript should still use the 20-repeat
    SEER results.
    """
    out = df.copy()
    n = pd.to_numeric(out[n_col], errors="coerce").fillna(1).clip(lower=1)
    mean = pd.to_numeric(out[mean_col], errors="coerce")
    sd = pd.to_numeric(out[std_col], errors="coerce").fillna(0.0)
    out[std_col] = sd
    se = sd / np.sqrt(n)
    out[f"{mean_col}_se"] = se
    out[f"{mean_col}_ci_low"] = mean - 1.96 * se
    out[f"{mean_col}_ci_high"] = mean + 1.96 * se
    return out


def write_latex_table(df: pd.DataFrame, out_path: Path, caption: str, label: str) -> None:
    latex = df.to_latex(index=False, escape=False, caption=caption, label=label)
    out_path.write_text(latex, encoding="utf-8")
    print(f"Saved: {out_path}")


# -----------------------------
# Load and clean SEER results
# -----------------------------

def load_seer_results(seer_dir: Path, include_si: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_path = seer_dir / "seer_sivc_summary_all.csv"
    by_path = seer_dir / "seer_sivc_summary_by_model.csv"
    if not all_path.exists() or not by_path.exists():
        raise FileNotFoundError(f"Missing SEER summary files in {seer_dir}")

    all_df = pd.read_csv(all_path)
    by_df = pd.read_csv(by_path)

    keep_raw = ["Cox PH ridge", "Linear discrete-time hazard", "Single-index varying-coefficient hazard"]
    if include_si:
        keep_raw.append("Single-index no-VC ablation")

    all_df = all_df[all_df["model"].isin(keep_raw)].copy()
    by_df = by_df[by_df["model"].isin(keep_raw)].copy()

    all_df["model_label"] = all_df["model"].map(clean_label)
    by_df["model_label"] = by_df["model"].map(clean_label)

    grouped = []
    for model, g in all_df.groupby("model_label", sort=False):
        grouped.append({
            "model_label": model,
            "n_patients_total": int(g["n_patients_total"].iloc[0]),
            "n_repeats": int(g["repeat"].nunique()),
            "auc_mean": float(g["auc_known_5yr"].mean()),
            "auc_sd": float(g["auc_known_5yr"].std(ddof=1)),
            "auc_min": float(g["auc_known_5yr"].min()),
            "auc_max": float(g["auc_known_5yr"].max()),
            "cindex_mean": float(g["approx_harrell_c"].mean()),
            "cindex_sd": float(g["approx_harrell_c"].std(ddof=1)),
            "cindex_min": float(g["approx_harrell_c"].min()),
            "cindex_max": float(g["approx_harrell_c"].max()),
            "fit_seconds_mean": float(g["fit_seconds"].mean()),
            "fit_seconds_sd": float(g["fit_seconds"].std(ddof=1)),
        })

    clean_by = pd.DataFrame(grouped)
    clean_by = add_ci_columns(clean_by, "auc_mean", "auc_sd", "n_repeats")
    clean_by = add_ci_columns(clean_by, "cindex_mean", "cindex_sd", "n_repeats")
    clean_by = order_model_rows(clean_by)
    all_df = order_model_rows(all_df)
    return all_df, clean_by


# -----------------------------
# Load and clean simulation results
# -----------------------------

def load_simulation_results(
    outputs_dir: Path,
    sim_dir: Optional[Path],
    include_si: bool = False,
    min_repeats: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Path]]:
    if sim_dir is not None:
        dirs = [sim_dir]
    else:
        dirs = all_dirs_with_file(outputs_dir, "sivc_simulation*", "sivc_simulation_summary_by_model.csv")

    all_parts = []
    used_dirs = []
    keep_raw = ["Cox PH ridge", "Linear discrete-time hazard", "Single-index varying-coefficient hazard"]
    if include_si:
        keep_raw.append("Single-index no-VC ablation")

    for d in dirs:
        all_path = d / "sivc_simulation_summary_all.csv"
        by_path = d / "sivc_simulation_summary_by_model.csv"
        if not all_path.exists() or not by_path.exists():
            continue
        try:
            all_df = pd.read_csv(all_path)
            by_df = pd.read_csv(by_path)
        except Exception as exc:
            print(f"Skipping unreadable simulation folder {d}: {exc}")
            continue

        if "n_repeats" in by_df.columns and pd.to_numeric(by_df["n_repeats"], errors="coerce").max() < min_repeats:
            continue
        if "model" not in all_df.columns:
            continue

        all_df = all_df[all_df["model"].isin(keep_raw)].copy()
        if all_df.empty:
            continue
        all_df["model_label"] = all_df["model"].map(clean_label)
        all_df["scenario_label"] = all_df["scenario"].map(clean_scenario)
        all_df["source_dir"] = str(d)
        all_parts.append(all_df)
        used_dirs.append(d)

    if not all_parts:
        raise FileNotFoundError("No usable simulation summary folders found.")

    all_cat = pd.concat(all_parts, ignore_index=True)

    grouped = []
    for (scenario, scenario_label, n_total, model_label), g in all_cat.groupby(
        ["scenario", "scenario_label", "n_total", "model_label"], sort=False
    ):
        n_rep = int(g["repeat"].nunique()) if "repeat" in g.columns else int(len(g))
        grouped.append({
            "scenario": scenario,
            "scenario_label": scenario_label,
            "n_total": int(n_total),
            "model_label": model_label,
            "n_repeats": n_rep,
            "auc_mean": float(g["auc_tmax_known"].mean()),
            "auc_sd": float(g["auc_tmax_known"].std(ddof=1)),
            "cindex_mean": float(g["approx_harrell_c"].mean()),
            "cindex_sd": float(g["approx_harrell_c"].std(ddof=1)),
            "fit_seconds_mean": float(g["fit_seconds"].mean()),
            "fit_seconds_sd": float(g["fit_seconds"].std(ddof=1)),
        })

    clean_by = pd.DataFrame(grouped)
    clean_by = add_ci_columns(clean_by, "auc_mean", "auc_sd", "n_repeats")
    clean_by = add_ci_columns(clean_by, "cindex_mean", "cindex_sd", "n_repeats")
    clean_by = order_model_rows(clean_by)
    return all_cat, clean_by, used_dirs


# -----------------------------
# Plotting functions: SEER
# -----------------------------

def plot_metric_mean_ci(df: pd.DataFrame, metric: str, xlabel: str, file_name: str, out_dir: Path, dpi: int) -> None:
    df = order_model_rows(df).copy()
    y = np.arange(len(df))

    mean_col = f"{metric}_mean"
    sd_col = f"{metric}_sd"
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"
    if low_col not in df.columns:
        low_col = f"{metric}_mean_ci_low"
    if high_col not in df.columns:
        high_col = f"{metric}_mean_ci_high"

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for yi, (_, row) in enumerate(df.iterrows()):
        model = row["model_label"]
        color = MODEL_COLORS.get(model, "#4C78A8")
        mean = float(row[mean_col])
        low = float(row[low_col])
        high = float(row[high_col])
        sd = float(row[sd_col])
        ax.errorbar(mean, yi, xerr=[[mean - low], [high - mean]], fmt="o", color=color,
                    ecolor=color, elinewidth=2.4, capsize=5, markersize=8,
                    markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.0)
        ax.text(high + 0.0012, yi, f"{mean:.4f} ± {sd:.4f}", va="center", fontsize=13, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_label"].tolist())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.invert_yaxis()
    low_vals = pd.to_numeric(df[low_col], errors="coerce").to_numpy(float)
    high_vals = pd.to_numeric(df[high_col], errors="coerce").to_numpy(float)
    mean_vals = pd.to_numeric(df[mean_col], errors="coerce").to_numpy(float)
    low_vals = np.where(np.isfinite(low_vals), low_vals, mean_vals)
    high_vals = np.where(np.isfinite(high_vals), high_vals, mean_vals)
    xmin = float(np.nanmin(low_vals))
    xmax = float(np.nanmax(high_vals))
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin == xmax:
        center = float(np.nanmean(mean_vals))
        xmin, xmax = center - 0.01, center + 0.01
    pad = max((xmax - xmin) * 0.22, 0.003)
    ax.set_xlim(xmin - pad * 0.15, xmax + pad)
    finalize_axes(ax, grid_axis="x")
    save_png(fig, out_dir, file_name, dpi=dpi)


def plot_repeated_boxstrip(all_df: pd.DataFrame, metric_col: str, ylabel: str, file_name: str, out_dir: Path, dpi: int) -> None:
    df = order_model_rows(all_df).copy()
    models = [m for m in MODEL_ORDER if m in set(df["model_label"])]
    data = [df.loc[df["model_label"] == m, metric_col].dropna().to_numpy(float) for m in models]
    positions = np.arange(1, len(models) + 1)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bp = ax.boxplot(data, positions=positions, widths=0.56, patch_artist=True,
                    medianprops=dict(color="#333333", linewidth=2),
                    whiskerprops=dict(color="#333333", linewidth=1.4),
                    capprops=dict(color="#333333", linewidth=1.4),
                    boxprops=dict(color="#333333", linewidth=1.4))

    rng = np.random.default_rng(2026)
    for i, (m, arr) in enumerate(zip(models, data), start=1):
        color = MODEL_COLORS.get(m, "#4C78A8")
        bp["boxes"][i - 1].set_facecolor(color)
        bp["boxes"][i - 1].set_alpha(0.35)
        x = rng.normal(i, 0.045, size=len(arr))
        ax.scatter(x, arr, s=22, alpha=0.32, color=color, edgecolor=color)
        if len(arr) > 0:
            mean_val = float(np.mean(arr))
            ax.scatter([i], [mean_val], marker="D", s=60, color=color, edgecolor="white", linewidth=0.7, zorder=4)

    ax.set_xticks(positions)
    ax.set_xticklabels(models, rotation=0)
    ax.set_ylabel(ylabel)
    finalize_axes(ax, grid_axis="y")
    save_png(fig, out_dir, file_name, dpi=dpi)


def plot_paired_gain(all_df: pd.DataFrame, metric_col: str, ylabel: str, file_name: str, out_dir: Path, dpi: int) -> pd.DataFrame:
    piv = all_df.pivot_table(index="repeat", columns="model_label", values=metric_col)
    if "Neural SIVC hazard" not in piv.columns:
        print(f"Skipping {file_name}: no Neural SIVC hazard column.")
        return pd.DataFrame()

    rows = []
    benchmark_colors = {
        "Cox PH ridge": MODEL_COLORS["Cox PH ridge"],
        "Linear discrete-time hazard": MODEL_COLORS["Linear discrete-time hazard"],
    }
    for benchmark in ["Cox PH ridge", "Linear discrete-time hazard"]:
        if benchmark not in piv.columns:
            continue
        gain = piv["Neural SIVC hazard"] - piv[benchmark]
        n = int(gain.notna().sum())
        mean_gain = float(gain.mean())
        sd_gain = float(gain.std(ddof=1)) if n > 1 else 0.0
        if not np.isfinite(sd_gain):
            sd_gain = 0.0
        rows.append({
            "comparison": f"Neural SIVC - {benchmark}",
            "mean_gain": mean_gain,
            "sd_gain": sd_gain,
            "n_repeats": n,
            "ci_low": float(mean_gain - 1.96 * sd_gain / math.sqrt(max(n, 1))),
            "ci_high": float(mean_gain + 1.96 * sd_gain / math.sqrt(max(n, 1))),
            "color": benchmark_colors.get(benchmark, "#4C78A8"),
        })

    gain_df = pd.DataFrame(rows)
    if gain_df.empty:
        return gain_df

    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.axvline(0, linestyle="--", linewidth=1.2, color="#666666")
    y = np.arange(len(gain_df))
    for yi, (_, row) in enumerate(gain_df.iterrows()):
        m = float(row["mean_gain"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        color = row["color"]
        ax.errorbar(m, yi, xerr=[[m - low], [high - m]], fmt="o", color=color,
                    ecolor=color, elinewidth=2.4, capsize=5, markersize=8,
                    markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.0)
        ax.text(high + 0.00018, yi, f"{m:.4f}", va="center", fontsize=13)
    ax.set_yticks(y)
    ax.set_yticklabels(gain_df["comparison"].tolist())
    ax.set_xlabel(ylabel)
    ax.invert_yaxis()
    finalize_axes(ax, grid_axis="x")
    save_png(fig, out_dir, file_name, dpi=dpi)
    return gain_df


def plot_fit_time(df: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    df = order_model_rows(df).copy()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y = np.arange(len(df))
    for yi, (_, row) in enumerate(df.iterrows()):
        model = row["model_label"]
        color = MODEL_COLORS.get(model, "#4C78A8")
        mean = float(row["fit_seconds_mean"])
        sd = float(row["fit_seconds_sd"])
        ax.barh(yi, mean, color=color, alpha=0.82, xerr=sd, capsize=4)
        ax.text(mean + max(df["fit_seconds_mean"]) * 0.02, yi, f"{mean:.1f}s", va="center", fontsize=13)
    ax.set_yticks(y)
    ax.set_yticklabels(df["model_label"].tolist())
    ax.set_xlabel("Mean fitting time per split (seconds)")
    ax.invert_yaxis()
    finalize_axes(ax, grid_axis="x")
    save_png(fig, out_dir, "fig7_seer_fit_time", dpi=dpi)


# -----------------------------
# Plotting functions: simulation
# -----------------------------

def plot_sim_by_n(sim_by: pd.DataFrame, scenario_label: str, metric: str, ylabel: str, file_name: str, out_dir: Path, dpi: int) -> None:
    d = sim_by[sim_by["scenario_label"] == scenario_label].copy()
    if d.empty:
        print(f"Skipping {file_name}: no rows for scenario {scenario_label}.")
        return

    # Treat the design sample sizes as discrete study settings rather than as a
    # continuous numeric axis. This avoids crowding small n values on the left
    # and leaving a huge empty gap before 20,000.
    n_vals = sorted(pd.to_numeric(d["n_total"], errors="coerce").dropna().unique().tolist())
    pos_map = {float(n): i for i, n in enumerate(n_vals)}
    x_pos = np.arange(len(n_vals), dtype=float)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    y_upper_values = []
    for model in [m for m in MODEL_ORDER if m != "Single-index no-VC ablation"]:
        g = d[d["model_label"] == model].sort_values("n_total")
        if g.empty:
            continue
        x = g["n_total"].astype(float).map(pos_map).to_numpy(float)
        y = g[f"{metric}_mean"].to_numpy(float)
        sd = g[f"{metric}_sd"].fillna(0.0).to_numpy(float)
        color = MODEL_COLORS.get(model, "#4C78A8")
        ax.plot(x, y, marker="o", linewidth=2.6, markersize=6.5, color=color, label=model)
        ax.fill_between(x, np.maximum(0.0, y - sd), y + sd, color=color, alpha=0.16)
        y_upper_values.extend((y + sd).tolist())

    ax.set_xlabel("Sample size")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{int(n):,}" for n in n_vals])
    ax.set_xlim(-0.25, len(n_vals) - 0.75 if len(n_vals) > 1 else 0.25)
    set_performance_ylim_from_zero(ax, y_upper_values, upper_floor=0.90)
    finalize_axes(ax, grid_axis="both")
    ax.legend(frameon=True, loc="best")
    save_png(fig, out_dir, file_name, dpi=dpi)

def plot_sim_grouped_at_max_n(sim_by: pd.DataFrame, metric: str, ylabel: str, file_name: str, out_dir: Path, dpi: int) -> None:
    parts = []
    for scenario_label, g in sim_by.groupby("scenario_label"):
        max_n = g["n_total"].max()
        parts.append(g[g["n_total"] == max_n].copy())
    d = pd.concat(parts, ignore_index=True)
    d = order_model_rows(d)

    scenarios = [sc for sc in ["Complex nonlinear", "Near-linear"] if sc in set(d["scenario_label"])]
    models = [m for m in ["Cox PH ridge", "Linear discrete-time hazard", "Neural SIVC hazard"] if m in set(d["model_label"])]
    x = np.arange(len(scenarios))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx, model in enumerate(models):
        vals = []
        errs = []
        for sc in scenarios:
            row = d[(d["scenario_label"] == sc) & (d["model_label"] == model)]
            vals.append(float(row[f"{metric}_mean"].iloc[0]) if not row.empty else np.nan)
            errs.append(float(row[f"{metric}_sd"].iloc[0]) if not row.empty else np.nan)
        offset = (idx - (len(models) - 1) / 2) * width
        color = MODEL_COLORS.get(model, "#4C78A8")
        ax.bar(x + offset, vals, width, yerr=errs, capsize=4, color=color, alpha=0.82, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel(ylabel)
    set_performance_ylim_from_zero(ax, vals, upper_floor=0.90)
    finalize_axes(ax, grid_axis="y")
    ax.legend(frameon=True, loc="best")
    save_png(fig, out_dir, file_name, dpi=dpi)


def compute_sim_gains(sim_by: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, scenario_label, n_total), g in sim_by.groupby(["scenario", "scenario_label", "n_total"]):
        piv = g.set_index("model_label")
        if "Neural SIVC hazard" not in piv.index:
            continue
        sivc_auc = float(piv.loc["Neural SIVC hazard", "auc_mean"])
        sivc_c = float(piv.loc["Neural SIVC hazard", "cindex_mean"])
        for benchmark in ["Cox PH ridge", "Linear discrete-time hazard"]:
            if benchmark not in piv.index:
                continue
            rows.append({
                "scenario": scenario,
                "scenario_label": scenario_label,
                "n_total": int(n_total),
                "comparison": f"Neural SIVC - {benchmark}",
                "auc_gain": sivc_auc - float(piv.loc[benchmark, "auc_mean"]),
                "cindex_gain": sivc_c - float(piv.loc[benchmark, "cindex_mean"]),
                "color": MODEL_COLORS.get(benchmark, "#4C78A8"),
            })
    return pd.DataFrame(rows)


def plot_sim_gain(gain_df: pd.DataFrame, metric: str, ylabel: str, file_name: str, out_dir: Path, dpi: int) -> None:
    if gain_df.empty:
        return
    idx = gain_df.groupby(["scenario_label", "comparison"])["n_total"].transform("max") == gain_df["n_total"]
    d = gain_df[idx].copy()
    d["label"] = d["scenario_label"] + "\n" + d["comparison"].str.replace("Neural SIVC - ", "vs ", regex=False)
    fig, ax = plt.subplots(figsize=(8.7, 5.5))
    ax.axvline(0, linestyle="--", linewidth=1.2, color="#666666")
    y = np.arange(len(d))
    vals = d[metric].to_numpy(float)
    colors = d["color"].tolist() if "color" in d.columns else ["#4C78A8"] * len(d)
    ax.barh(y, vals, color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"].tolist())
    ax.set_xlabel(ylabel)
    ax.invert_yaxis()
    finalize_axes(ax, grid_axis="x")
    pad = max(np.nanmax(np.abs(vals)) * 0.04, 0.002)
    for yi, v in zip(y, vals):
        ax.text(v + pad, yi, f"{v:.3f}", va="center", fontsize=13)
    save_png(fig, out_dir, file_name, dpi=dpi)


# -----------------------------
# Optional Kaplan-Meier curve
# -----------------------------

def find_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        cand_low = cand.lower()
        for c in columns:
            if cand_low in c.lower():
                return c
    return None



def prepare_index_probability_data(
    prediction_file: Optional[Path],
    model_keyword: str = "sivc",
) -> Optional[pd.DataFrame]:
    """Read patient-level predictions and standardize columns for index-probability plots."""
    if prediction_file is None:
        print("Skipping index-probability plots: no patient-level prediction file was found.")
        return None
    if not prediction_file.exists():
        print(f"Skipping index-probability plots: prediction file not found: {prediction_file}")
        return None

    print("Using patient-level prediction file for index-probability plots:", prediction_file)
    df = pd.read_csv(prediction_file)

    model_col = find_column(df.columns, ["model", "model_label", "method", "estimator"])
    if model_col is not None:
        mask = df[model_col].astype(str).str.lower().str.contains(model_keyword.lower(), na=False)
        if mask.any():
            df = df[mask].copy()
            print(f"Filtered prediction file to rows with {model_col} containing '{model_keyword}'.")

    index_col = find_column(df.columns, [
        "single_index_oriented", "single_index", "oriented_index",
        "index_value", "sivc_index", "index"
    ])
    event_prob_col = find_column(df.columns, [
        "pred_event_prob_5yr", "predicted_event_prob_5yr", "event_probability_5yr",
        "hazard_probability_5yr", "risk_probability_5yr", "event_prob_5yr",
        "pred_event_prob_horizon"
    ])
    survival_prob_col = find_column(df.columns, [
        "pred_survival_prob_5yr", "predicted_survival_prob_5yr", "survival_probability_5yr",
        "survival_prob_5yr", "pred_survival_prob_horizon"
    ])
    id_col = find_column(df.columns, ["patient_row_id", "patient_id", "Patient ID", "case_id", "id", "record_id"])

    if index_col is None:
        print("Skipping index-probability plots: no single-index column was found in the prediction file.")
        print(f"Columns found: {list(df.columns)}")
        return None

    work = pd.DataFrame({"single_index": pd.to_numeric(df[index_col], errors="coerce")})
    if event_prob_col is not None:
        work["event_prob_5yr"] = pd.to_numeric(df[event_prob_col], errors="coerce")
    if survival_prob_col is not None:
        work["survival_prob_5yr"] = pd.to_numeric(df[survival_prob_col], errors="coerce")
    if id_col is not None:
        work["patient_id"] = df[id_col]

    known_col = find_column(df.columns, ["known_5yr", "known5yr", "known_status_5yr", "known_horizon"])
    y5_col = find_column(df.columns, ["y_5yr", "event_5yr", "event_within_5yr", "css_event_5yr", "observed_event_5yr"])
    if known_col is not None:
        work["known_5yr"] = pd.to_numeric(df[known_col], errors="coerce")
    if y5_col is not None:
        work["y_5yr"] = pd.to_numeric(df[y5_col], errors="coerce")

    if "event_prob_5yr" not in work.columns and "survival_prob_5yr" in work.columns:
        work["event_prob_5yr"] = 1.0 - work["survival_prob_5yr"]
    if "survival_prob_5yr" not in work.columns and "event_prob_5yr" in work.columns:
        work["survival_prob_5yr"] = 1.0 - work["event_prob_5yr"]

    if "event_prob_5yr" not in work.columns or "survival_prob_5yr" not in work.columns:
        print("Skipping index-probability plots: prediction file does not contain event/survival probabilities.")
        print("Re-run the updated SEER comparison script that exports pred_event_prob_5yr and pred_survival_prob_5yr.")
        return None

    work = work.dropna(subset=["single_index", "event_prob_5yr", "survival_prob_5yr"]).copy()
    work["event_prob_5yr"] = work["event_prob_5yr"].clip(0.0, 1.0)
    work["survival_prob_5yr"] = work["survival_prob_5yr"].clip(0.0, 1.0)
    if "known_5yr" in work.columns:
        work["known_5yr"] = work["known_5yr"].fillna(0).clip(0, 1)
    if "y_5yr" in work.columns:
        work["y_5yr"] = work["y_5yr"].clip(0, 1)

    if "patient_id" in work.columns and work["patient_id"].duplicated().any():
        agg = {
            "single_index": "mean",
            "event_prob_5yr": "mean",
            "survival_prob_5yr": "mean",
        }
        if "known_5yr" in work.columns:
            agg["known_5yr"] = "max"
        if "y_5yr" in work.columns:
            agg["y_5yr"] = "mean"
        work = work.groupby("patient_id", as_index=False).agg(agg)
        if "y_5yr" in work.columns:
            work["y_5yr"] = (work["y_5yr"] >= 0.5).astype(int)
        print(f"Aggregated repeated out-of-sample predictions to {len(work):,} unique patients for index-probability plots.")

    if len(work) < 20:
        print("Skipping index-probability plots: too few usable rows.")
        return None

    return work



def _make_binned_pred_obs(
    df: pd.DataFrame,
    xcol: str,
    pred_col: str,
    outcome_col: str,
    known_col: str = "known_5yr",
    n_bins: int = 12,
) -> pd.DataFrame:
    """Equal-count binned summaries for predicted and observed 5-year risk.

    This mirrors the figure logic from the older rain-snow paper: one line for the
    mean model-based probability and a second line for the empirical frequency in
    the same bins. The observed curve uses only patients with known 5-year status.
    """
    cols = [xcol, pred_col]
    if outcome_col in df.columns:
        cols.append(outcome_col)
    if known_col in df.columns:
        cols.append(known_col)
    tmp = df[cols].dropna(subset=[xcol, pred_col]).copy()
    if tmp.empty:
        return pd.DataFrame()

    q = min(n_bins, max(8, tmp[xcol].nunique() // 4 if tmp[xcol].nunique() > 20 else tmp[xcol].nunique()))
    q = max(8, min(n_bins, q))
    tmp["bin"] = pd.qcut(tmp[xcol], q=q, duplicates="drop")

    rows = []
    for _, g in tmp.groupby("bin", observed=False):
        if g.empty:
            continue
        x_mean = float(g[xcol].mean())
        pred = pd.to_numeric(g[pred_col], errors="coerce")
        pred_mean = float(pred.mean())
        pred_std = float(pred.std(ddof=1)) if len(pred) > 1 else 0.0
        pred_se = pred_std / max(1.0, float(np.sqrt(len(pred))))
        pred_low = max(0.0, pred_mean - 1.96 * pred_se)
        pred_high = min(1.0, pred_mean + 1.96 * pred_se)

        if outcome_col in g.columns:
            if known_col in g.columns:
                h = g[g[known_col].fillna(0).astype(float) > 0.5].copy()
            else:
                h = g.copy()
            if not h.empty:
                obs = pd.to_numeric(h[outcome_col], errors="coerce")
                obs_n = int(obs.notna().sum())
                obs_mean = float(obs.mean()) if obs_n > 0 else np.nan
                obs_se = float(np.sqrt(max(obs_mean * (1.0 - obs_mean), 0.0) / max(obs_n, 1))) if obs_n > 0 else np.nan
                obs_low = max(0.0, obs_mean - 1.96 * obs_se) if obs_n > 0 else np.nan
                obs_high = min(1.0, obs_mean + 1.96 * obs_se) if obs_n > 0 else np.nan
            else:
                obs_n = 0
                obs_mean = obs_low = obs_high = np.nan
        else:
            obs_n = 0
            obs_mean = obs_low = obs_high = np.nan

        rows.append({
            "x_mean": x_mean,
            "x_min": float(g[xcol].min()),
            "x_max": float(g[xcol].max()),
            "pred_mean": pred_mean,
            "pred_ci_low": pred_low,
            "pred_ci_high": pred_high,
            "pred_n": int(len(pred)),
            "obs_mean": obs_mean,
            "obs_ci_low": obs_low,
            "obs_ci_high": obs_high,
            "obs_n": obs_n,
        })

    out = pd.DataFrame(rows).sort_values("x_mean").reset_index(drop=True)
    return out



def _compute_index_probability_correlations(df: pd.DataFrame, ycol: str) -> pd.DataFrame:
    """Compute simple association summaries between the learned index and probability."""
    tmp = df[["single_index", ycol]].dropna().copy()
    n = int(len(tmp))
    if n < 3:
        return pd.DataFrame([{
            "n": n,
            "pearson_r": np.nan,
            "spearman_r": np.nan,
        }])
    return pd.DataFrame([{
        "n": n,
        "pearson_r": float(tmp["single_index"].corr(tmp[ycol], method="pearson")),
        "spearman_r": float(tmp["single_index"].corr(tmp[ycol], method="spearman")),
    }])



def plot_index_vs_probability(
    df: pd.DataFrame,
    ycol: str,
    ylabel: str,
    file_name: str,
    summary_name: str,
    out_dir: Path,
    dpi: int,
    line_color: str = "#E45756",
    observed_color: str = "#444444",
) -> None:
    """Clean paper-style plot of learned index vs predicted/observed probability.

    This final version intentionally does NOT plot patient-level scatter points.
    With about 193k held-out patients, even a subsample makes the figure look
    noisy and pulls the x-axis toward extreme outliers. The main paper figure
    should communicate the model idea clearly: binned fitted probability and
    observed frequency across the learned prognostic index.
    """
    if ycol == "survival_prob_5yr":
        if "y_5yr" not in df.columns:
            print(f"Skipping {file_name}: no observed 5-year status column found.")
            return
        work = df.copy()
        work["observed_survival_5yr"] = np.where(
            work.get("known_5yr", 0).astype(float) > 0.5,
            1.0 - work["y_5yr"].astype(float),
            np.nan,
        )
        outcome_col = "observed_survival_5yr"
    else:
        if "y_5yr" not in df.columns:
            print(f"Skipping {file_name}: no observed 5-year status column found.")
            return
        work = df.copy()
        work["observed_event_5yr"] = np.where(
            work.get("known_5yr", 0).astype(float) > 0.5,
            work["y_5yr"].astype(float),
            np.nan,
        )
        outcome_col = "observed_event_5yr"

    binned = _make_binned_pred_obs(work, "single_index", ycol, outcome_col, known_col="known_5yr", n_bins=12)
    corr = _compute_index_probability_correlations(work, ycol)

    binned.to_csv(out_dir / summary_name, index=False)
    corr_name = summary_name.replace("_summary.csv", "_correlation_summary.csv")
    if corr_name == summary_name:
        corr_name = file_name + "_correlation_summary.csv"
    corr.to_csv(out_dir / corr_name, index=False)
    print(f"Saved: {out_dir / summary_name}")
    print(f"Saved: {out_dir / corr_name}")

    pearson = float(corr["pearson_r"].iloc[0])
    spearman = float(corr["spearman_r"].iloc[0])
    n = int(corr["n"].iloc[0])

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    x = binned["x_mean"].to_numpy(float)
    pred_mean = binned["pred_mean"].to_numpy(float)
    pred_low = binned["pred_ci_low"].to_numpy(float)
    pred_high = binned["pred_ci_high"].to_numpy(float)
    obs_mean = binned["obs_mean"].to_numpy(float)

    # Predicted mean with a small uncertainty ribbon.
    ax.fill_between(x, pred_low, pred_high, color=line_color, alpha=0.16, linewidth=0, zorder=1)
    ax.plot(
        x, pred_mean,
        color=line_color,
        linewidth=3.4,
        marker="o",
        markersize=7.5,
        label="Mean fitted probability",
        zorder=3,
    )

    # Empirical observed frequency in the same index bins.
    if np.isfinite(obs_mean).any():
        ax.plot(
            x, obs_mean,
            color=observed_color,
            linewidth=3.1,
            linestyle="--",
            marker="s",
            markersize=6.8,
            label="Observed frequency",
            zorder=4,
        )

    # Restrict x-axis to the binned range rather than extreme patient-level outliers.
    finite_x = x[np.isfinite(x)]
    if finite_x.size:
        xpad = 0.06 * max(float(np.nanmax(finite_x) - np.nanmin(finite_x)), 1e-6)
        ax.set_xlim(float(np.nanmin(finite_x) - xpad), float(np.nanmax(finite_x) + xpad))

    # Dynamic y-axis: avoids large empty regions and makes the relationship visible.
    y_values = np.concatenate([
        pred_low[np.isfinite(pred_low)],
        pred_high[np.isfinite(pred_high)],
        obs_mean[np.isfinite(obs_mean)],
    ])
    if y_values.size:
        ymin = max(0.0, float(np.nanmin(y_values) - 0.07))
        ymax = min(1.0, float(np.nanmax(y_values) + 0.07))
        if ymax - ymin < 0.18:
            mid = 0.5 * (ymin + ymax)
            ymin = max(0.0, mid - 0.09)
            ymax = min(1.0, mid + 0.09)
        ax.set_ylim(ymin, ymax)
    else:
        ax.set_ylim(0.0, 1.0)

    # Larger axis text for manuscript readability.
    ax.set_xlabel("Learned prognostic index", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.tick_params(axis="both", labelsize=15)

    finalize_axes(ax, grid_axis="both")

    # Place a vertical legend above the top-right of the axes so it does not
    # cover the fitted/observed curves. Pearson r is included as a third
    # legend line, which keeps the statistic visually tied to the legend.
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker=None, color="none"))
    labels.append(f"Pearson r = {pearson:.3f}")
    legend = ax.legend(
        handles,
        labels,
        frameon=True,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.27),
        fontsize=16,
        ncol=1,
        borderaxespad=0.0,
        handlelength=2.6,
        labelspacing=0.72,
    )
    # Hide the blank handle for the Pearson row while keeping its text aligned.
    for handle in legend.legend_handles[-1:]:
        handle.set_visible(False)

    save_png(fig, out_dir, file_name, dpi=dpi)



def auto_find_alpha_loading_files(seer_dir: Path, project_root: Path, model_keyword: str = "sivc") -> List[Path]:
    """Find exported alpha-loading CSV files from the SEER comparison run."""
    patterns = [
        "*index_loadings.csv",
        "*alpha*loading*.csv",
        "*loadings.csv",
    ]
    candidates: List[Path] = []
    for base in [seer_dir, project_root / "outputs"]:
        if base.exists():
            for pattern in patterns:
                candidates.extend(base.rglob(pattern))

    keep = []
    key = model_keyword.lower()
    for p in candidates:
        name = p.name.lower()
        if key not in name and "varying_coefficient" not in name and "single_index" not in name:
            continue
        if "no_vc" in name or "ablation" in name:
            continue
        keep.append(p)

    # Prefer the selected SEER folder first, then newest files.
    def score(p: Path) -> tuple:
        in_seer = 1 if seer_dir in p.parents or p.parent == seer_dir else 0
        return (in_seer, p.stat().st_mtime)

    out = sorted(set(keep), key=score, reverse=True)
    return out


def plot_alpha_index_loadings(
    loading_files: Sequence[Path],
    out_dir: Path,
    dpi: int,
    file_name: str = "fig3_seer_sivc_alpha_index_loadings",
    summary_name: str = "seer_sivc_alpha_index_loadings_summary.csv",
    max_features: int = 18,
) -> Optional[pd.DataFrame]:
    """Plot the learned alpha direction as interpretable feature loadings.

    Each input CSV is created by the SEER training script and contains columns
    feature and alpha_loading. If several repeats are available, the plot shows
    the mean oriented alpha loading with SD error bars across repeats.
    """
    if not loading_files:
        print("Skipping alpha-loading plot: no *_index_loadings.csv files were found.")
        return None

    parts = []
    for f in loading_files:
        try:
            d = pd.read_csv(f)
        except Exception as exc:
            print(f"Skipping unreadable alpha-loading file {f}: {exc}")
            continue
        feature_col = find_column(d.columns, ["feature", "variable", "covariate", "name"])
        alpha_col = find_column(d.columns, ["alpha_loading", "alpha", "loading", "alpha_hat"])
        if feature_col is None or alpha_col is None:
            print(f"Skipping alpha-loading file with unexpected columns: {f}")
            continue
        tmp = d[[feature_col, alpha_col]].copy()
        tmp.columns = ["feature", "alpha_loading"]
        tmp["alpha_loading"] = pd.to_numeric(tmp["alpha_loading"], errors="coerce")
        tmp["source_file"] = str(f)
        tmp = tmp.dropna(subset=["feature", "alpha_loading"])
        parts.append(tmp)

    if not parts:
        print("Skipping alpha-loading plot: no usable alpha-loading rows.")
        return None

    all_load = pd.concat(parts, ignore_index=True)
    summary = (
        all_load.groupby("feature", as_index=False)
        .agg(
            alpha_mean=("alpha_loading", "mean"),
            alpha_sd=("alpha_loading", "std"),
            n_repeats=("source_file", "nunique"),
        )
    )
    summary["alpha_sd"] = summary["alpha_sd"].fillna(0.0)
    summary["abs_alpha_mean"] = summary["alpha_mean"].abs()
    summary = summary.sort_values("abs_alpha_mean", ascending=False).reset_index(drop=True)
    summary.to_csv(out_dir / summary_name, index=False)
    print(f"Saved: {out_dir / summary_name}")

    plot_df = summary.head(max_features).copy()
    plot_df = plot_df.sort_values("alpha_mean", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_df))
    colors = np.where(plot_df["alpha_mean"].to_numpy() >= 0, "#54A24B", "#E45756")

    fig_height = max(4.8, 0.34 * len(plot_df) + 1.4)
    fig, ax = plt.subplots(figsize=(8.8, fig_height))
    ax.axvline(0.0, color="#555555", linestyle="--", linewidth=1.1)
    ax.barh(
        y,
        plot_df["alpha_mean"],
        xerr=plot_df["alpha_sd"],
        color=colors,
        alpha=0.82,
        capsize=3.5,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature"].tolist())
    ax.set_xlabel("Mean oriented alpha loading")
    ax.set_ylabel("")
    finalize_axes(ax, grid_axis="x")
    save_png(fig, out_dir, file_name, dpi=dpi)
    return summary



def auto_find_coefficient_curve_files(seer_dir: Path, project_root: Path, model_keyword: str = "sivc") -> List[Path]:
    """Find exported coefficient-curve CSV files from the SEER comparison run."""
    patterns = ["*coefficient_curves.csv", "*coef*curve*.csv"]
    candidates: List[Path] = []
    for base in [seer_dir, project_root / "outputs"]:
        if base.exists():
            for pattern in patterns:
                candidates.extend(base.rglob(pattern))

    keep = []
    key = model_keyword.lower()
    for p in candidates:
        name = p.name.lower()
        if key not in name and "varying_coefficient" not in name and "single_index" not in name:
            continue
        if "no_vc" in name or "ablation" in name:
            continue
        keep.append(p)

    def score(p: Path) -> tuple:
        in_seer = 1 if seer_dir in p.parents or p.parent == seer_dir else 0
        return (in_seer, p.stat().st_mtime)

    return sorted(set(keep), key=score, reverse=True)



def plot_coefficient_curves(
    curve_files: Sequence[Path],
    alpha_summary: Optional[pd.DataFrame],
    out_dir: Path,
    dpi: int,
    file_name: str = "fig6_seer_sivc_coefficient_curves",
    summary_name: str = "seer_sivc_coefficient_curves_summary.csv",
    top_k_features: int = 5,
    n_grid: int = 101,
) -> None:
    """Plot smooth coefficient curves against the learned prognostic index.

    We load repeated-split coefficient-curve CSV files, interpolate them onto a
    common grid, and summarize the mean curve with a 10th--90th percentile band.
    """
    if not curve_files:
        print("Skipping coefficient-curve figure: no *_coefficient_curves.csv files were found.")
        return

    selected = ["intercept"]
    if alpha_summary is not None and not alpha_summary.empty:
        top_feats = alpha_summary.sort_values("abs_alpha_mean", ascending=False)["feature"].tolist()
        selected.extend([f for f in top_feats if f not in selected][:top_k_features])

    parts = []
    for f in curve_files:
        try:
            d = pd.read_csv(f)
        except Exception as exc:
            print(f"Skipping unreadable coefficient-curve file {f}: {exc}")
            continue
        idx_col = find_column(d.columns, ["index_grid", "index", "grid", "single_index"])
        coef_col = find_column(d.columns, ["coefficient", "feature", "term", "variable"])
        val_col = find_column(d.columns, ["value", "coef", "beta", "estimate"])
        if idx_col is None or coef_col is None or val_col is None:
            print(f"Skipping coefficient-curve file with unexpected columns: {f}")
            continue
        tmp = d[[idx_col, coef_col, val_col]].copy()
        tmp.columns = ["index_grid", "coefficient", "value"]
        tmp["index_grid"] = pd.to_numeric(tmp["index_grid"], errors="coerce")
        tmp["value"] = pd.to_numeric(tmp["value"], errors="coerce")
        tmp = tmp.dropna(subset=["index_grid", "coefficient", "value"])
        tmp = tmp[tmp["coefficient"].isin(selected)].copy()
        if tmp.empty:
            continue
        tmp["source_file"] = str(f)
        parts.append(tmp)

    if not parts:
        print("Skipping coefficient-curve figure: no usable rows were found.")
        return

    all_curves = pd.concat(parts, ignore_index=True)
    summaries = []
    for coef in [c for c in selected if c in set(all_curves["coefficient"])]:
        subset = all_curves[all_curves["coefficient"] == coef].copy()
        file_groups = []
        mins = []
        maxs = []
        for src, g in subset.groupby("source_file"):
            g = g.sort_values("index_grid")
            x = g["index_grid"].to_numpy(float)
            y = g["value"].to_numpy(float)
            if len(x) < 5:
                continue
            file_groups.append((src, x, y))
            mins.append(np.nanmin(x))
            maxs.append(np.nanmax(x))
        if not file_groups:
            continue
        lo = max(mins)
        hi = min(maxs)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = min(mins)
            hi = max(maxs)
        grid = np.linspace(lo, hi, n_grid)
        mat = []
        for _, x, y in file_groups:
            mat.append(np.interp(grid, x, y, left=np.nan, right=np.nan))
        mat = np.asarray(mat, dtype=float)
        mean = np.nanmean(mat, axis=0)
        p10 = np.nanpercentile(mat, 10, axis=0)
        p90 = np.nanpercentile(mat, 90, axis=0)
        for g, m, l, h in zip(grid, mean, p10, p90):
            summaries.append({"coefficient": coef, "index_grid": g, "mean": m, "p10": l, "p90": h, "n_repeats": mat.shape[0]})

    if not summaries:
        print("Skipping coefficient-curve figure: interpolation/summarization failed.")
        return

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / summary_name, index=False)
    print(f"Saved: {out_dir / summary_name}")

    coefs = [c for c in selected if c in set(summary_df["coefficient"])]
    n_panels = len(coefs)
    if n_panels == 0:
        print("Skipping coefficient-curve figure: no selected coefficients were present.")
        return
    ncols = 2
    nrows = int(math.ceil(n_panels / ncols))

    # Publication layout fix:
    # The coefficient-curve figure is one of the main interpretability figures.
    # The previous canvas was too small, which made subplot titles such as
    # "stage_distant" and "treatment_delay_days" overlap in the manuscript PDF.
    # Use a wider/taller canvas and larger spacing so the figure remains readable
    # when inserted at full text width in LaTeX.
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12.8, max(6.2, 3.55 * nrows)),
        squeeze=False,
    )
    axes = axes.ravel()

    color_map = {
        "intercept": "#333333",
    }
    fallback = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
    fidx = 0
    for ax, coef in zip(axes, coefs):
        g = summary_df[summary_df["coefficient"] == coef].copy().sort_values("index_grid")
        color = color_map.get(coef, fallback[fidx % len(fallback)])
        if coef not in color_map:
            fidx += 1
        x = g["index_grid"].to_numpy(float)
        m = g["mean"].to_numpy(float)
        l = g["p10"].to_numpy(float)
        h = g["p90"].to_numpy(float)
        ax.fill_between(x, l, h, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, m, color=color, linewidth=3.0)
        ax.axhline(0.0, color="#999999", linewidth=0.9, linestyle="--")
        ax.set_title(str(coef), fontsize=15, pad=10)
        ax.tick_params(axis="both", labelsize=13)
        finalize_axes(ax, grid_axis="both")

    for j in range(n_panels, len(axes)):
        axes[j].axis("off")

    for i, ax in enumerate(axes[:n_panels]):
        if i % ncols == 0:
            ax.set_ylabel("Coefficient value", labelpad=8, fontsize=15)
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Learned prognostic index", labelpad=8, fontsize=15)

    fig.subplots_adjust(wspace=0.34, hspace=0.48)
    save_png(fig, out_dir, file_name, dpi=dpi)


def auto_find_prediction_file(seer_dir: Path, project_root: Path) -> Optional[Path]:
    """Try to find a patient-level prediction file for the SEER KM-quartile plot.

    The metric summary files are not enough for Kaplan--Meier curves. We need a
    CSV with patient-level survival time, event indicator, and predicted risk.
    This function searches common filenames in the selected SEER output folder.
    """
    patterns = [
        "*sivc*prediction*.csv",
        "*sivc*prediction*.csv.gz",
        "*sivc*pred*.csv",
        "*sivc*pred*.csv.gz",
        "*test*prediction*.csv",
        "*test*prediction*.csv.gz",
        "*test*pred*.csv",
        "*test*pred*.csv.gz",
        "*prediction*.csv",
        "*prediction*.csv.gz",
        "*pred*.csv",
        "*pred*.csv.gz",
    ]

    candidates = []
    for base in [seer_dir, project_root / "outputs"]:
        if base.exists():
            for pattern in patterns:
                candidates.extend(base.rglob(pattern))

    # Exclude summary files and figure tables.
    keep = []
    for p in candidates:
        name = p.name.lower()
        if "summary" in name or "paper_table" in name or "gain" in name:
            continue
        keep.append(p)

    if not keep:
        return None

    # Prefer files inside the selected SEER directory and files mentioning SIVC.
    def score(p: Path) -> tuple:
        name = p.name.lower()
        in_seer = 1 if seer_dir in p.parents or p.parent == seer_dir else 0
        has_sivc = 1 if "sivc" in name else 0
        has_test = 1 if "test" in name else 0
        return (in_seer, has_sivc, has_test, p.stat().st_mtime)

    return sorted(keep, key=score, reverse=True)[0]


def km_curve(time: np.ndarray, event: np.ndarray, max_time: float = 60.0) -> Tuple[np.ndarray, np.ndarray]:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    valid = np.isfinite(time) & np.isfinite(event)
    time = time[valid]
    event = event[valid]
    if time.size == 0:
        return np.array([0.0, max_time]), np.array([1.0, 1.0])

    event = np.where(time <= max_time, event, 0)
    time = np.minimum(time, max_time)
    event_times = np.sort(np.unique(time[(event == 1) & (time > 0) & (time <= max_time)]))
    xs = [0.0]
    ys = [1.0]
    surv = 1.0
    for t in event_times:
        at_risk = np.sum(time >= t)
        d = np.sum((time == t) & (event == 1))
        if at_risk > 0:
            surv *= (1.0 - d / at_risk)
        xs.append(float(t))
        ys.append(float(surv))
    if xs[-1] < max_time:
        xs.append(float(max_time))
        ys.append(float(surv))
    return np.asarray(xs), np.asarray(ys)


def _prepare_km_prediction_data(
    prediction_file: Optional[Path],
    model_keyword: str = "sivc",
) -> Optional[Tuple[pd.DataFrame, str, str, str]]:
    """Read and standardize the SEER patient-level prediction file."""
    if prediction_file is None:
        print("Skipping SEER KM figures: no patient-level prediction file was found.")
        print("The summary CSV files cannot create KM curves because they do not contain patient survival times and predicted risks.")
        return None
    if not prediction_file.exists():
        print(f"Skipping SEER KM figures: prediction file not found: {prediction_file}")
        return None

    print("Using SEER prediction file for KM curves:", prediction_file)
    df = pd.read_csv(prediction_file)

    # Optional model filtering when one file contains predictions for several models.
    model_col = find_column(df.columns, ["model", "model_label", "method", "estimator"])
    if model_col is not None:
        model_mask = df[model_col].astype(str).str.lower().str.contains(model_keyword.lower(), na=False)
        if model_mask.any():
            df = df[model_mask].copy()
            print(f"Filtered prediction file to rows with {model_col} containing '{model_keyword}'.")

    time_col = find_column(df.columns, [
        "survival_months", "survival months", "time_months", "months", "time",
        "Y", "survival_time", "observed_time", "observed_months"
    ])
    event_col = find_column(df.columns, [
        "css_event", "cancer_specific_event", "event", "delta", "Delta",
        "death_event", "prostate_cancer_death", "status"
    ])
    risk_col = find_column(df.columns, [
        "pred_risk_5yr", "predicted_risk_5yr", "sivc_risk", "sivc_pred_risk",
        "risk_score", "risk", "predicted_risk", "F_60", "risk_5yr",
        "pred_risk_60", "predicted_5yr_risk"
    ])
    id_col = find_column(df.columns, ["patient_row_id", "patient_id", "Patient ID", "case_id", "id", "record_id"])

    if not (time_col and event_col and risk_col):
        print("Skipping SEER KM figures: could not detect required columns.")
        print(f"Columns found: {list(df.columns)}")
        print("Need one survival-time column, one CSS event column, and one predicted-risk column.")
        return None

    keep_cols = [c for c in [id_col, time_col, event_col, risk_col] if c is not None]
    tmp = df[keep_cols].dropna().copy()
    tmp[time_col] = pd.to_numeric(tmp[time_col], errors="coerce")
    tmp[event_col] = pd.to_numeric(tmp[event_col], errors="coerce")
    tmp[risk_col] = pd.to_numeric(tmp[risk_col], errors="coerce")
    tmp = tmp.dropna(subset=[time_col, event_col, risk_col])

    # If patients appear multiple times across repeated splits, average their
    # out-of-sample risk and keep the first observed time/event.
    if id_col is not None and tmp[id_col].duplicated().any():
        tmp = (
            tmp.groupby(id_col, as_index=False)
            .agg({time_col: "first", event_col: "first", risk_col: "mean"})
        )
        print(f"Aggregated repeated out-of-sample predictions to {len(tmp):,} unique patients.")

    if tmp.shape[0] < 20:
        print("Skipping SEER KM figures: too few usable patient-level rows.")
        return None

    return tmp, time_col, event_col, risk_col


def _make_grouped_km_plot(
    tmp: pd.DataFrame,
    time_col: str,
    event_col: str,
    risk_col: str,
    out_dir: Path,
    dpi: int,
    max_months: float,
    mode: str,
    file_name: str,
    summary_name: str,
    ylim: Tuple[float, float] = (0.72, 1.01),
) -> None:
    """Create one SEER KM-style plot using quartiles, tertiles, or Q1-vs-Q4."""
    dat = tmp.copy()

    if mode == "quartile":
        dat["risk_group"] = pd.qcut(
            dat[risk_col],
            4,
            labels=["Q1 (lowest risk)", "Q2", "Q3", "Q4 (highest risk)"],
            duplicates="drop",
        )
        order = ["Q1 (lowest risk)", "Q2", "Q3", "Q4 (highest risk)"]
        colors = {
            "Q1 (lowest risk)": "#4C78A8",
            "Q2": "#F58518",
            "Q3": "#54A24B",
            "Q4 (highest risk)": "#E45756",
        }
    elif mode == "tertile":
        dat["risk_group"] = pd.qcut(
            dat[risk_col],
            3,
            labels=["T1 (lowest risk)", "T2", "T3 (highest risk)"],
            duplicates="drop",
        )
        order = ["T1 (lowest risk)", "T2", "T3 (highest risk)"]
        colors = {
            "T1 (lowest risk)": "#4C78A8",
            "T2": "#72B7B2",
            "T3 (highest risk)": "#E45756",
        }
    elif mode == "q1_vs_q4":
        q = pd.qcut(dat[risk_col], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        keep = q.isin(["Q1", "Q4"])
        dat = dat.loc[keep].copy()
        dat["risk_group"] = q.loc[keep].map({
            "Q1": "Q1 (lowest risk)",
            "Q4": "Q4 (highest risk)",
        })
        order = ["Q1 (lowest risk)", "Q4 (highest risk)"]
        colors = {
            "Q1 (lowest risk)": "#4C78A8",
            "Q4 (highest risk)": "#E45756",
        }
    else:
        raise ValueError(f"Unknown KM grouping mode: {mode}")

    summary_rows = []
    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    for label in order:
        g = dat[dat["risk_group"].astype(str) == label].copy()
        if g.empty:
            continue

        x, y = km_curve(g[time_col].to_numpy(), g[event_col].to_numpy(), max_time=max_months)
        ax.step(x, y, where="post", linewidth=3.0, label=label, color=colors[label])

        # Approximate survival at max_months from the last point.
        surv_at_end = float(y[-1]) if len(y) else float("nan")
        summary_rows.append({
            "group": label,
            "n": int(len(g)),
            "css_events": int(pd.to_numeric(g[event_col], errors="coerce").fillna(0).sum()),
            "median_months": float(pd.to_numeric(g[time_col], errors="coerce").median()),
            "mean_predicted_risk_score": float(pd.to_numeric(g[risk_col], errors="coerce").mean()),
            "median_predicted_risk_score": float(pd.to_numeric(g[risk_col], errors="coerce").median()),
            "km_survival_at_60_months": surv_at_end,
        })

    pd.DataFrame(summary_rows).to_csv(out_dir / summary_name, index=False)
    print(f"Saved: {out_dir / summary_name}")

    ax.set_xlabel("Months since diagnosis", fontsize=18)
    ax.set_ylabel("Prostate-cancer-specific survival probability", fontsize=18)
    ax.tick_params(axis="both", labelsize=15)
    ax.set_xlim(0, max_months)
    ax.set_ylim(*ylim)
    finalize_axes(ax, grid_axis="both")
    ax.legend(frameon=True, loc="lower left", fontsize=15)
    save_png(fig, out_dir, file_name, dpi=dpi)


def plot_km_quartiles(
    prediction_file: Optional[Path],
    out_dir: Path,
    dpi: int,
    max_months: float = 60.0,
    model_keyword: str = "sivc",
) -> bool:
    """Create SEER CSS KM-style figures from predicted SIVC risk.

    Outputs:
      - fig8a_seer_css_km_q1_vs_q4.png     (recommended main-paper figure)
      - fig8b_seer_css_km_quartiles.png    (supplement)
      - fig8c_seer_css_km_tertiles.png     (optional supplement)
      - fig8_seer_css_km_quartiles_sivc.png (legacy filename, same as full quartiles)
    """
    prepared = _prepare_km_prediction_data(prediction_file, model_keyword=model_keyword)
    if prepared is None:
        return False

    tmp, time_col, event_col, risk_col = prepared

    # Main-paper candidate: clean high-vs-low risk separation.
    _make_grouped_km_plot(
        tmp=tmp,
        time_col=time_col,
        event_col=event_col,
        risk_col=risk_col,
        out_dir=out_dir,
        dpi=dpi,
        max_months=max_months,
        mode="q1_vs_q4",
        file_name="fig8a_seer_css_km_q1_vs_q4",
        summary_name="seer_sivc_km_q1_vs_q4_summary.csv",
        ylim=(0.72, 1.01),
    )

    # Supplement: full quartile stratification.
    _make_grouped_km_plot(
        tmp=tmp,
        time_col=time_col,
        event_col=event_col,
        risk_col=risk_col,
        out_dir=out_dir,
        dpi=dpi,
        max_months=max_months,
        mode="quartile",
        file_name="fig8b_seer_css_km_quartiles",
        summary_name="seer_sivc_km_quartile_summary.csv",
        ylim=(0.72, 1.01),
    )

    # Legacy filename used by earlier draft/scripts.
    _make_grouped_km_plot(
        tmp=tmp,
        time_col=time_col,
        event_col=event_col,
        risk_col=risk_col,
        out_dir=out_dir,
        dpi=dpi,
        max_months=max_months,
        mode="quartile",
        file_name="fig8_seer_css_km_quartiles_sivc",
        summary_name="seer_sivc_km_quartile_summary_legacy.csv",
        ylim=(0.72, 1.01),
    )

    # Optional: tertile stratification, often cleaner than quartiles.
    _make_grouped_km_plot(
        tmp=tmp,
        time_col=time_col,
        event_col=event_col,
        risk_col=risk_col,
        out_dir=out_dir,
        dpi=dpi,
        max_months=max_months,
        mode="tertile",
        file_name="fig8c_seer_css_km_tertiles",
        summary_name="seer_sivc_km_tertile_summary.csv",
        ylim=(0.72, 1.01),
    )

    return True



# -----------------------------
# Main
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Create pretty PNG-only figures for the SEER SIVC survival paper.")
    parser.add_argument("--project-root", type=str, default=".", help=r"Project root, e.g. D:\Prostate Cancer")
    parser.add_argument("--seer-dir", type=str, default=None, help="Optional specific SEER output folder.")
    parser.add_argument("--simulation-dir", type=str, default=None, help="Optional specific simulation output folder.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output figure/table directory. Default: figures/sivc_paper_figures_png_pretty")
    parser.add_argument("--prediction-file", type=str, default=None, help="Optional patient-level prediction CSV used for additional SIVC probability-vs-index plots.")
    parser.add_argument("--km-model-keyword", type=str, default="sivc", help="Model keyword used when filtering a multi-model prediction file for the additional index-probability plots.")
    parser.add_argument("--no-auto-prediction-search", action="store_true", help="Do not automatically search the SEER output folder for prediction files.")
    parser.add_argument("--include-si", action="store_true", help="Include SI/no-VC ablation. Default excludes it.")
    parser.add_argument("--min-sim-repeats", type=int, default=20, help="Minimum repeats for auto-loaded simulation folders.")
    parser.add_argument("--min-seer-repeats", type=int, default=2, help="Minimum SEER repeats when auto-selecting a SEER output folder. Use 2 or more to avoid quick one-repeat test runs.")
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI.")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    outputs_dir = project_root / "outputs"
    out_dir = ensure_dir(Path(args.out_dir).resolve() if args.out_dir else project_root / "figures" / "sivc_paper_figures_png_pretty")

    print("Project root:", project_root)
    print("Output directory:", out_dir)

    if args.seer_dir:
        seer_dir = Path(args.seer_dir).resolve()
    else:
        seer_dir = maybe_latest_repeated_seer_dir(outputs_dir, min_repeats=args.min_seer_repeats)
        if seer_dir is None:
            print("No repeated SEER folder found; falling back to latest SEER folder.")
            seer_dir = maybe_latest_dir(outputs_dir, "seer_sivc_paper_comparison_*", "seer_sivc_summary_all.csv")
    if seer_dir is None:
        raise FileNotFoundError("Could not find a SEER output folder with seer_sivc_summary_all.csv")
    print("Using SEER results:", seer_dir)

    seer_all, seer_by = load_seer_results(seer_dir, include_si=args.include_si)

    seer_table = seer_by[[
        "model_label", "n_patients_total", "n_repeats",
        "auc_mean", "auc_sd", "auc_mean_ci_low", "auc_mean_ci_high",
        "cindex_mean", "cindex_sd", "cindex_mean_ci_low", "cindex_mean_ci_high",
    ]].copy().rename(columns={
        "model_label": "Model",
        "n_patients_total": "N",
        "n_repeats": "Repeats",
        "auc_mean": "AUC_mean",
        "auc_sd": "AUC_SD",
        "auc_mean_ci_low": "AUC_CI_low",
        "auc_mean_ci_high": "AUC_CI_high",
        "cindex_mean": "C_index_mean",
        "cindex_sd": "C_index_SD",
        "cindex_mean_ci_low": "C_index_CI_low",
        "cindex_mean_ci_high": "C_index_CI_high",
    })
    seer_table.to_csv(out_dir / "seer_real_data_paper_table.csv", index=False)
    write_latex_table(seer_table.round(4), out_dir / "seer_real_data_paper_table.tex",
                      caption="Repeated-split SEER 5-year prostate-cancer-specific survival performance.",
                      label="tab:seer_repeated_performance")

    # Restore the older pretty boxplots for the SEER real-data comparison.
    # We intentionally skip the dot/CI summary panels and paired-gain plots.
    plot_repeated_boxstrip(seer_all, "auc_known_5yr", "5-year CSS AUC", "fig1_seer_auc_boxplot", out_dir, args.dpi)
    plot_repeated_boxstrip(seer_all, "approx_harrell_c", "Approximate C-index", "fig2_seer_cindex_boxplot", out_dir, args.dpi)

    # Optional additional figure(s): oriented single index vs predicted event/survival probability.
    pred_file = None
    if args.prediction_file:
        pred_file = Path(args.prediction_file).resolve()
    elif not args.no_auto_prediction_search:
        pred_file = auto_find_prediction_file(seer_dir, project_root)

    # Alpha-index loadings: this explains which variables build the learned index alpha^T z.
    alpha_files = auto_find_alpha_loading_files(seer_dir, project_root, model_keyword=args.km_model_keyword)
    alpha_summary = plot_alpha_index_loadings(alpha_files, out_dir=out_dir, dpi=args.dpi)

    curve_files = auto_find_coefficient_curve_files(seer_dir, project_root, model_keyword=args.km_model_keyword)
    plot_coefficient_curves(curve_files, alpha_summary=alpha_summary, out_dir=out_dir, dpi=args.dpi)

    idx_prob_df = prepare_index_probability_data(pred_file, model_keyword=args.km_model_keyword)
    if idx_prob_df is not None:
        # Main requested relationship: learned alpha index vs survival probability.
        plot_index_vs_probability(
            idx_prob_df,
            ycol="survival_prob_5yr",
            ylabel="5-year prostate-cancer-specific survival probability",
            file_name="fig4_seer_sivc_index_vs_survival_probability",
            summary_name="seer_sivc_index_vs_survival_probability_summary.csv",
            out_dir=out_dir,
            dpi=args.dpi,
            line_color="#54A24B",
            observed_color="#444444",
        )
        # Companion plot: same learned index vs event/hazard probability.
        plot_index_vs_probability(
            idx_prob_df,
            ycol="event_prob_5yr",
            ylabel="5-year prostate-cancer death probability",
            file_name="fig5_seer_sivc_index_vs_event_probability",
            summary_name="seer_sivc_index_vs_event_probability_summary.csv",
            out_dir=out_dir,
            dpi=args.dpi,
            line_color="#E45756",
            observed_color="#444444",
        )

    # KM/survival-curve figures remain intentionally omitted from this final figure set.

    sim_dir = Path(args.simulation_dir).resolve() if args.simulation_dir else None
    sim_all, sim_by, used_sim_dirs = load_simulation_results(
        outputs_dir=outputs_dir,
        sim_dir=sim_dir,
        include_si=args.include_si,
        min_repeats=args.min_sim_repeats,
    )
    print("Using simulation folders:")
    for d in used_sim_dirs:
        print("  ", d)

    sim_table = sim_by[[
        "scenario_label", "n_total", "model_label", "n_repeats",
        "auc_mean", "auc_sd", "auc_mean_ci_low", "auc_mean_ci_high",
        "cindex_mean", "cindex_sd", "cindex_mean_ci_low", "cindex_mean_ci_high",
    ]].copy().rename(columns={
        "scenario_label": "Scenario",
        "n_total": "N",
        "model_label": "Model",
        "n_repeats": "Repeats",
        "auc_mean": "AUC_mean",
        "auc_sd": "AUC_SD",
        "auc_mean_ci_low": "AUC_CI_low",
        "auc_mean_ci_high": "AUC_CI_high",
        "cindex_mean": "C_index_mean",
        "cindex_sd": "C_index_SD",
        "cindex_mean_ci_low": "C_index_CI_low",
        "cindex_mean_ci_high": "C_index_CI_high",
    })
    sim_table.to_csv(out_dir / "simulation_paper_table.csv", index=False)
    write_latex_table(sim_table.round(4), out_dir / "simulation_paper_table.tex",
                      caption="Simulation performance under complex nonlinear and near-linear data-generating mechanisms.",
                      label="tab:simulation_performance")

    for sc in ["Complex nonlinear", "Near-linear"]:
        safe = re.sub(r"[^A-Za-z0-9]+", "_", sc.lower()).strip("_")
        plot_sim_by_n(sim_by, sc, "auc", "Test AUC", f"fig9_sim_auc_by_n_{safe}", out_dir, args.dpi)
        plot_sim_by_n(sim_by, sc, "cindex", "Approximate C-index", f"fig10_sim_cindex_by_n_{safe}", out_dir, args.dpi)

    plot_sim_grouped_at_max_n(sim_by, "auc", "Test AUC", "fig11_sim_auc_by_scenario", out_dir, args.dpi)
    plot_sim_grouped_at_max_n(sim_by, "cindex", "Approximate C-index", "fig12_sim_cindex_by_scenario", out_dir, args.dpi)

    sim_gain = compute_sim_gains(sim_by)
    if not sim_gain.empty:
        sim_gain.to_csv(out_dir / "simulation_sivc_gains.csv", index=False)
        plot_sim_gain(sim_gain, "auc_gain", "AUC gain of Neural SIVC", "fig13_sim_auc_sivc_gain", out_dir, args.dpi)
        plot_sim_gain(sim_gain, "cindex_gain", "C-index gain of Neural SIVC", "fig14_sim_cindex_sivc_gain", out_dir, args.dpi)

    readme = out_dir / "README_created_figures.txt"
    readme.write_text(
        "Pretty PNG-only figures created for the SEER SIVC survival paper.\n\n"
        f"SEER source folder: {seer_dir}\n"
        f"Simulation source folders:\n" + "".join(f"  - {d}\n" for d in used_sim_dirs) +
        "\nNo plot titles were added because captions will be used in the paper.\n"
        "The SEER real-data comparison uses the older pretty repeated-split box plots, adds an alpha-loading figure, adds a paper-style binned learned-index probability figure with predicted and observed curves, and adds a coefficient-curves figure.\n"
        "Simulation figures are also included in this same output folder.\n"
        "Dot/CI summary panels and paired-gain panels were intentionally omitted.\n"
        "Time-based outputs were intentionally omitted because they do not support the main performance story.\n"
        "KM/survival-curve figures were intentionally skipped for the final paper figure set.\n",
        encoding="utf-8",
    )
    print(f"Saved: {readme}")
    print("\nDone. All figures were saved as PNG only.")


if __name__ == "__main__":
    main()
