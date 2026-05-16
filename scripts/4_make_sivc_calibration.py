#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Create 5-year calibration table and plot for the SEER SIVC survival paper.

This script reads the SIVC patient-level prediction file, keeps patients with known
5-year outcome status, bins them by predicted 5-year prostate-cancer death probability,
and compares mean predicted risk with observed 5-year event frequency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "font.size": 16,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "savefig.facecolor": "white",
})


def find_column(columns, candidates):
    lower_map = {str(c).lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def find_prediction_file(seer_dir: Path) -> Path:
    patterns = [
        "*single_index_varying_coefficient_hazard_test_predictions.csv.gz",
        "*sivc*test_predictions.csv.gz",
        "*test_predictions.csv.gz",
    ]
    found = []
    for pat in patterns:
        found.extend(seer_dir.glob(pat))
    found = sorted(set(found), key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        raise FileNotFoundError(f"No prediction file found in {seer_dir}")
    return found[0]


def load_prediction_data(prediction_file: Path) -> pd.DataFrame:
    print(f"Reading prediction file: {prediction_file}")
    df = pd.read_csv(prediction_file)

    pred_col = find_column(df.columns, [
        "pred_event_prob_5yr",
        "predicted_event_prob_5yr",
        "event_probability_5yr",
        "risk_probability_5yr",
        "event_prob_5yr",
        "pred_event_prob_horizon",
    ])

    surv_col = find_column(df.columns, [
        "pred_survival_prob_5yr",
        "predicted_survival_prob_5yr",
        "survival_probability_5yr",
        "survival_prob_5yr",
        "pred_survival_prob_horizon",
    ])

    known_col = find_column(df.columns, [
        "known_5yr",
        "known5yr",
        "known_status_5yr",
        "known_horizon",
    ])

    y_col = find_column(df.columns, [
        "y_5yr",
        "event_5yr",
        "event_within_5yr",
        "css_event_5yr",
        "observed_event_5yr",
    ])

    id_col = find_column(df.columns, [
        "patient_row_id",
        "patient_id",
        "Patient ID",
        "case_id",
        "id",
        "record_id",
    ])

    if pred_col is None and surv_col is None:
        raise ValueError(f"No predicted event/survival probability column found. Columns: {list(df.columns)}")
    if known_col is None:
        raise ValueError(f"No known 5-year status column found. Columns: {list(df.columns)}")
    if y_col is None:
        raise ValueError(f"No observed 5-year event column found. Columns: {list(df.columns)}")

    out = pd.DataFrame()
    if id_col is not None:
        out["patient_id"] = df[id_col]

    if pred_col is not None:
        out["pred_event_prob_5yr"] = pd.to_numeric(df[pred_col], errors="coerce")
    else:
        out["pred_event_prob_5yr"] = 1.0 - pd.to_numeric(df[surv_col], errors="coerce")

    out["known_5yr"] = pd.to_numeric(df[known_col], errors="coerce")
    out["y_5yr"] = pd.to_numeric(df[y_col], errors="coerce")

    out = out.dropna(subset=["pred_event_prob_5yr", "known_5yr", "y_5yr"]).copy()
    out["pred_event_prob_5yr"] = out["pred_event_prob_5yr"].clip(0.0, 1.0)
    out["known_5yr"] = (out["known_5yr"] > 0.5).astype(int)
    out["y_5yr"] = (out["y_5yr"] > 0.5).astype(int)

    if "patient_id" in out.columns and out["patient_id"].duplicated().any():
        out = (
            out.groupby("patient_id", as_index=False)
            .agg({
                "pred_event_prob_5yr": "mean",
                "known_5yr": "max",
                "y_5yr": "max",
            })
        )

    out = out[out["known_5yr"] == 1].copy()
    if len(out) < 20:
        raise ValueError("Too few known-status patients for calibration.")

    print(f"Known 5-year patients used for calibration: {len(out):,}")
    print(f"Observed 5-year event rate: {out['y_5yr'].mean():.4f}")
    print(f"Mean predicted 5-year event risk: {out['pred_event_prob_5yr'].mean():.4f}")

    return out


def make_calibration_table(df: pd.DataFrame, n_bins: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["risk_decile"] = pd.qcut(
        work["pred_event_prob_5yr"],
        q=n_bins,
        labels=[f"D{i}" for i in range(1, n_bins + 1)],
        duplicates="drop",
    )

    tab = (
        work.groupby("risk_decile", observed=True)
        .agg(
            n=("y_5yr", "size"),
            predicted_mean=("pred_event_prob_5yr", "mean"),
            predicted_min=("pred_event_prob_5yr", "min"),
            predicted_max=("pred_event_prob_5yr", "max"),
            observed_event_rate=("y_5yr", "mean"),
            observed_events=("y_5yr", "sum"),
        )
        .reset_index()
    )

    tab["observed_se"] = np.sqrt(
        tab["observed_event_rate"] * (1.0 - tab["observed_event_rate"]) / tab["n"].clip(lower=1)
    )
    tab["observed_ci_low"] = (tab["observed_event_rate"] - 1.96 * tab["observed_se"]).clip(lower=0.0)
    tab["observed_ci_high"] = (tab["observed_event_rate"] + 1.96 * tab["observed_se"]).clip(upper=1.0)
    tab["calibration_error"] = tab["observed_event_rate"] - tab["predicted_mean"]

    brier = float(np.mean((work["pred_event_prob_5yr"] - work["y_5yr"]) ** 2))
    ece = float(np.average(np.abs(tab["calibration_error"]), weights=tab["n"]))
    mean_pred = float(work["pred_event_prob_5yr"].mean())
    mean_obs = float(work["y_5yr"].mean())
    calibration_in_large = mean_pred - mean_obs

    summary = pd.DataFrame([{
        "n_known_5yr": int(len(work)),
        "observed_event_rate": mean_obs,
        "mean_predicted_event_risk": mean_pred,
        "calibration_in_large_pred_minus_obs": calibration_in_large,
        "brier_score": brier,
        "expected_calibration_error_decile_weighted": ece,
        "n_bins": int(tab.shape[0]),
    }])

    return tab, summary


def plot_calibration(tab: pd.DataFrame, summary: pd.DataFrame, out_png: Path, dpi: int = 300) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 6.2))

    x = tab["predicted_mean"].to_numpy(float)
    y = tab["observed_event_rate"].to_numpy(float)
    ylow = tab["observed_ci_low"].to_numpy(float)
    yhigh = tab["observed_ci_high"].to_numpy(float)

    lim_max = max(float(np.nanmax(x)), float(np.nanmax(yhigh)), 0.01)
    lim_max = min(1.0, lim_max * 1.15)

    ax.plot([0, lim_max], [0, lim_max], linestyle="--", linewidth=1.6, color="#666666", label="Perfect calibration")
    ax.errorbar(
        x, y,
        yerr=[y - ylow, yhigh - y],
        fmt="o-",
        linewidth=2.6,
        markersize=7.5,
        capsize=4,
        color="#4C78A8",
        label="Observed by predicted-risk decile",
    )

    brier = float(summary["brier_score"].iloc[0])
    ece = float(summary["expected_calibration_error_decile_weighted"].iloc[0])
    ax.text(
        0.04 * lim_max,
        0.92 * lim_max,
        f"Brier = {brier:.4f}\nECE = {ece:.4f}",
        fontsize=14,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.95),
    )

    ax.set_xlabel("Mean predicted 5-year prostate-cancer death risk")
    ax.set_ylabel("Observed 5-year prostate-cancer death frequency")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.grid(True, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seer-dir", required=True, help="SEER output folder containing SIVC prediction file.")
    parser.add_argument("--prediction-file", default="", help="Optional explicit prediction CSV/CSV.GZ file.")
    parser.add_argument("--out-dir", required=True, help="Output folder for calibration files.")
    parser.add_argument("--prefix", default="primary", help="File prefix.")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    seer_dir = Path(args.seer_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prediction_file = Path(args.prediction_file) if args.prediction_file else find_prediction_file(seer_dir)
    df = load_prediction_data(prediction_file)
    tab, summary = make_calibration_table(df, n_bins=10)

    table_csv = out_dir / f"{args.prefix}_sivc_5yr_calibration_deciles.csv"
    summary_csv = out_dir / f"{args.prefix}_sivc_5yr_calibration_summary.csv"
    fig_png = out_dir / f"{args.prefix}_fig_calibration_5yr_sivc.png"

    tab.to_csv(table_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    plot_calibration(tab, summary, fig_png, dpi=args.dpi)

    print(f"Saved: {table_csv}")
    print(f"Saved: {summary_csv}")
    print("Calibration summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
