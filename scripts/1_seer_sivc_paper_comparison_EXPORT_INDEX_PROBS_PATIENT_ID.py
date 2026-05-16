"""
SEER SIVC paper comparison script.

This script is intended for the new SEER-only paper.
It fits a true single-index varying-coefficient hazard model for 5-year
prostate-cancer-specific survival (CSS), and compares it against classical/sensible
baselines for the new SEER-only paper: Cox PH ridge, classical linear discrete-time
hazard, and an optional single-index no-VC ablation:

    logit(lambda_ij) = a_j + beta0(I_i) + sum_k beta_k(I_i) X_ik,
    I_i = alpha^T Z_i,  ||alpha||_2 = 1.

The coefficient functions beta_k(.) are represented by a small neural network
of the learned one-dimensional index. Training is end-to-end by discrete-time
survival negative log-likelihood on patient-level mini-batches.

Default input:
    D:/Prostate Cancer/data/seer_prostate/seer_prostate_case_listing_with_headers.csv

Example quick test:
    python .\scripts\13_seer_sivc_paper_comparison.py --max-patients 50000 --n-repeats 1 --epochs 50 --patience 8

Example main run:
    python .\scripts\13_seer_sivc_paper_comparison.py --n-repeats 5 --epochs 50 --patience 8 --models cox,linear,si,sivc
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyTorch is required for this model. Install it with:\n"
        "  python -m pip install torch\n"
        "Then rerun this script."
    ) from exc


# -----------------------------
# SEER cleaning utilities
# -----------------------------

BLANK_VALUES = {
    "",
    "Blank(s)",
    "Unknown",
    "Unknown/unstaged",
    "Unable to calculate",
    "Not documented; not assessed; unknown",
    "Not documented; Not assessed or unknown if assessed",
    "Test ordered, results not in chart",
    "No needle core biopsy/TURP performed",
    "No prostatectomy done",
    "No prostatectomy/autopsy performed",
}


def clean_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def is_blank(x) -> bool:
    return clean_str(x) in BLANK_VALUES


def age_midpoint(x: str) -> float:
    s = clean_str(x)
    if not s:
        return np.nan
    if "90+" in s:
        return 92.5
    nums = re.findall(r"\d+", s)
    if len(nums) >= 2:
        return (float(nums[0]) + float(nums[1])) / 2.0
    if len(nums) == 1:
        return float(nums[0])
    return np.nan


def first_number(x: str) -> float:
    s = clean_str(x)
    if is_blank(s):
        return np.nan
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if m:
        return float(m.group(0))
    return np.nan


def gleason_number(*vals: str) -> float:
    nums = []
    for v in vals:
        s = clean_str(v)
        if is_blank(s):
            continue
        m = re.search(r"Gleason score\s*(\d+)", s, flags=re.IGNORECASE)
        if m:
            nums.append(float(m.group(1)))
            continue
        # Fallback: extract a plausible Gleason number 6-10.
        all_nums = [int(z) for z in re.findall(r"\d+", s)]
        nums.extend([float(z) for z in all_nums if 6 <= z <= 10])
    if not nums:
        return np.nan
    # Use the more severe available score if both clinical and pathological are present.
    return float(np.nanmax(nums))


def grade_number(*vals: str) -> float:
    for v in vals:
        s = clean_str(v)
        if is_blank(s):
            continue
        sl = s.lower()
        if "well" in sl and "differentiated" in sl:
            return 1.0
        if "moderately" in sl:
            return 2.0
        if "poorly" in sl:
            return 3.0
        if "undifferentiated" in sl:
            return 4.0
        # 2018 site-specific grade category.
        m = re.search(r"category\s*\(?([1-5])\)?", sl)
        if m:
            return float(m.group(1))
        m2 = re.search(r"\b([1-5])\b", sl)
        if m2:
            return float(m2.group(1))
    return np.nan


def surgery_any(s98: str, s23: str) -> float:
    s = clean_str(s23) if not is_blank(s23) else clean_str(s98)
    if is_blank(s):
        return 0.0
    # SEER surgery code 00 means no surgery. Codes like 50 indicate surgery.
    if s == "00" or s.startswith("00"):
        return 0.0
    if "no prostatectomy" in s.lower() or "not documented" in s.lower():
        return 0.0
    return 1.0


def radiation_any(x: str) -> float:
    s = clean_str(x)
    if is_blank(s):
        return 0.0
    if s.lower() in {"none/unknown", "no radiation and/or cancer-directed surgery"}:
        return 0.0
    if "none" in s.lower() and "unknown" in s.lower():
        return 0.0
    return 1.0


def chemo_yes(x: str) -> float:
    s = clean_str(x).lower()
    return 1.0 if "yes" in s else 0.0


def treatment_delay_number(x: str) -> float:
    s = clean_str(x)
    if is_blank(s):
        return np.nan
    # Keep numeric day codes; 000 is valid.
    m = re.search(r"\d+", s)
    return float(m.group(0)) if m else np.nan


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact, interpretable clinical feature table for SIVC modeling."""
    out = pd.DataFrame(index=df.index)

    out["age_mid"] = df["Age recode with <1 year olds and 90+"].map(age_midpoint)
    out["diagnosis_year"] = pd.to_numeric(df["Year of diagnosis"], errors="coerce")

    psa_2010 = df["PSA Lab Value Recode (2010+)"].map(first_number)
    psa_2018 = df["PSA (Prostatic Specific Antigen) Lab Value (2018+)"].map(first_number)
    out["psa"] = psa_2018.where(psa_2018.notna(), psa_2010)
    out["log1p_psa"] = np.log1p(out["psa"].clip(lower=0, upper=200))

    out["gleason"] = [
        gleason_number(c, p)
        for c, p in zip(
            df["Gleason Score Clinical Recode (2010+)"],
            df["Gleason Score Pathological Recode (2010+)"],
        )
    ]

    out["grade_num"] = [
        grade_number(a, b, c, d)
        for a, b, c, d in zip(
            df["Grade Recode (thru 2017)"],
            df["Grade Clinical (2018+)"],
            df["Grade Pathological (2018+)"],
            df["Derived Summary Grade 2018 (2018+)"],
        )
    ]

    # Summary stage was available mainly before 2018 in the current export.
    stage = df["Summary stage 2000 (1998-2017)"].map(clean_str)
    out["stage_localized"] = (stage == "Localized").astype(float)
    out["stage_regional"] = (stage == "Regional").astype(float)
    out["stage_distant"] = (stage == "Distant").astype(float)
    out["stage_unknown"] = (~stage.isin(["Localized", "Regional", "Distant"])).astype(float)

    race = df["Race recode (W, B, AI, API)"].map(clean_str)
    origin = df["Race and origin recode (NHW, NHB, NHAIAN, NHAPI, Hispanic)"].map(clean_str)
    out["race_black"] = race.str.contains("Black", case=False, na=False).astype(float)
    out["race_api"] = race.str.contains("Asian|Pacific", case=False, na=False).astype(float)
    out["race_ai"] = race.str.contains("American Indian|Alaska", case=False, na=False).astype(float)
    out["hispanic"] = origin.str.contains("Hispanic", case=False, na=False).astype(float)

    out["surgery_any"] = [
        surgery_any(a, b)
        for a, b in zip(
            df["RX Summ--Surg Prim Site (1998-2022)"],
            df["RX Summ--Surg Prim Site 2023 (2023+)"],
        )
    ]
    out["radiation_any"] = df["Radiation recode"].map(radiation_any)
    out["chemo_yes"] = df["Chemotherapy recode (yes, no/unk)"].map(chemo_yes)
    out["treatment_delay_days"] = df["Time from diagnosis to treatment in days recode"].map(treatment_delay_number)

    # Ensure all columns are numeric.
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


FEATURE_NAMES = [
    "age_mid",
    "diagnosis_year",
    "log1p_psa",
    "gleason",
    "grade_num",
    "stage_localized",
    "stage_regional",
    "stage_distant",
    "stage_unknown",
    "race_black",
    "race_api",
    "race_ai",
    "hispanic",
    "surgery_any",
    "radiation_any",
    "chemo_yes",
    "treatment_delay_days",
]

# Treatment-related variables used for sensitivity analysis.
# These are observational SEER treatment/timing fields, not causal treatment effects.
TREATMENT_FEATURE_NAMES = [
    "surgery_any",
    "radiation_any",
    "chemo_yes",
    "treatment_delay_days",
]


@dataclass
class ScalingParams:
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def fit_scale(X: pd.DataFrame) -> Tuple[np.ndarray, ScalingParams]:
    arr = X[FEATURE_NAMES].to_numpy(dtype=np.float32)
    med = np.nanmedian(arr, axis=0)
    # If an all-missing column appears, use zero median.
    med = np.where(np.isfinite(med), med, 0.0)
    arr = np.where(np.isfinite(arr), arr, med)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    scaled = (arr - mean) / std
    return scaled.astype(np.float32), ScalingParams(med.astype(np.float32), mean.astype(np.float32), std.astype(np.float32))


def apply_scale(X: pd.DataFrame, params: ScalingParams) -> np.ndarray:
    arr = X[FEATURE_NAMES].to_numpy(dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, params.median)
    scaled = (arr - params.mean) / params.std
    return scaled.astype(np.float32)


# -----------------------------
# Survival utilities
# -----------------------------


def make_survival_arrays(
    df: pd.DataFrame,
    endpoint: str = "css",
    horizon_months: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    time_months = pd.to_numeric(df["Survival months"], errors="coerce").to_numpy(dtype=float)

    if endpoint != "css":
        raise ValueError("This new-paper script currently focuses on CSS only. Use endpoint='css'.")

    event_raw = df["SEER cause-specific death classification"].eq(
        "Dead (attributable to this cancer dx)"
    ).to_numpy(dtype=bool)

    valid = np.isfinite(time_months) & (time_months > 0)
    event_5yr = event_raw & (time_months <= horizon_months) & valid
    capped_time = np.minimum(time_months, horizon_months)

    # Known binary 5-year status: event by 5 years OR observed event-free to at least 5 years.
    known_5yr = valid & (event_5yr | (time_months >= horizon_months))
    y_5yr = event_5yr.astype(int)

    return capped_time.astype(np.float32), event_5yr.astype(np.int64), known_5yr, y_5yr


def last_interval_index(times: np.ndarray, interval_months: int, n_intervals: int) -> np.ndarray:
    idx = np.ceil(times / interval_months).astype(int) - 1
    return np.clip(idx, 0, n_intervals - 1).astype(np.int64)


def initial_time_logits(
    times: np.ndarray,
    events: np.ndarray,
    interval_months: int,
    n_intervals: int,
    smoothing: float = 0.5,
) -> np.ndarray:
    """Empirical baseline logit hazards used to initialize time effects.

    Rare cancer-specific events make zero initialization unstable: early epochs can
    spend most updates learning only the low baseline event rate. Initializing the
    interval intercepts from the training data lets the model focus immediately on
    patient-level risk ranking.
    """
    last = last_interval_index(times, interval_months, n_intervals)
    logits = []
    for j in range(n_intervals):
        at_risk = np.sum(last >= j)
        ev = np.sum((last == j) & (events == 1))
        p = (ev + smoothing) / (at_risk + 2 * smoothing)
        p = float(np.clip(p, 1e-5, 1 - 1e-5))
        logits.append(np.log(p / (1 - p)))
    return np.asarray(logits, dtype=np.float32)


def approximate_harrell_c(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    n_pairs: int = 300_000,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    n = len(times)
    if n < 2:
        return float("nan")

    concord = 0.0
    comparable = 0
    batch = min(max(n_pairs * 3, 100_000), 2_000_000)
    # Oversample random pairs until enough comparable pairs are obtained or attempts exhausted.
    attempts = 0
    while comparable < n_pairs and attempts < 10:
        i = rng.integers(0, n, size=batch)
        j = rng.integers(0, n, size=batch)
        keep = i != j
        i, j = i[keep], j[keep]

        # i fails before j, or j fails before i.
        comp_i = (events[i] == 1) & (times[i] < times[j])
        comp_j = (events[j] == 1) & (times[j] < times[i])
        comp = comp_i | comp_j
        if not np.any(comp):
            attempts += 1
            continue

        ii, jj = i[comp], j[comp]
        direction = np.where(comp_i[comp], 1, -1)  # +1 means i should have higher risk; -1 means j.
        diff = risks[ii] - risks[jj]
        good = (direction * diff) > 0
        ties = diff == 0
        concord += good.sum() + 0.5 * ties.sum()
        comparable += len(ii)
        attempts += 1

    if comparable == 0:
        return float("nan")
    return float(concord / comparable)



def fit_cox_ridge_dense(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    l2: float = 100.0,
    max_iter: int = 150,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fit patient-level Cox PH ridge by Breslow partial likelihood.

    This baseline uses the same scaled clinical feature matrix as the neural
    hazard models, but is fit at the patient level. Strong ridge is recommended
    for SEER CSS because some categorical/prognostic patterns can create near
    separation in very large registry data.
    """
    X = np.asarray(X, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=bool)
    ok = np.isfinite(time) & (time > 0) & np.all(np.isfinite(X), axis=1)
    X = X[ok]
    time = time[ok]
    event = event[ok]
    n, p = X.shape
    if event.sum() == 0 or n < 10:
        return np.zeros(p, dtype=float), {"success": False, "message": "No usable events", "nit": 0, "n_events": int(event.sum()), "n_patients": int(n), "l2": float(l2)}

    # Month-level event/risk sets on the 5-year horizon.
    tbin = np.ceil(time).astype(int)
    tbin = np.clip(tbin, 1, 60)
    K = int(tbin.max())
    group_idx = [np.where(tbin == k)[0] for k in range(1, K + 1)]
    event_idx_by_time = [np.where((tbin == k) & event)[0] for k in range(1, K + 1)]
    d_by_time = np.asarray([len(ix) for ix in event_idx_by_time], dtype=np.float64)
    event_all_idx = np.where(event)[0]
    event_x_total = np.zeros(p, dtype=np.float64)
    for ix in event_idx_by_time:
        if len(ix):
            event_x_total += X[ix].sum(axis=0)

    def obj_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = X @ beta
        eta_clip = np.clip(eta, -50, 50)
        exp_eta = np.exp(eta_clip)

        exp_by_time = np.zeros(K, dtype=np.float64)
        xexp_by_time = np.zeros((K, p), dtype=np.float64)
        for k, ix in enumerate(group_idx):
            if len(ix):
                w = exp_eta[ix]
                exp_by_time[k] = w.sum()
                xexp_by_time[k] = X[ix].T @ w

        risk_exp = np.cumsum(exp_by_time[::-1])[::-1]
        risk_xexp = np.cumsum(xexp_by_time[::-1], axis=0)[::-1]
        valid_evt = d_by_time > 0

        loglik = float(eta[event_all_idx].sum() - np.sum(d_by_time[valid_evt] * np.log(risk_exp[valid_evt] + 1e-300)))
        expected_x = np.zeros(p, dtype=np.float64)
        for k in np.where(valid_evt)[0]:
            expected_x += d_by_time[k] * risk_xexp[k] / (risk_exp[k] + 1e-300)
        grad_loglik = event_x_total - expected_x
        obj = -loglik + 0.5 * l2 * float(beta @ beta)
        grad = -grad_loglik + l2 * beta
        return obj, grad

    res = minimize(
        fun=lambda b: obj_grad(b)[0],
        x0=np.zeros(p, dtype=np.float64),
        jac=lambda b: obj_grad(b)[1],
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-6, "gtol": 1e-5, "maxls": 20},
    )
    info = {
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "fun": float(res.fun),
        "n_events": int(event.sum()),
        "n_patients": int(n),
        "l2": float(l2),
    }
    return np.asarray(res.x, dtype=float), info


# -----------------------------
# PyTorch models
# -----------------------------


class LinearDiscreteHazard(nn.Module):
    def __init__(self, n_features: int, n_intervals: int, init_time_logits: Optional[np.ndarray] = None):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        if init_time_logits is None:
            self.time_logits = nn.Parameter(torch.zeros(n_intervals))
        else:
            self.time_logits = nn.Parameter(torch.tensor(init_time_logits, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.linear(x).squeeze(-1)
        return base[:, None] + self.time_logits[None, :]


class SingleIndexHazard(nn.Module):
    def __init__(self, n_features: int, n_intervals: int, hidden: int = 16, init_time_logits: Optional[np.ndarray] = None):
        super().__init__()
        self.alpha_raw = nn.Parameter(torch.randn(n_features) * 0.05)
        self.f = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # Start as baseline-only, then learn the index correction.
        nn.init.normal_(self.f[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.f[-1].bias)
        if init_time_logits is None:
            self.time_logits = nn.Parameter(torch.zeros(n_intervals))
        else:
            self.time_logits = nn.Parameter(torch.tensor(init_time_logits, dtype=torch.float32))

    def alpha(self) -> torch.Tensor:
        return self.alpha_raw / (torch.norm(self.alpha_raw) + 1e-8)

    def index(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.alpha()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.index(x)
        base = self.f(idx[:, None]).squeeze(-1)
        return base[:, None] + self.time_logits[None, :]


class SingleIndexVCHazard(nn.Module):
    """Stabilized single-index varying-coefficient hazard.

    beta_k(I) is represented as a global coefficient plus a smooth index-dependent
    deviation: beta_k(I)=gamma_k+delta_k(I). This is still a true varying-coefficient
    model, but it is much more stable than forcing all effects to be learned only
    through beta_net from random initialization.
    """
    def __init__(self, n_features: int, n_intervals: int, hidden: int = 16, init_time_logits: Optional[np.ndarray] = None):
        super().__init__()
        self.n_features = n_features
        self.alpha_raw = nn.Parameter(torch.randn(n_features) * 0.05)
        self.global_linear = nn.Linear(n_features, 1)
        nn.init.zeros_(self.global_linear.weight)
        nn.init.zeros_(self.global_linear.bias)
        self.beta_net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_features + 1),  # delta0(I), delta1(I), ..., deltap(I)
        )
        # Begin as a classical linear hazard with baseline time effects; learn smooth deviations.
        nn.init.zeros_(self.beta_net[-1].weight)
        nn.init.zeros_(self.beta_net[-1].bias)
        if init_time_logits is None:
            self.time_logits = nn.Parameter(torch.zeros(n_intervals))
        else:
            self.time_logits = nn.Parameter(torch.tensor(init_time_logits, dtype=torch.float32))

    def alpha(self) -> torch.Tensor:
        return self.alpha_raw / (torch.norm(self.alpha_raw) + 1e-8)

    def index(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.alpha()

    def beta_values(self, idx: torch.Tensor) -> torch.Tensor:
        # First column is intercept deviation; remaining columns are coefficient deviations.
        return self.beta_net(idx[:, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.index(x)
        delta = self.beta_values(idx)
        delta0 = delta[:, 0]
        delta_slopes = delta[:, 1:]
        global_part = self.global_linear(x).squeeze(-1)
        varying_part = delta0 + torch.sum(delta_slopes * x, dim=1)
        base = global_part + varying_part
        return base[:, None] + self.time_logits[None, :]

    def smoothness_penalty(self, grid_min: float = -2.5, grid_max: float = 2.5, n_grid: int = 80) -> torch.Tensor:
        device = self.alpha_raw.device
        grid = torch.linspace(grid_min, grid_max, n_grid, device=device)
        vals = self.beta_values(grid)
        second_diff = vals[:-2] - 2 * vals[1:-1] + vals[2:]
        return torch.mean(second_diff ** 2)


# -----------------------------
# Training and evaluation
# -----------------------------


def discrete_time_nll(
    logits: torch.Tensor,
    last_idx: torch.Tensor,
    event: torch.Tensor,
    n_intervals: int,
    event_weight: float = 1.0,
) -> torch.Tensor:
    b = logits.shape[0]
    ar = torch.arange(n_intervals, device=logits.device)[None, :]
    mask = ar <= last_idx[:, None]
    target = torch.zeros_like(logits)
    target[torch.arange(b, device=logits.device), last_idx] = event.float()
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if event_weight != 1.0:
        weights = torch.ones_like(loss)
        weights = weights + (event_weight - 1.0) * target
        loss = loss * weights
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    X_val: np.ndarray,
    time_val: np.ndarray,
    event_val: np.ndarray,
    known_val: np.ndarray,
    y5_val: np.ndarray,
    args,
    model_name: str,
) -> Tuple[nn.Module, Dict[str, float]]:
    device = torch.device(args.device)
    model = model.to(device)
    n_intervals = args.horizon_months // args.interval_months

    train_last = last_interval_index(time_train, args.interval_months, n_intervals)
    val_last = last_interval_index(time_val, args.interval_months, n_intervals)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(train_last, dtype=torch.long),
        torch.tensor(event_train, dtype=torch.long),
    )
    val_x = torch.tensor(X_val, dtype=torch.float32, device=device)
    val_last_t = torch.tensor(val_last, dtype=torch.long, device=device)
    val_event_t = torch.tensor(event_val, dtype=torch.long, device=device)

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_score = -float("inf")
    best_val_nll = float("inf")
    best_val_auc = float("nan")
    bad_epochs = 0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for xb, lb, eb in loader:
            xb = xb.to(device)
            lb = lb.to(device)
            eb = eb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = discrete_time_nll(logits, lb, eb, n_intervals, event_weight=args.event_weight)
            if isinstance(model, SingleIndexVCHazard) and args.smooth_lambda > 0:
                loss = loss + args.smooth_lambda * model.smoothness_penalty()
            if hasattr(model, "alpha_raw") and args.alpha_l1 > 0:
                alpha = model.alpha()
                loss = loss + args.alpha_l1 * torch.sum(torch.abs(alpha))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(discrete_time_nll(val_logits, val_last_t, val_event_t, n_intervals, event_weight=1.0).cpu())
            haz = torch.sigmoid(val_logits).clamp(1e-7, 1 - 1e-7)
            val_risk = (-torch.sum(torch.log1p(-haz), dim=1)).detach().cpu().numpy()

        if known_val.sum() > 10 and len(np.unique(y5_val[known_val])) == 2:
            val_auc = float(roc_auc_score(y5_val[known_val], val_risk[known_val]))
        else:
            val_auc = float("nan")

        mean_train = float(np.mean(train_losses))
        print(
            f"  {model_name} epoch {epoch:03d} | train loss={mean_train:.5f} | val nll={val_loss:.5f} | val auc={val_auc:.5f}",
            flush=True,
        )

        score = val_auc if args.selection_metric == "auc" and np.isfinite(val_auc) else -val_loss
        if score > best_score + 1e-5:
            best_score = score
            best_val_nll = val_loss
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  Early stopping {model_name} at epoch {epoch}.", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start
    return model, {"fit_seconds": elapsed, "best_val_nll": best_val_nll, "best_val_auc": best_val_auc}


def predict_risk(model: nn.Module, X: np.ndarray, args) -> np.ndarray:
    device = torch.device(args.device)
    model.eval().to(device)
    risks = []
    with torch.no_grad():
        for start in range(0, len(X), args.eval_batch_size):
            xb = torch.tensor(X[start:start + args.eval_batch_size], dtype=torch.float32, device=device)
            logits = model(xb)
            haz = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            risk = -torch.sum(torch.log1p(-haz), dim=1)
            risks.append(risk.cpu().numpy())
    return np.concatenate(risks)


def predict_detailed_outputs(model: nn.Module, X: np.ndarray, args) -> Dict[str, np.ndarray]:
    """Return richer patient-level outputs for plotting and interpretation.

    Exports:
      - risk_score: cumulative hazard-style risk score used in evaluation
      - pred_event_prob_horizon: predicted event probability by the prediction horizon
      - pred_survival_prob_horizon: predicted survival probability by the prediction horizon
      - single_index_oriented: oriented single-index value for SI/SIVC models, NaN otherwise
    """
    device = torch.device(args.device)
    model.eval().to(device)

    risk_parts = []
    event_prob_parts = []
    survival_prob_parts = []
    index_parts = []

    orient = None
    if hasattr(model, "alpha"):
        with torch.no_grad():
            alpha = model.alpha().detach().cpu().numpy()
        max_j = int(np.nanargmax(np.abs(alpha)))
        orient = 1.0 if alpha[max_j] >= 0 else -1.0

    with torch.no_grad():
        for start in range(0, len(X), args.eval_batch_size):
            xb = torch.tensor(X[start:start + args.eval_batch_size], dtype=torch.float32, device=device)
            logits = model(xb)
            haz = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            surv = torch.cumprod(1.0 - haz, dim=1)
            risk = -torch.sum(torch.log1p(-haz), dim=1)
            risk_parts.append(risk.cpu().numpy())
            survival_prob_parts.append(surv[:, -1].cpu().numpy())
            event_prob_parts.append((1.0 - surv[:, -1]).cpu().numpy())

            if hasattr(model, "index"):
                idx = model.index(xb).detach().cpu().numpy()
                if orient is not None:
                    idx = orient * idx
                index_parts.append(idx)
            else:
                index_parts.append(np.full(xb.shape[0], np.nan, dtype=float))

    return {
        "risk_score": np.concatenate(risk_parts),
        "pred_event_prob_horizon": np.clip(np.concatenate(event_prob_parts), 0.0, 1.0),
        "pred_survival_prob_horizon": np.clip(np.concatenate(survival_prob_parts), 0.0, 1.0),
        "single_index_oriented": np.concatenate(index_parts),
    }


def evaluate_risk(
    risk: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    known_5yr: np.ndarray,
    y_5yr: np.ndarray,
    seed: int,
    c_pairs: int,
) -> Dict[str, float]:
    if known_5yr.sum() > 10 and len(np.unique(y_5yr[known_5yr])) == 2:
        auc = roc_auc_score(y_5yr[known_5yr], risk[known_5yr])
    else:
        auc = float("nan")
    cidx = approximate_harrell_c(time_test, event_test, risk, n_pairs=c_pairs, seed=seed)
    return {"auc_known_5yr": float(auc), "approx_harrell_c": float(cidx)}


def export_interpretability(
    model: nn.Module,
    feature_names: List[str],
    outdir: Path,
    tag: str,
    X_train: np.ndarray,
):
    if not hasattr(model, "alpha"):
        return
    model.eval().cpu()
    with torch.no_grad():
        alpha = model.alpha().detach().cpu().numpy()

    # Orient for reporting: largest absolute loading is positive.
    max_j = int(np.nanargmax(np.abs(alpha)))
    orient = 1.0 if alpha[max_j] >= 0 else -1.0
    alpha_oriented = orient * alpha
    pd.DataFrame({"feature": feature_names, "alpha_loading": alpha_oriented}).sort_values(
        "alpha_loading", key=lambda s: np.abs(s), ascending=False
    ).to_csv(outdir / f"{tag}_index_loadings.csv", index=False)

    if isinstance(model, SingleIndexVCHazard):
        # Export coefficient functions across the observed index range.
        idx_train = (X_train @ alpha) * orient
        lo, hi = np.nanpercentile(idx_train, [1, 99])
        grid = np.linspace(lo, hi, 101).astype(np.float32)
        # If orient = -1, evaluate beta_net at the raw index grid reflected back.
        raw_grid = grid * orient
        with torch.no_grad():
            beta = model.beta_values(torch.tensor(raw_grid, dtype=torch.float32)).detach().cpu().numpy()
        # Apply orientation only to the index axis; beta values are kept as model-implied curves.
        rows = []
        for m, g in enumerate(grid):
            rows.append({"index_grid": g, "coefficient": "intercept", "value": beta[m, 0]})
            for j, name in enumerate(feature_names):
                rows.append({"index_grid": g, "coefficient": name, "value": beta[m, j + 1]})
        pd.DataFrame(rows).to_csv(outdir / f"{tag}_coefficient_curves.csv", index=False)


# -----------------------------
# Main workflow
# -----------------------------


def load_and_subset(args) -> pd.DataFrame:
    f = Path(args.input)
    if not f.exists():
        raise FileNotFoundError(f"Cannot find input file: {f}")
    print(f"Reading: {f}")
    df = pd.read_csv(f, dtype=str)
    print(f"Raw rows: {len(df):,}")

    year = pd.to_numeric(df["Year of diagnosis"], errors="coerce")
    if args.cohort == "primary":
        mask = (year >= 2010) & (year <= 2023)
    elif args.cohort == "clean":
        mask = (year >= 2010) & (year <= 2018)
    elif args.cohort == "maximum":
        mask = (year >= 2000) & (year <= 2023)
    else:
        raise ValueError(f"Unknown cohort: {args.cohort}")
    df = df.loc[mask].copy()

    time_months = pd.to_numeric(df["Survival months"], errors="coerce")
    df = df.loc[time_months.notna() & (time_months > 0)].copy()
    print(f"Cohort {args.cohort}: {len(df):,} patients with valid survival > 0")

    if args.max_patients is not None and args.max_patients < len(df):
        print(f"Sampling max_patients={args.max_patients:,} for test run")
        df = df.sample(n=args.max_patients, random_state=args.seed).copy()
    return df


def run_one_repeat(df: pd.DataFrame, args, repeat: int, outdir: Path) -> pd.DataFrame:
    split_seed = args.seed + repeat
    print("=" * 100)
    print(f"Repeat {repeat + 1}/{args.n_repeats} | split seed {split_seed}")

    t_all, event_all, known_all, y5_all = make_survival_arrays(df, endpoint="css", horizon_months=args.horizon_months)
    feature_df = build_feature_frame(df)

    # Stratify by 5-year CSS event for stable splits.
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=split_seed,
        stratify=event_all if event_all.sum() > 10 else None,
    )
    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=args.val_size,
        random_state=split_seed + 10_000,
        stratify=event_all[train_idx] if event_all[train_idx].sum() > 10 else None,
    )

    X_train, scale_params = fit_scale(feature_df.iloc[train_idx])
    X_val = apply_scale(feature_df.iloc[val_idx], scale_params)
    X_test = apply_scale(feature_df.iloc[test_idx], scale_params)

    time_train, event_train = t_all[train_idx], event_all[train_idx]
    time_val, event_val = t_all[val_idx], event_all[val_idx]
    time_test, event_test = t_all[test_idx], event_all[test_idx]
    known_val, y5_val = known_all[val_idx], y5_all[val_idx]
    known_test, y5_test = known_all[test_idx], y5_all[test_idx]

    init_logits = initial_time_logits(time_train, event_train, args.interval_months, args.n_intervals)
    print("Initial baseline logit hazards:", np.round(init_logits, 3))

    print(f"Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")
    print(f"Train 5-year CSS events: {int(event_train.sum()):,} | Test events: {int(event_test.sum()):,}")
    print(f"Known 5-year status in test for AUC: {int(known_test.sum()):,}")
    print(f"Feature dimension: {X_train.shape[1]}")

    requested = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    rows = []

    if "cox" in requested:
        print("-" * 100)
        print("Training baseline: Cox PH ridge")
        t0 = time.perf_counter()
        beta, cox_info = fit_cox_ridge_dense(
            X_train, time_train, event_train, l2=args.cox_l2, max_iter=args.cox_max_iter
        )
        fit_seconds = time.perf_counter() - t0
        risk = np.asarray(X_test @ beta).ravel()
        metrics = evaluate_risk(risk, time_test, event_test, known_test, y5_test, seed=split_seed + 777, c_pairs=args.cindex_pairs)
        print(f"Cox fit info: {cox_info}")
        print(f"Cox fit time: {fit_seconds:.2f} seconds")
        row = {
            "repeat": repeat + 1,
            "cohort": args.cohort,
            "endpoint": "css",
            "feature_set": getattr(args, "feature_set", "all_features"),
            "model": "Cox PH ridge",
            "n_patients_total": len(df),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "n_test_known_5yr": int(known_test.sum()),
            "n_test_events_5yr": int(event_test.sum()),
            **metrics,
            "fit_seconds": fit_seconds,
            "best_val_nll": np.nan,
            "best_val_auc": np.nan,
            "cox_success": cox_info.get("success", False),
            "cox_l2": args.cox_l2,
        }
        rows.append(row)
        print("Result:", row, flush=True)

    model_specs = []
    if "linear" in requested:
        model_specs.append(("Linear discrete-time hazard", LinearDiscreteHazard(X_train.shape[1], args.n_intervals, init_time_logits=init_logits)))
    if "si" in requested:
        model_specs.append(("Single-index no-VC ablation", SingleIndexHazard(X_train.shape[1], args.n_intervals, hidden=args.hidden, init_time_logits=init_logits)))
    if "sivc" in requested:
        model_specs.append(("Single-index varying-coefficient hazard", SingleIndexVCHazard(X_train.shape[1], args.n_intervals, hidden=args.hidden, init_time_logits=init_logits)))

    for model_label, model in model_specs:
        print("-" * 100)
        print(f"Training model: {model_label}")
        model, info = train_model(model, X_train, time_train, event_train, X_val, time_val, event_val, known_val, y5_val, args, model_label)
        detailed = predict_detailed_outputs(model, X_test, args)
        risk = detailed["risk_score"]
        metrics = evaluate_risk(risk, time_test, event_test, known_test, y5_test, seed=split_seed, c_pairs=args.cindex_pairs)

        tag = f"rep{repeat + 1:02d}_{model_label.lower().replace(' ', '_').replace('-', '_')}"
        export_interpretability(model, FEATURE_NAMES, outdir, tag, X_train)

        pred_df = pd.DataFrame({
            "repeat": repeat + 1,
            "model": model_label,
            # Original row identifier, useful for aggregating repeated out-of-sample predictions.
            "patient_row_id": test_idx,
            "risk": risk,
            "pred_event_prob_5yr": detailed["pred_event_prob_horizon"],
            "pred_survival_prob_5yr": detailed["pred_survival_prob_horizon"],
            "single_index_oriented": detailed["single_index_oriented"],
            "time_months": time_test,
            "event_css_5yr": event_test,
            "known_5yr": known_test.astype(int),
            "y_5yr": y5_test,
        })
        pred_df.to_csv(outdir / f"{tag}_test_predictions.csv.gz", index=False, compression="gzip")

        row = {
            "repeat": repeat + 1,
            "cohort": args.cohort,
            "endpoint": "css",
            "feature_set": getattr(args, "feature_set", "all_features"),
            "model": model_label,
            "n_patients_total": len(df),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "n_test_known_5yr": int(known_test.sum()),
            "n_test_events_5yr": int(event_test.sum()),
            **metrics,
            **info,
        }
        rows.append(row)
        print("Result:", row, flush=True)

    rep_df = pd.DataFrame(rows)
    rep_file = outdir / f"seer_sivc_summary_{args.cohort}_css_rep{repeat + 1:02d}.csv"
    rep_df.to_csv(rep_file, index=False)
    print(f"Saved repeat summary: {rep_file}")
    return rep_df


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SEER single-index varying-coefficient survival model")
    parser.add_argument("--input", default=r"D:\Prostate Cancer\data\seer_prostate\seer_prostate_case_listing_with_headers.csv")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--cohort", choices=["primary", "clean", "maximum"], default="primary")
    parser.add_argument("--n-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--horizon-months", type=int, default=60)
    parser.add_argument("--interval-months", type=int, default=12)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--val-size", type=float, default=0.15, help="Fraction of training split used as validation")
    parser.add_argument("--models", default="cox,linear,si,sivc", help="Comma list: cox,linear,si,sivc. Use si as a no-varying-coefficient ablation, not as a separate proposed model.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--smooth-lambda", type=float, default=1e-3)
    parser.add_argument("--alpha-l1", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--cindex-pairs", type=int, default=300000)
    parser.add_argument("--event-weight", type=float, default=1.0, help="Optional weight for event interval BCE terms; try 5-20 if discrimination is weak")
    parser.add_argument("--cox-l2", type=float, default=100.0, help="Ridge penalty for patient-level Cox PH baseline")
    parser.add_argument("--cox-max-iter", type=int, default=150, help="Maximum L-BFGS iterations for Cox PH baseline")
    parser.add_argument("--selection-metric", choices=["auc", "nll"], default="auc", help="Model checkpoint selection metric on validation data")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--drop-treatment",
        action="store_true",
        help="Sensitivity analysis: remove SEER treatment and treatment-timing variables from the feature matrix.",
    )
    args = parser.parse_args(argv)

    global FEATURE_NAMES
    args.feature_set = "no_treatment" if args.drop_treatment else "all_features"
    if args.drop_treatment:
        FEATURE_NAMES = [x for x in FEATURE_NAMES if x not in TREATMENT_FEATURE_NAMES]
    print(f"Feature set: {args.feature_set} | n_features={len(FEATURE_NAMES)}")
    print("Features:", ", ".join(FEATURE_NAMES))

    args.n_intervals = args.horizon_months // args.interval_months
    if args.horizon_months % args.interval_months != 0:
        raise ValueError("horizon_months must be divisible by interval_months")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; using CPU.")
        args.device = "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.outdir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        outdir = Path(r"D:\Prostate Cancer") / "outputs" / f"seer_sivc_paper_comparison_{stamp}"
    else:
        outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {outdir}")

    df = load_and_subset(args)

    all_rows = []
    for r in range(args.n_repeats):
        rep_df = run_one_repeat(df, args, r, outdir)
        all_rows.append(rep_df)
        combined_so_far = pd.concat(all_rows, ignore_index=True)
        combined_so_far.to_csv(outdir / "seer_sivc_summary_all_partial.csv", index=False)

    all_df = pd.concat(all_rows, ignore_index=True)
    all_file = outdir / "seer_sivc_summary_all.csv"
    all_df.to_csv(all_file, index=False)

    summary = (
        all_df.groupby(["cohort", "endpoint", "model", "n_patients_total"], dropna=False)[
            ["auc_known_5yr", "approx_harrell_c", "fit_seconds", "best_val_nll", "best_val_auc"]
        ]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join([str(x) for x in col if str(x) != ""]).strip("_")
        for col in summary.columns.to_flat_index()
    ]
    summary_file = outdir / "seer_sivc_summary_by_model.csv"
    summary.to_csv(summary_file, index=False)

    print("#" * 100)
    print("COMBINED SUMMARY")
    print("#" * 100)
    print(all_df.to_string(index=False))
    print("\nBY-MODEL SUMMARY")
    print(summary.to_string(index=False))
    print("\nSaved:")
    print(all_file)
    print(summary_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
