#!/usr/bin/env python
r"""
14_simulate_sivc_survival_V3_NGRID.py

Simulation study for a single-index varying-coefficient discrete-time survival model.

Two data-generating scenarios are included:
  1) complex_nonlinear: coefficients vary strongly and nonlinearly with a true index.
  2) near_linear: coefficients are nearly constant, with only mild index variation.

Models compared:
  - Cox PH ridge
  - Linear discrete-time hazard
  - Single-index varying-coefficient hazard (proposed)

The script supports either one sample size (--n) or a comma-separated sample-size grid (--n-grid).
For this paper, the default comparison excludes the single-index no-VC ablation so this survival paper
remains separate from the single-index survival paper.

Example:
  python .\scripts\14_simulate_sivc_survival_V3_NGRID.py --n 10000 --n-repeats 3 --epochs 80
  python -u .\scripts\14_simulate_sivc_survival_V3_NGRID.py --n-grid 1000,1500,2000,3000,4000 --n-repeats 20 --epochs 100 --patience 12 --hidden 32 --dev-scale 1.25 --models cox,linear,sivc 2>&1 | Tee-Object .\outputs\sivc_simulation_V3_n_grid_log.txt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import scipy.optimize as opt
except Exception as exc:  # pragma: no cover
    opt = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:  # pragma: no cover
    raise ImportError("This script requires PyTorch. Install with: python -m pip install torch") from exc


# -----------------------------------------------------------------------------
# Simulation truth
# -----------------------------------------------------------------------------


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def make_true_alpha(p: int) -> np.ndarray:
    """True single-index direction.

    For the simulation, the first half of the features are clinical predictors X
    whose effects can vary. The second half are effect modifiers Z used to form
    the true index. This separation makes the complex_nonlinear scenario a true
    varying-coefficient problem rather than a simple nonlinear score problem.
    """
    m = max(1, p // 2)
    q = p - m
    if q <= 0:
        a = np.zeros(p, dtype=float)
        a[0] = 1.0
        return a
    z_base = np.array([0.62, -0.48, 0.38, 0.30, -0.22, 0.16, 0.10, -0.06], dtype=float)
    if q <= len(z_base):
        z = z_base[:q].copy()
    else:
        z = np.concatenate([z_base, np.linspace(0.05, -0.03, q - len(z_base))])
    z = z / np.linalg.norm(z)
    a = np.zeros(p, dtype=float)
    a[m:] = z
    return a / np.linalg.norm(a)


def true_beta_functions(grid: np.ndarray, scenario: str, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return beta0(grid), beta(grid,p) for the data-generating truth.

    beta_k(I) multiplies feature k. In the complex_nonlinear scenario, the first
    half of features have strongly index-varying coefficients. In the near_linear
    scenario, the coefficients are nearly constant, so Cox/linear models should be
    competitive and the proposed model should not collapse.
    """
    g = np.asarray(grid, dtype=float)
    beta0 = np.zeros_like(g)
    beta = np.zeros((g.size, p), dtype=float)
    m = max(1, p // 2)

    if scenario == "complex_nonlinear":
        # Strong, smooth coefficient heterogeneity. Several effects change
        # magnitude or sign across the true prognostic/contextual index.
        beta0 = 0.45 * np.sin(1.15 * g) + 0.25 * (g**2 - 1.0)
        templates = [
            0.15 + 1.05 * np.tanh(1.15 * g),
            -0.10 + 0.90 * np.sin(1.35 * g),
            0.20 + 0.75 * (g**2 - 1.0),
            -0.15 - 0.95 * np.tanh(0.90 * g),
        ]
        for k in range(m):
            if k < len(templates):
                beta[:, k] = templates[k]
            else:
                beta[:, k] = 0.12 * ((-1) ** k) + 0.35 * np.sin((k + 1) * 0.45 * g)
        # Mild direct modifier effects so alpha is identifiable but linear models
        # still cannot represent the dominant X-by-index interactions.
        for k in range(m, p):
            beta[:, k] = 0.05 * ((-1) ** k)

    elif scenario == "near_linear":
        # Close to a standard linear hazard: nearly constant coefficients, only
        # weak index modulation. This should favor Cox/linear models or produce
        # near-ties, showing the SIVC model is not useful only by construction.
        const = np.array([0.70, -0.55, 0.42, -0.34, 0.18, -0.12, 0.08, -0.05], dtype=float)
        if p > len(const):
            const = np.concatenate([const, np.zeros(p - len(const))])
        beta0 = 0.03 * g
        for k in range(p):
            beta[:, k] = const[k] + 0.025 * np.sin(0.7 * g + 0.35 * k)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return beta0, beta


def simulate_survival_data(
    n: int,
    p: int,
    t_max: int,
    scenario: str,
    seed: int,
    censoring: float = 0.20,
) -> Dict[str, np.ndarray]:
    """Simulate discrete-time survival data from a single-index VC hazard truth.

    Features 1..m act like clinical predictors. Features m+1..p act like effect
    modifiers and define the true single index. The proposed SIVC model can learn
    beta_k(I) X_k. Linear, Cox, and additive single-index ablations cannot fully
    express the complex_nonlinear truth because they miss X-by-I effect changes.
    """
    rng = np.random.default_rng(seed)
    m = max(1, p // 2)
    q = p - m

    # Correlated clinical predictors and separate correlated effect modifiers.
    rho_x = 0.30
    corr_x = rho_x ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    Lx = np.linalg.cholesky(corr_x + 1e-8 * np.eye(m))
    Xclin = rng.normal(size=(n, m)) @ Lx.T

    if q > 0:
        rho_z = 0.35
        corr_z = rho_z ** np.abs(np.subtract.outer(np.arange(q), np.arange(q)))
        Lz = np.linalg.cholesky(corr_z + 1e-8 * np.eye(q))
        Z = rng.normal(size=(n, q)) @ Lz.T
        # Add mild dependence between clinical predictors and modifiers, similar
        # to real registry covariates without making the problem trivial.
        for j in range(min(m, q)):
            Xclin[:, j] = 0.85 * Xclin[:, j] + 0.15 * Z[:, j]
        X = np.concatenate([Xclin, Z], axis=1)
    else:
        X = Xclin

    X = (X - X.mean(axis=0)) / X.std(axis=0)

    alpha_true = make_true_alpha(p)
    I = X @ alpha_true
    I = (I - I.mean()) / I.std()

    beta0, beta = true_beta_functions(I, scenario, p)

    # Baseline annual logit hazards. Chosen to create realistic but informative
    # event rates without making classification too easy.
    if scenario == "complex_nonlinear":
        baseline = np.array([-4.45, -4.25, -4.05, -3.92, -3.80])[:t_max]
    else:
        baseline = np.array([-4.35, -4.15, -4.00, -3.88, -3.76])[:t_max]
    if t_max > 5:
        extra = baseline[-1] + 0.08 * np.arange(1, t_max - 5 + 1)
        baseline = np.concatenate([baseline, extra])

    risk = beta0 + np.sum(beta * X, axis=1)
    # Keep risks in a stable but nonlinear range.
    risk = np.clip(risk, -4.0, 4.0)
    logits = baseline[None, :] + risk[:, None]
    logits = np.clip(logits, -8.5, 3.5)
    hazards = sigmoid_np(logits)

    event_time = np.full(n, t_max + 1, dtype=int)
    event = np.zeros(n, dtype=int)
    for i in range(n):
        for t in range(t_max):
            if rng.uniform() < hazards[i, t]:
                event_time[i] = t + 1
                event[i] = 1
                break

    censored_early = rng.uniform(size=n) < censoring
    censor_time = np.full(n, t_max, dtype=int)
    if t_max > 1:
        censor_time[censored_early] = rng.integers(1, t_max, size=censored_early.sum())

    observed_time = np.minimum(event_time, censor_time)
    observed_event = ((event == 1) & (event_time <= censor_time) & (event_time <= t_max)).astype(int)
    observed_time = np.clip(observed_time, 1, t_max)

    status_tmax = ((event == 1) & (event_time <= t_max)).astype(int)
    known_tmax = ((observed_event == 1) | (observed_time >= t_max)).astype(bool)
    true_risk_tmax = 1.0 - np.prod(1.0 - hazards, axis=1)

    return {
        "X": X.astype(np.float32),
        "time": observed_time.astype(np.int64),
        "event": observed_event.astype(np.int64),
        "status_tmax": status_tmax.astype(np.int64),
        "known_tmax": known_tmax,
        "true_risk_tmax": true_risk_tmax.astype(np.float32),
        "I_true": I.astype(np.float32),
        "alpha_true": alpha_true.astype(np.float32),
        "baseline_true": baseline.astype(np.float32),
        "scenario": np.array([scenario] * n),
    }


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------


def auc_known_status(status: np.ndarray, known: np.ndarray, score: np.ndarray) -> float:
    y = status[known].astype(int)
    s = score[known]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def approximate_harrell_c(
    time_arr: np.ndarray,
    event_arr: np.ndarray,
    score: np.ndarray,
    seed: int,
    max_pairs: int = 250_000,
) -> float:
    """Sampled Harrell C-index for speed.

    A comparable pair is an event subject i and another subject j with observed time
    greater than i. This implementation precomputes candidate pools by discrete time
    so it remains fast even for large simulated datasets.
    """
    rng = np.random.default_rng(seed)
    event_idx = np.where(event_arr == 1)[0]
    if event_idx.size == 0:
        return float("nan")

    unique_times = np.unique(time_arr)
    greater_pool = {int(t): np.where(time_arr > t)[0] for t in unique_times}
    valid_events = np.array([i for i in event_idx if greater_pool.get(int(time_arr[i]), np.array([], dtype=int)).size > 0], dtype=int)
    if valid_events.size == 0:
        return float("nan")

    draws = min(max_pairs, max(1000, valid_events.size * 50))
    sampled_i = rng.choice(valid_events, size=draws, replace=True)
    conc = 0.0
    total = 0
    for i in sampled_i:
        pool = greater_pool[int(time_arr[i])]
        j = int(pool[rng.integers(0, pool.size)])
        if score[i] > score[j]:
            conc += 1.0
        elif score[i] == score[j]:
            conc += 0.5
        total += 1
    return float(conc / total) if total > 0 else float("nan")


# -----------------------------------------------------------------------------
# Cox PH ridge baseline
# -----------------------------------------------------------------------------


def fit_cox_ridge(X: np.ndarray, time_arr: np.ndarray, event_arr: np.ndarray, l2: float = 10.0) -> Tuple[np.ndarray, Dict[str, object]]:
    if opt is None:
        raise ImportError("scipy is required for the Cox PH ridge baseline.")

    n, p = X.shape
    order = np.argsort(-time_arr)  # descending time, so risk set cumulative sums work
    Xs = X[order]
    ts = time_arr[order]
    es = event_arr[order].astype(bool)

    def nll_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = Xs @ beta
        eta = np.clip(eta, -50, 50)
        exp_eta = np.exp(eta)
        cum_exp = np.cumsum(exp_eta)
        cum_x_exp = np.cumsum(Xs * exp_eta[:, None], axis=0)

        event_pos = np.where(es)[0]
        # Breslow approximation for ties.
        log_risk = np.log(cum_exp[event_pos] + 1e-12)
        loss = -np.sum(eta[event_pos] - log_risk) + 0.5 * l2 * np.sum(beta**2)

        grad = -np.sum(Xs[event_pos], axis=0)
        weighted_mean = cum_x_exp[event_pos] / (cum_exp[event_pos, None] + 1e-12)
        grad += np.sum(weighted_mean, axis=0)
        grad += l2 * beta
        return float(loss), grad.astype(float)

    beta0 = np.zeros(p, dtype=float)
    res = opt.minimize(
        fun=lambda b: nll_grad(b)[0],
        x0=beta0,
        jac=lambda b: nll_grad(b)[1],
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-8},
    )
    info = {
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "fun": float(res.fun),
        "l2": float(l2),
        "n_events": int(event_arr.sum()),
    }
    return res.x.astype(np.float32), info


# -----------------------------------------------------------------------------
# Torch survival models
# -----------------------------------------------------------------------------


def baseline_logit_init(time_arr: np.ndarray, event_arr: np.ndarray, t_max: int) -> np.ndarray:
    out = []
    for t in range(1, t_max + 1):
        at_risk = np.sum(time_arr >= t)
        events = np.sum((time_arr == t) & (event_arr == 1))
        h = (events + 0.5) / (at_risk + 1.0)
        out.append(np.log(h / (1.0 - h)))
    return np.asarray(out, dtype=np.float32)


class Smooth1D(nn.Module):
    def __init__(self, out_dim: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )
        # Small final initialization stabilizes early training.
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.view(-1, 1))


class LinearDTHazard(nn.Module):
    def __init__(self, p: int, t_max: int, base_init: np.ndarray):
        super().__init__()
        self.baseline = nn.Parameter(torch.tensor(base_init, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(p, dtype=torch.float32))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        risk = X @ self.gamma
        return risk[:, None] + self.baseline[None, :]


class SingleIndexNoVC(nn.Module):
    def __init__(self, p: int, t_max: int, base_init: np.ndarray, hidden: int = 16):
        super().__init__()
        self.baseline = nn.Parameter(torch.tensor(base_init, dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.randn(p, dtype=torch.float32) * 0.1)
        self.gamma = nn.Parameter(torch.zeros(p, dtype=torch.float32))
        self.f = Smooth1D(out_dim=1, hidden=hidden)

    def alpha(self) -> torch.Tensor:
        return self.alpha_raw / (torch.norm(self.alpha_raw) + 1e-8)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        a = self.alpha()
        I = X @ a
        risk = X @ self.gamma + self.f(I).squeeze(-1)
        return risk[:, None] + self.baseline[None, :]


class SIVCHazard(nn.Module):
    def __init__(self, p: int, t_max: int, base_init: np.ndarray, hidden: int = 16, dev_scale: float = 0.75):
        super().__init__()
        self.p = p
        self.dev_scale = dev_scale
        self.baseline = nn.Parameter(torch.tensor(base_init, dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.randn(p, dtype=torch.float32) * 0.1)
        self.global_gamma = nn.Parameter(torch.zeros(p, dtype=torch.float32))
        self.vc = Smooth1D(out_dim=p + 1, hidden=hidden)

    def alpha(self) -> torch.Tensor:
        return self.alpha_raw / (torch.norm(self.alpha_raw) + 1e-8)

    def beta_at_index(self, I: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.vc(I)
        beta0 = raw[:, 0]
        beta_dev = self.dev_scale * raw[:, 1:]
        beta = self.global_gamma[None, :] + beta_dev
        return beta0, beta

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        a = self.alpha()
        I = X @ a
        beta0, beta = self.beta_at_index(I)
        risk = beta0 + torch.sum(beta * X, dim=1)
        return risk[:, None] + self.baseline[None, :]



def discrete_time_bce_loss(logits: torch.Tensor, time_arr: torch.Tensor, event_arr: torch.Tensor, event_weight: float = 1.0) -> torch.Tensor:
    # logits: B x T, time is 1..T
    B, T = logits.shape
    device = logits.device
    t_grid = torch.arange(1, T + 1, device=device).view(1, T)
    obs = time_arr.view(-1, 1)
    mask = (t_grid <= obs).float()
    labels = ((t_grid == obs) & (event_arr.view(-1, 1) == 1)).float()
    weight = torch.ones_like(labels)
    if event_weight != 1.0:
        weight = torch.where(labels > 0, torch.full_like(weight, event_weight), weight)
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss = loss * mask * weight
    return loss.sum() / (mask * weight).sum().clamp_min(1.0)


@torch.no_grad()
def predict_risk(model: nn.Module, X: np.ndarray, device: str, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    risks = []
    for i in range(0, X.shape[0], batch_size):
        xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
        logits = model(xb)
        hazards = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        risk = 1.0 - torch.prod(1.0 - hazards, dim=1)
        risks.append(risk.detach().cpu().numpy())
    return np.concatenate(risks)


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    X_val: np.ndarray,
    time_val: np.ndarray,
    event_val: np.ndarray,
    status_val: np.ndarray,
    known_val: np.ndarray,
    args: argparse.Namespace,
    device: str,
    model_name: str,
) -> Tuple[nn.Module, Dict[str, float]]:
    model = model.to(device)
    optm = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(time_train, dtype=torch.long),
        torch.tensor(event_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    best_auc = -np.inf
    best_nll = np.inf
    best_state = None
    bad = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, tb, eb in loader:
            xb = xb.to(device)
            tb = tb.to(device)
            eb = eb.to(device)
            optm.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = discrete_time_bce_loss(logits, tb, eb, event_weight=args.event_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optm.step()
            losses.append(float(loss.detach().cpu()))

        # Validation metrics
        val_risk = predict_risk(model, X_val, device=device, batch_size=args.eval_batch_size)
        val_auc = auc_known_status(status_val, known_val, val_risk)
        # NLL over validation using tensors in one or a few chunks.
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, X_val.shape[0], args.eval_batch_size):
                xb = torch.tensor(X_val[i : i + args.eval_batch_size], dtype=torch.float32, device=device)
                tb = torch.tensor(time_val[i : i + args.eval_batch_size], dtype=torch.long, device=device)
                eb = torch.tensor(event_val[i : i + args.eval_batch_size], dtype=torch.long, device=device)
                val_losses.append(float(discrete_time_bce_loss(model(xb), tb, eb, event_weight=1.0).detach().cpu()))
        val_nll = float(np.mean(val_losses))

        if args.verbose:
            print(f"  {model_name} epoch {epoch:03d} | train loss={np.mean(losses):.5f} | val nll={val_nll:.5f} | val auc={val_auc:.5f}")

        # Select by validation AUC; break ties with lower NLL.
        improved = (val_auc > best_auc + 1e-5) or (abs(val_auc - best_auc) <= 1e-5 and val_nll < best_nll)
        if improved:
            best_auc = float(val_auc)
            best_nll = float(val_nll)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                if args.verbose:
                    print(f"  Early stopping {model_name} at epoch {epoch}.")
                break

    fit_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"fit_seconds": float(fit_seconds), "best_val_auc": float(best_auc), "best_val_nll": float(best_nll)}
    return model, info


# -----------------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------------


def split_data(data: Dict[str, np.ndarray], seed: int, train_frac: float = 0.70, val_frac: float = 0.15):
    n = data["X"].shape[0]
    idx = np.arange(n)
    # Stratify by known 5-year status and event status where possible.
    strat = data["status_tmax"].astype(int) + 2 * data["known_tmax"].astype(int)
    idx_trainval, idx_test = train_test_split(idx, test_size=1.0 - train_frac - val_frac, random_state=seed, stratify=strat)
    strat_tv = strat[idx_trainval]
    val_size = val_frac / (train_frac + val_frac)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=val_size, random_state=seed + 1000, stratify=strat_tv)
    return idx_train, idx_val, idx_test


def evaluate_model(
    name: str,
    risk_test: np.ndarray,
    test: Dict[str, np.ndarray],
    repeat: int,
    scenario: str,
    n_total: int,
    fit_seconds: float,
    extra: Dict[str, object] | None = None,
) -> Dict[str, object]:
    row = {
        "scenario": scenario,
        "repeat": repeat,
        "model": name,
        "n_total": n_total,
        "n_test": int(test["X"].shape[0]),
        "n_test_known_tmax": int(test["known_tmax"].sum()),
        "n_test_events_tmax": int(test["status_tmax"].sum()),
        "auc_tmax_known": auc_known_status(test["status_tmax"], test["known_tmax"], risk_test),
        "approx_harrell_c": approximate_harrell_c(test["time"], test["event"], risk_test, seed=repeat + 999),
        "fit_seconds": float(fit_seconds),
    }
    if extra:
        row.update(extra)
    return row


def subset(data: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (data["X"].shape[0],) else v) for k, v in data.items()}


def run_one_scenario_repeat(scenario: str, repeat: int, args: argparse.Namespace, outdir: Path, device: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    seed = args.seed + repeat
    print("=" * 100)
    print(f"Scenario: {scenario} | Repeat {repeat + 1}/{args.n_repeats} | seed={seed}")

    data = simulate_survival_data(n=args.n, p=args.p, t_max=args.t_max, scenario=scenario, seed=seed, censoring=args.censoring)
    event_rate = float(data["status_tmax"].mean())
    observed_event_rate = float(data["event"].mean())
    known_frac = float(data["known_tmax"].mean())
    print(f"Generated n={args.n:,}, p={args.p}, t_max={args.t_max}; true {args.t_max}-year event rate={event_rate:.3f}; observed event rate={observed_event_rate:.3f}; known={known_frac:.3f}")

    idx_train, idx_val, idx_test = split_data(data, seed=seed)
    train = subset(data, idx_train)
    val = subset(data, idx_val)
    test = subset(data, idx_test)

    scaler = StandardScaler().fit(train["X"])
    X_train = scaler.transform(train["X"]).astype(np.float32)
    X_val = scaler.transform(val["X"]).astype(np.float32)
    X_test = scaler.transform(test["X"]).astype(np.float32)
    train["X"], val["X"], test["X"] = X_train, X_val, X_test

    base_init = baseline_logit_init(train["time"], train["event"], args.t_max)
    print("Baseline logit init:", np.round(base_init, 3))
    print(f"Train={len(idx_train):,} | Val={len(idx_val):,} | Test={len(idx_test):,}")

    rows = []
    alpha_rows = []
    curve_rows = []
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    if "cox" in models:
        print("-" * 100)
        print("Training baseline: Cox PH ridge")
        t0 = time.perf_counter()
        beta, info = fit_cox_ridge(train["X"], train["time"], train["event"], l2=args.cox_l2)
        fit_seconds = time.perf_counter() - t0
        risk_test = test["X"] @ beta
        row = evaluate_model("Cox PH ridge", risk_test, test, repeat + 1, scenario, args.n, fit_seconds, {"cox_success": info["success"], "cox_l2": args.cox_l2})
        print("Result:", row)
        rows.append(row)

    torch_models = []
    if "linear" in models:
        torch_models.append(("Linear discrete-time hazard", LinearDTHazard(args.p, args.t_max, base_init)))
    if "si" in models:
        torch_models.append(("Single-index no-VC ablation", SingleIndexNoVC(args.p, args.t_max, base_init, hidden=args.hidden)))
    if "sivc" in models:
        torch_models.append(("Single-index varying-coefficient hazard", SIVCHazard(args.p, args.t_max, base_init, hidden=args.hidden, dev_scale=args.dev_scale)))

    for model_name, model in torch_models:
        print("-" * 100)
        print(f"Training model: {model_name}")
        trained, info = train_torch_model(
            model,
            train["X"], train["time"], train["event"],
            val["X"], val["time"], val["event"], val["status_tmax"], val["known_tmax"],
            args, device, model_name,
        )
        risk_test = predict_risk(trained, test["X"], device=device, batch_size=args.eval_batch_size)
        row = evaluate_model(model_name, risk_test, test, repeat + 1, scenario, args.n, info["fit_seconds"], {"best_val_auc": info["best_val_auc"], "best_val_nll": info["best_val_nll"]})
        print("Result:", row)
        rows.append(row)

        if hasattr(trained, "alpha"):
            alpha_hat = trained.alpha().detach().cpu().numpy().astype(float)
            alpha_true = data["alpha_true"].astype(float)
            # Because train scaling can alter directions slightly; compare against original simulation alpha as a useful diagnostic.
            cos = float(abs(np.dot(alpha_hat, alpha_true) / ((np.linalg.norm(alpha_hat) + 1e-12) * (np.linalg.norm(alpha_true) + 1e-12))))
            for k in range(args.p):
                alpha_rows.append({
                    "scenario": scenario,
                    "repeat": repeat + 1,
                    "model": model_name,
                    "feature": f"X{k+1}",
                    "alpha_hat": float(alpha_hat[k]),
                    "alpha_true": float(alpha_true[k]),
                    "alpha_abs_cosine": cos,
                })

        if isinstance(trained, SIVCHazard):
            grid = np.linspace(-2.5, 2.5, args.curve_grid)
            sign = 1.0
            alpha_hat = trained.alpha().detach().cpu().numpy().astype(float)
            alpha_true = data["alpha_true"].astype(float)
            if np.dot(alpha_hat, alpha_true) < 0:
                sign = -1.0
            with torch.no_grad():
                Ig = torch.tensor(sign * grid, dtype=torch.float32, device=device)
                beta0_hat, beta_hat = trained.beta_at_index(Ig)
                beta0_hat = beta0_hat.detach().cpu().numpy()
                beta_hat = beta_hat.detach().cpu().numpy()
            beta0_true, beta_true = true_beta_functions(grid, scenario, args.p)
            for j, g in enumerate(grid):
                item = {
                    "scenario": scenario,
                    "repeat": repeat + 1,
                    "index_grid": float(g),
                    "beta0_true": float(beta0_true[j]),
                    "beta0_hat": float(beta0_hat[j]),
                }
                for k in range(args.p):
                    item[f"beta{k+1}_true"] = float(beta_true[j, k])
                    item[f"beta{k+1}_hat"] = float(beta_hat[j, k])
                curve_rows.append(item)

    return rows, alpha_rows, curve_rows


def summarize(outdir: Path) -> None:
    all_file = outdir / "sivc_simulation_summary_all.csv"
    if not all_file.exists():
        return
    df = pd.read_csv(all_file)
    group_cols = ["scenario", "model", "n_total"]
    numeric_cols = ["auc_tmax_known", "approx_harrell_c", "fit_seconds"]
    summary = df.groupby(group_cols, dropna=False)[numeric_cols].agg(["mean", "std", "min", "max"]).reset_index()
    summary.columns = ["_".join([str(x) for x in col if str(x) != ""]).strip("_") for col in summary.columns.to_flat_index()]
    # 95% Monte Carlo CI over repeats.
    counts = df.groupby(group_cols, dropna=False).size().reset_index(name="n_repeats")
    summary = summary.merge(counts, on=group_cols, how="left")
    for col in ["auc_tmax_known", "approx_harrell_c"]:
        summary[f"{col}_se"] = summary[f"{col}_std"] / np.sqrt(summary["n_repeats"].clip(lower=1))
        summary[f"{col}_ci95_low"] = summary[f"{col}_mean"] - 1.96 * summary[f"{col}_se"]
        summary[f"{col}_ci95_high"] = summary[f"{col}_mean"] + 1.96 * summary[f"{col}_se"]
    out = outdir / "sivc_simulation_summary_by_model.csv"
    summary.to_csv(out, index=False)
    print("\nBY-MODEL SUMMARY")
    print(summary.to_string(index=False))
    print("\nSaved:")
    print(all_file)
    print(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulation for single-index varying-coefficient survival model.")
    parser.add_argument("--n", type=int, default=20000, help="Number of simulated patients per repeat/scenario when --n-grid is not supplied.")
    parser.add_argument("--n-grid", type=str, default="", help="Optional comma-separated sample sizes, e.g. 1000,1500,2000,3000,4000. When supplied, the script loops over these n values in one output folder.")
    parser.add_argument("--p", type=int, default=8, help="Number of covariates.")
    parser.add_argument("--t-max", type=int, default=5, help="Number of discrete survival intervals.")
    parser.add_argument("--n-repeats", type=int, default=5, help="Number of repeated simulations per scenario.")
    parser.add_argument("--scenarios", type=str, default="complex_nonlinear,near_linear", help="Comma-separated scenarios.")
    parser.add_argument("--models", type=str, default="cox,linear,sivc", help="Comma-separated models: cox,linear,sivc. Optional internal ablation: si.")
    parser.add_argument("--seed", type=int, default=123, help="Base random seed.")
    parser.add_argument("--censoring", type=float, default=0.20, help="Approximate early censoring probability.")
    parser.add_argument("--epochs", type=int, default=100, help="Max neural training epochs.")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience.")
    parser.add_argument("--batch-size", type=int, default=2048, help="Training batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=16384, help="Evaluation batch size.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--event-weight", type=float, default=1.0, help="Optional event-class weight for neural BCE.")
    parser.add_argument("--cox-l2", type=float, default=10.0, help="Cox ridge penalty.")
    parser.add_argument("--hidden", type=int, default=16, help="Hidden units for 1D smooth networks.")
    parser.add_argument("--dev-scale", type=float, default=0.75, help="Scale for SIVC coefficient deviations.")
    parser.add_argument("--curve-grid", type=int, default=101, help="Number of grid points for exported coefficient curves.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Torch device.")
    parser.add_argument("--outdir", type=str, default="", help="Optional output directory.")
    parser.add_argument("--verbose", action="store_true", help="Print epoch-level training logs.")
    return parser.parse_args()


def parse_n_grid(args: argparse.Namespace) -> List[int]:
    """Return the sample sizes to run.

    If --n-grid is supplied, it can be a comma-separated list such as
    1000,1500,2000,3000,4000. Otherwise the script uses the single --n value.
    """
    if args.n_grid.strip():
        values = []
        for part in args.n_grid.split(","):
            part = part.strip()
            if not part:
                continue
            values.append(int(part))
        if not values:
            raise ValueError("--n-grid was supplied but no valid integer sample sizes were found.")
        return values
    return [int(args.n)]


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("Device:", device)

    n_values = parse_n_grid(args)
    print("Sample sizes:", n_values)

    if args.outdir:
        outdir = Path(args.outdir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if len(n_values) > 1:
            outdir = Path("outputs") / f"sivc_simulation_n_grid_{stamp}"
        else:
            outdir = Path("outputs") / f"sivc_simulation_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    print("Output directory:", outdir.resolve())

    with open(outdir / "simulation_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"resolved_n_values": n_values}, f, indent=2)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    all_rows: List[Dict[str, object]] = []
    all_alpha_rows: List[Dict[str, object]] = []
    all_curve_rows: List[Dict[str, object]] = []

    # Keep a copy of the originally supplied --n. We overwrite args.n inside the
    # loop so the rest of the existing simulation code can stay unchanged.
    original_n = int(args.n)

    for n_value in n_values:
        args.n = int(n_value)
        print("#" * 100)
        print(f"RUNNING SAMPLE SIZE n={args.n:,}")
        print("#" * 100)

        for scenario in scenarios:
            for r in range(args.n_repeats):
                rows, alpha_rows, curve_rows = run_one_scenario_repeat(scenario, r, args, outdir, device)
                all_rows.extend(rows)
                all_alpha_rows.extend(alpha_rows)
                all_curve_rows.extend(curve_rows)

                # Save incrementally after every repeat so work is not lost if interrupted.
                pd.DataFrame(all_rows).to_csv(outdir / "sivc_simulation_summary_all.csv", index=False)
                if all_alpha_rows:
                    pd.DataFrame(all_alpha_rows).to_csv(outdir / "sivc_simulation_alpha_recovery.csv", index=False)
                if all_curve_rows:
                    pd.DataFrame(all_curve_rows).to_csv(outdir / "sivc_simulation_beta_curves.csv", index=False)
                summarize(outdir)

    args.n = original_n

    print("#" * 100)
    print("FINAL SUMMARY")
    print("#" * 100)
    summarize(outdir)

if __name__ == "__main__":
    main()
