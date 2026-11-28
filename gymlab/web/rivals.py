"""Head-to-head AI rivals (Random Search & Lengthscale BO) and 2D Reaction Space Map for /play.

Bayesian Optimisation faithfully reproduces the fixed-feature geometric-prior GP from
``lengthscale_bo`` (``external/lengthscale_bo/{lengthscale.py, bo.py}``) in pure float64
NumPy + SciPy so it runs in milliseconds on Railway without PyTorch/BoTorch:

- Model-space normalisation onto ``[0, 1]^D`` (``pool_bounds`` / ``to_model_space``).
- Geometric length-scale prior ``ell_0 = D_bar / u*`` with ``u* = (1 + sqrt(3)) / sqrt(5)``
  for Matérn-5/2 and ``Gamma(a, a / ell_0)`` at ``cv = 0.3`` (``match_concentration``).
- Matérn-5/2 ARD kernel with NO outputscale (outcomes standardised via ``Standardize(1)``),
  constant mean, and Gaussian likelihood noise under ``LogNormal(-4, 1)`` floored at ``1e-4``.
- Exact marginal log-likelihood fitted via one L-BFGS-B run with analytic gradients starting
  from ``ell_0``, rolling back cleanly on numerical failure.
- Numerically stable analytic LogEI acquisition (Ament et al. 2023), extended to variable plate
  sizes ``q = 1..12`` via Kriging Believer fantasisation.

Standing-rule compliance:
- Never imports from ``external/`` or ``gymlab.worlds.truth``.
- During an active episode, rivals only call ``world.measure(...)`` (noisy readings) and their
  chosen recipes stay hidden. Final noiseless scores come solely from ``evaluator.finding``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import erfcx, ndtr

from gymlab.episode import runner
from gymlab.worlds.measurement import FAILED, LOD, OK

# Exact constants from lengthscale_bo (lengthscale.py, bo.py, settings.toml)
USTAR_MATERN52: float = float((1.0 + math.sqrt(3.0)) / math.sqrt(5.0))
PRIOR_CV: float = 0.3
MAX_GEOM_POINTS: int = 2000
NOISE_PRIOR_LOC: float = -4.0
NOISE_PRIOR_SCALE: float = 1.0
NOISE_FLOOR: float = 1e-4
NOISE_INIT: float = float(math.exp(-5.0))  # mode of LogNormal(-4, 1)
SQRT5: float = math.sqrt(5.0)
SQRT2: float = math.sqrt(2.0)
INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
LOG_2PI: float = math.log(2.0 * math.pi)

PLAY_MAX_BATCH: int = 12


@dataclass(frozen=True)
class GeomPrior:
    """Resolved geometric length-scale prior (``lengthscale_bo.lengthscale.Prior``)."""

    ell_0: float
    alpha: float  # Gamma concentration = 1 / cv^2
    rate: float  # Gamma rate = alpha / ell_0
    d_bar: float


def pool_bounds(features: np.ndarray) -> np.ndarray:
    """Per-column [lower, upper] bounds defining model space (``lengthscale.pool_bounds``)."""
    x = np.asarray(features, dtype=np.float64)
    lower, upper = x.min(axis=0), x.max(axis=0)
    return np.stack([lower, np.where(upper > lower, upper, lower + 1.0)])


def to_model_space(features: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map pool features into ``[0, 1]^D`` (``lengthscale.to_model_space``)."""
    x = np.asarray(features, dtype=np.float64)
    width = bounds[1] - bounds[0]
    return np.asarray((x - bounds[0]) / np.where(width > 0.0, width, 1.0), dtype=np.float64)


def geom_prior(x_model: np.ndarray, cv: float = PRIOR_CV) -> GeomPrior:
    """Compute ``ell_0 = D_bar / u*`` and ``Gamma(1/cv^2, 1/(cv^2 * ell_0))`` on model space."""
    n = x_model.shape[0]
    sample = x_model
    if n > MAX_GEOM_POINTS:
        rng = np.random.default_rng(0)
        sample = x_model[rng.choice(n, MAX_GEOM_POINTS, replace=False)]
    d_bar = float(pdist(sample).mean()) if len(sample) >= 2 else 1.0
    ell_0 = max(d_bar / USTAR_MATERN52, 1e-3)
    alpha = 1.0 / (cv * cv)
    return GeomPrior(ell_0=ell_0, alpha=alpha, rate=alpha / ell_0, d_bar=d_bar)


def card_feature_matrix(
    card: dict[str, Any],
    pool: pd.DataFrame,
    fwd_names: dict[str, dict[str, str]],
) -> tuple[np.ndarray, list[tuple[str, slice]]]:
    """Assemble the public feature matrix ``(N, D)`` strictly from the Experiment Card."""
    descs: dict[str, dict[str, dict[str, float]]] = card.get("descriptors") or {}
    blocks: list[np.ndarray] = []
    slices: list[tuple[str, slice]] = []
    col_start = 0

    for factor in card["factors"]:
        name = str(factor["name"])
        if descs.get(name):
            table = descs[name]
            dnames = sorted(next(iter(table.values())).keys())
            ren = fwd_names.get(name, {})
            mat = np.empty((len(pool), len(dnames)), dtype=np.float64)
            raw_col = pool[name].astype(str).tolist()
            for i, raw_lv in enumerate(raw_col):
                shown_lv = ren.get(raw_lv, raw_lv)
                row_d = table[shown_lv]
                for j, dn in enumerate(dnames):
                    mat[i, j] = float(row_d[dn])
            blocks.append(mat)
            slices.append((name, slice(col_start, col_start + len(dnames))))
            col_start += len(dnames)
        else:
            vals = pool[name].to_numpy(dtype=np.float64)[:, None]
            blocks.append(vals)
            slices.append((name, slice(col_start, col_start + 1)))
            col_start += 1

    return np.hstack(blocks), slices


# ---- Exact Matérn-5/2 ARD GP + Analytic LogEI (lengthscale_bo) -------------------------------


def _matern52_kernel(x1: np.ndarray, x2: np.ndarray, ls: np.ndarray) -> np.ndarray:
    """Matérn-5/2 ARD covariance matrix between ``x1 (n, D)`` and ``x2 (m, D)``."""
    r = cdist(x1 / ls, x2 / ls, metric="euclidean")
    s = SQRT5 * r
    return np.asarray((1.0 + s + (s * s) / 3.0) * np.exp(-s), dtype=np.float64)


def _neg_mll_and_grad(
    theta: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    prior: GeomPrior,
) -> tuple[float, np.ndarray]:
    """Negative log marginal likelihood + priors, and exact analytic gradient w.r.t. ``theta``.

    ``theta`` packs ``[log_ls (D), log_noise (1), mean (1)]``.
    """
    n, d = x.shape
    log_ls = theta[:d]
    log_noise = float(theta[d])
    mean = float(theta[d + 1])

    ls = np.exp(log_ls)
    noise = math.exp(log_noise)

    diff = (x[:, None, :] - x[None, :, :]) / ls[None, None, :]  # (n, n, D)
    diff2 = diff * diff
    r2 = np.sum(diff2, axis=-1)
    r = np.sqrt(np.maximum(r2, 0.0))
    s = SQRT5 * r
    exp_s = np.exp(-s)
    k_mat = (1.0 + s + (s * s) / 3.0) * exp_s
    c_mat = k_mat.copy()
    c_mat[np.diag_indices(n)] += noise + 1e-8

    try:
        chol = cho_factor(c_mat, lower=True)
    except np.linalg.LinAlgError:
        return 1e12, np.zeros_like(theta)

    err = y - mean
    alpha_vec = cho_solve(chol, err)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol[0]))))

    # Data log marginal likelihood
    lml = -0.5 * float(err @ alpha_vec) - 0.5 * log_det - 0.5 * n * LOG_2PI

    # Priors (matching GPyTorch ExactMarginalLogLikelihood: Gamma on ls, LogNormal on noise)
    lp_ls = float(np.sum((prior.alpha - 1.0) * log_ls - prior.rate * ls))
    lp_noise = -log_noise - 0.5 * ((log_noise - NOISE_PRIOR_LOC) / NOISE_PRIOR_SCALE) ** 2
    total = lml + lp_ls + lp_noise

    # Analytic gradient of total w.r.t. theta
    c_inv = cho_solve(chol, np.eye(n, dtype=np.float64))
    w_mat = np.outer(alpha_vec, alpha_vec) - c_inv  # (n, n)

    # dK / d(log_ls_k) = (5/3) * (1 + s) * exp(-s) * diff2[:, :, k]
    factor_mat = (5.0 / 3.0) * (1.0 + s) * exp_s * w_mat  # (n, n)
    grad_log_ls = 0.5 * np.einsum("ij,ijk->k", factor_mat, diff2)
    grad_log_ls += (prior.alpha - 1.0) - prior.rate * ls

    grad_log_noise = 0.5 * noise * float(np.trace(w_mat))
    grad_log_noise += -1.0 - (log_noise - NOISE_PRIOR_LOC) / (NOISE_PRIOR_SCALE**2)

    grad_mean = float(np.sum(alpha_vec))

    grad = np.empty_like(theta)
    grad[:d] = -grad_log_ls
    grad[d] = -grad_log_noise
    grad[d + 1] = -grad_mean
    return float(-total), grad


def _fit_gp(
    x_train: np.ndarray, y_std: np.ndarray, prior: GeomPrior
) -> tuple[np.ndarray, float, float, bool]:
    """Fit Matérn-5/2 ARD GP via one L-BFGS-B run from ``ell_0``, rolling back on failure."""
    d = x_train.shape[1]
    theta0 = np.empty(d + 2, dtype=np.float64)
    theta0[:d] = math.log(prior.ell_0)
    theta0[d] = math.log(NOISE_INIT)
    theta0[d + 1] = 0.0

    bounds = (
        [(math.log(1e-3), math.log(1e3))] * d
        + [(math.log(NOISE_FLOOR), math.log(10.0))]
        + [(-10.0, 10.0)]
    )
    try:
        res = minimize(
            _neg_mll_and_grad,
            theta0,
            args=(x_train, y_std, prior),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-9},
        )
        theta = res.x if np.all(np.isfinite(res.x)) else theta0
        # Verify Cholesky succeeds at final theta; roll back to theta0 if not
        ls_try = np.exp(theta[:d])
        noise_try = float(math.exp(float(theta[d])))
        k_try = _matern52_kernel(x_train, x_train, ls_try)
        k_try[np.diag_indices(len(x_train))] += noise_try + 1e-8
        cho_factor(k_try, lower=True)
        return ls_try, noise_try, float(theta[d + 1]), bool(res.success)
    except Exception:
        return np.full(d, prior.ell_0, dtype=np.float64), NOISE_INIT, 0.0, False


def _gp_posterior(
    x_train: np.ndarray,
    y_std: np.ndarray,
    x_cand: np.ndarray,
    ls: np.ndarray,
    noise: float,
    mean: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior predictive mean and latent std of the Matérn-5/2 ARD GP at ``x_cand``."""
    n = len(x_train)
    k_tt = _matern52_kernel(x_train, x_train, ls)
    k_tt[np.diag_indices(n)] += noise + 1e-8
    chol = cho_factor(k_tt, lower=True)
    alpha_vec = cho_solve(chol, y_std - mean)

    k_ct = _matern52_kernel(x_cand, x_train, ls)
    mu = mean + k_ct @ alpha_vec
    v = cho_solve(chol, k_ct.T)
    var = np.maximum(1.0 - np.sum(k_ct.T * v, axis=0), 1e-12)
    return np.asarray(mu, dtype=np.float64), np.asarray(np.sqrt(var), dtype=np.float64)


def log_expected_improvement(mu: np.ndarray, sd: np.ndarray, best_f: float) -> np.ndarray:
    """Numerically stable analytic LogEI (Ament et al. 2023 / BoTorch LogEI)."""
    safe_sd = np.maximum(sd, 1e-12)
    z = (mu - best_f) / safe_sd
    log_h = np.empty_like(z, dtype=np.float64)

    hi = z > -1.0
    if np.any(hi):
        zh = z[hi]
        h_val = zh * ndtr(zh) + INV_SQRT_2PI * np.exp(-0.5 * zh * zh)
        log_h[hi] = np.log(np.maximum(h_val, 1e-300))

    mid = (~hi) & (z >= -25.0)
    if np.any(mid):
        zm = z[mid]
        t = -zm / SQRT2
        bracket = INV_SQRT_2PI - 0.5 * (-zm) * erfcx(t)
        log_h[mid] = -(t * t) + np.log(np.maximum(bracket, 1e-300))

    lo = z < -25.0
    if np.any(lo):
        zl = z[lo]
        inv_z2 = 1.0 / (zl * zl)
        corr = np.maximum(1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2, 1e-12)
        log_h[lo] = -0.5 * zl * zl - 0.5 * LOG_2PI - 2.0 * np.log(-zl) + np.log(corr)

    return np.asarray(np.log(safe_sd) + log_h, dtype=np.float64)


def propose_bo_batch(
    x_model: np.ndarray,
    prior: GeomPrior,
    tried: list[int],
    obs_by_idx: dict[int, float],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[list[int], dict[str, float]]:
    """Select ``batch_size`` unsampled candidates via ``lengthscale_bo`` + Kriging Believer."""
    n_pool = len(x_model)
    mask = np.ones(n_pool, dtype=bool)
    if tried:
        mask[tried] = False
    remaining = np.flatnonzero(mask)
    k = min(batch_size, len(remaining))
    if k == 0:
        return [], {"ell_0": round(prior.ell_0, 4)}

    # Initial design before GP has >= 2 valid observations (same as lengthscale_bo n_init)
    if len(obs_by_idx) < 2:
        picked = [int(i) for i in rng.choice(remaining, size=k, replace=False)]
        return picked, {"ell_0": round(prior.ell_0, 4)}

    train_idx = list(obs_by_idx.keys())
    y_raw = np.array([obs_by_idx[i] for i in train_idx], dtype=np.float64)
    y_mean = float(y_raw.mean())
    y_sd = float(y_raw.std(ddof=1)) if len(y_raw) > 1 else 1.0
    if not math.isfinite(y_sd) or y_sd < 1e-6:
        y_sd = 1.0
    y_std = (y_raw - y_mean) / y_sd

    x_tr = x_model[train_idx]
    ls, noise, mean, ok = _fit_gp(x_tr, y_std, prior)
    ell_mean = float(np.exp(np.mean(np.log(ls))))
    diag = {
        "ell_0": round(prior.ell_0, 4),
        "ell_mean": round(ell_mean, 4),
        "noise": round(noise, 5),
        "fit_ok": 1.0 if ok else 0.0,
    }

    # Sequential LogEI with Kriging Believer fantasisation for batches q = 1..12
    picked_batch: list[int] = []
    cur_x = x_tr
    cur_y = y_std
    cand_pool = remaining.copy()
    for _ in range(k):
        mu, sd = _gp_posterior(cur_x, cur_y, x_model[cand_pool], ls, noise, mean)
        scores = log_expected_improvement(mu, sd, best_f=float(np.max(cur_y)))
        best_pos = int(np.argmax(scores))
        chosen_idx = int(cand_pool[best_pos])
        picked_batch.append(chosen_idx)
        if len(picked_batch) < k:
            cur_x = np.vstack([cur_x, x_model[chosen_idx : chosen_idx + 1]])
            cur_y = np.append(cur_y, float(mu[best_pos]))
            cand_pool = np.delete(cand_pool, best_pos)

    return picked_batch, diag


# ---- Public 2D Reaction Space Map (purely from Experiment Card) ------------------------------


def _deoverlap_2d(pts: np.ndarray, min_dist: float = 0.011) -> np.ndarray:
    """Gentle deterministic spread so no two of the 1,728 reactions sit on the exact same pixel."""
    out = pts.copy()
    # Normalise to [0, 1]^2 first
    for axis in (0, 1):
        lo, hi = float(out[:, axis].min()), float(out[:, axis].max())
        out[:, axis] = (out[:, axis] - lo) / max(hi - lo, 1e-9)

    # Group near-identical projected points into tiny golden-angle spirals (fast, O(N log N))
    cell = max(min_dist, 1e-4)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(out):
        key = (round(float(x) / cell), round(float(y) / cell))
        buckets.setdefault(key, []).append(idx)

    golden = math.pi * (3.0 - math.sqrt(5.0))
    for idxs in buckets.values():
        if len(idxs) <= 1:
            continue
        for rank, idx in enumerate(idxs):
            if rank == 0:
                continue
            rad = min_dist * 0.48 * math.sqrt(rank)
            ang = rank * golden
            out[idx, 0] += rad * math.cos(ang)
            out[idx, 1] += rad * math.sin(ang)

    # Final rescale into comfortable margin [0.04, 0.96]^2
    for axis in (0, 1):
        lo, hi = float(out[:, axis].min()), float(out[:, axis].max())
        out[:, axis] = 0.04 + 0.92 * (out[:, axis] - lo) / max(hi - lo, 1e-9)
    return out


def build_space_map(
    ep: runner.Episode,
    card: dict[str, Any],
    levels: dict[str, list[str]],
) -> dict[str, Any]:
    """Build the 2D reaction space coordinates from public descriptors only (zero truth leakage)."""
    _, pool = runner.config_and_pool(ep.config_name)
    fwd, _ = runner.name_maps(ep)
    x_raw, slices = card_feature_matrix(card, pool, fwd)

    # Block-equalised PCA so all 5 factors shape the 2D landscape readably
    weights = {
        "ligand": 1.35,
        "base": 0.90,
        "solvent": 0.90,
        "concentration": 0.65,
        "temperature": 0.65,
    }
    weighted_parts = []
    for name, sl in slices:
        blk = x_raw[:, sl]
        blk = blk - blk.mean(axis=0, keepdims=True)
        norm = float(np.sqrt(np.mean(np.sum(blk * blk, axis=1))))
        if norm > 1e-12:
            blk = blk / norm
        weighted_parts.append(blk * weights.get(name, 0.8))
    x_bal = np.hstack(weighted_parts)

    u, s_vals, _ = np.linalg.svd(x_bal, full_matrices=False)
    coords = u[:, :2] * s_vals[:2]
    # Deterministic sign convention
    for axis in (0, 1):
        piv = int(np.argmax(np.abs(coords[:, axis])))
        if coords[piv, axis] < 0:
            coords[:, axis] *= -1.0
    coords = _deoverlap_2d(coords)

    # Build lookup index per factor matching `levels` (shown/anonymised names!)
    fnames = [str(f["name"]) for f in card["factors"]]
    idx_maps: dict[str, dict[str, int]] = {
        fn: {str(lv): i for i, lv in enumerate(levels[fn])} for fn in fnames
    }
    points: list[list[Any]] = []
    for i in range(len(pool)):
        row_pt: list[Any] = [round(float(coords[i, 0]), 4), round(float(coords[i, 1]), 4)]
        for fn in fnames:
            raw_v = str(pool[fn].iloc[i])
            shown_v = fwd.get(fn, {}).get(raw_v, raw_v)
            # Match continuous formatting cleanly (e.g. 90 vs 90.0)
            if shown_v not in idx_maps[fn]:
                fv = float(pool[fn].iloc[i])
                matched = next(
                    (k for k, v in enumerate(levels[fn]) if abs(float(v) - fv) < 1e-6),
                    0,
                )
                row_pt.append(matched)
            else:
                row_pt.append(idx_maps[fn][shown_v])
        points.append(row_pt)

    var_total = float(np.sum(s_vals * s_vals))
    var_pct = (
        [round(100.0 * float(s_vals[j] ** 2) / var_total, 1) for j in range(min(2, len(s_vals)))]
        if var_total > 0
        else [0.0, 0.0]
    )
    return {
        "n": len(pool),
        "factors": fnames,
        "levels": levels,
        "variance_pct": var_pct,
        "points": points,  # [x, y, f0_idx, f1_idx, f2_idx, f3_idx, f4_idx]
    }


# ---- Rival Execution & Persistent Cache ------------------------------------------------------


def _rival_path(data_dir: Path, episode_id: str) -> Path:
    return data_dir / "rivals" / f"{episode_id}.json"


def _measure_indices(
    ep: runner.Episode, pool: pd.DataFrame, indices: list[int], round_index: int
) -> list[dict[str, Any]]:
    df = pool.iloc[indices].reset_index(drop=True)
    obs = runner.world_of(ep).measure(df, round_index=round_index)
    out: list[dict[str, Any]] = []
    for v, s in zip(obs.value, obs.status, strict=True):
        if s == OK:
            out.append({"status": "ok", "value": round(float(v), 2)})
        elif s == LOD:
            out.append({"status": "< LOD", "value": None})
        elif s == FAILED:
            out.append({"status": "failed", "value": None})
        else:
            out.append({"status": str(s), "value": None})
    return out


def _empty_state(ell_0: float) -> dict[str, Any]:
    return {
        "random": {"rounds": [], "score": None},
        "bo": {"rounds": [], "score": None, "ell_0": round(ell_0, 4)},
    }


def sync_rivals(data_dir: Path, ep: runner.Episode) -> dict[str, Any]:
    """Advance Random Search & Lengthscale BO to match ``ep.rounds`` exactly and cache to disk."""
    cfg, pool = runner.config_and_pool(ep.config_name)
    card = runner.public_card(ep)
    fwd, _ = runner.name_maps(ep)
    x_raw, _ = card_feature_matrix(card, pool, fwd)
    x_model = to_model_space(x_raw, pool_bounds(x_raw))
    prior = geom_prior(x_model)

    path = _rival_path(data_dir, ep.id)
    state: dict[str, Any] = _empty_state(prior.ell_0)
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "random" in loaded and "bo" in loaded:
                state = loaded
        except (OSError, json.JSONDecodeError):
            state = _empty_state(prior.ell_0)

    human_batches = [len(r["designs"]) for r in ep.rounds]
    dirty = False

    # 1. Sync Random Search rival (deterministic stream from episode seed)
    r_rounds: list[dict[str, Any]] = state["random"]["rounds"]
    r_batches = [len(r["indices"]) for r in r_rounds]
    if r_batches != human_batches[: len(r_batches)]:
        r_rounds = []
        state["random"]["rounds"] = r_rounds
        state["random"]["score"] = None
        dirty = True
    if len(r_rounds) < len(human_batches):
        rng_rand = np.random.default_rng(np.random.SeedSequence([ep.seed, 0xA510]))
        perm = rng_rand.permutation(len(pool)).tolist()
        cursor = sum(len(r["indices"]) for r in r_rounds)
        for r_idx in range(len(r_rounds), len(human_batches)):
            k = human_batches[r_idx]
            picked = [int(x) for x in perm[cursor : cursor + k]]
            cursor += k
            obs = _measure_indices(ep, pool, picked, round_index=r_idx)
            r_rounds.append({"round": r_idx + 1, "indices": picked, "observations": obs})
        state["random"]["score"] = None
        dirty = True

    # 2. Sync Lengthscale BO rival (geom Matérn-5/2 ARD + LogEI + Kriging Believer)
    b_rounds: list[dict[str, Any]] = state["bo"]["rounds"]
    b_batches = [len(r["indices"]) for r in b_rounds]
    if b_batches != human_batches[: len(b_batches)]:
        b_rounds = []
        state["bo"]["rounds"] = b_rounds
        state["bo"]["score"] = None
        dirty = True
    if len(b_rounds) < len(human_batches):
        tried: list[int] = []
        obs_by_idx: dict[int, float] = {}
        for prev in b_rounds:
            for idx, o in zip(prev["indices"], prev["observations"], strict=True):
                tried.append(int(idx))
                if o["status"] == "ok" and o["value"] is not None:
                    obs_by_idx[int(idx)] = float(o["value"])
                elif o["status"] == "< LOD":
                    obs_by_idx[int(idx)] = 0.0

        for r_idx in range(len(b_rounds), len(human_batches)):
            k = human_batches[r_idx]
            rng_bo = np.random.default_rng(np.random.SeedSequence([ep.seed, 0xB010, r_idx]))
            picked, diag = propose_bo_batch(x_model, prior, tried, obs_by_idx, k, rng_bo)
            obs = _measure_indices(ep, pool, picked, round_index=r_idx)
            b_rounds.append(
                {
                    "round": r_idx + 1,
                    "indices": picked,
                    "observations": obs,
                    "diag": diag,
                }
            )
            for idx, o in zip(picked, obs, strict=True):
                tried.append(int(idx))
                if o["status"] == "ok" and o["value"] is not None:
                    obs_by_idx[int(idx)] = float(o["value"])
                elif o["status"] == "< LOD":
                    obs_by_idx[int(idx)] = 0.0
        state["bo"]["ell_0"] = round(prior.ell_0, 4)
        state["bo"]["score"] = None
        dirty = True

    # 3. When episode finishes, score both rivals with evaluator.finding (never imports truth)
    if ep.finished:
        from gymlab.evaluator.finding import finding

        world = runner.world_of(ep)
        for key in ("random", "bo"):
            if state[key].get("score") is None:
                idxs = [int(i) for r in state[key]["rounds"] for i in r["indices"]]
                batches = [len(r["indices"]) for r in state[key]["rounds"]]
                df = (
                    pool.iloc[idxs].reset_index(drop=True)
                    if idxs
                    else pd.DataFrame(columns=list(pool.columns))
                )
                state[key]["score"] = finding(world, df, batches=batches, budget=cfg.card.budget)
                dirty = True

    if dirty or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    return state


def public_rivals_view(ep: runner.Episode, state: dict[str, Any]) -> dict[str, Any]:
    """What the player may see of the race (no rival designs or true scores until finished)."""
    from gymlab.evaluator.finding import top5_coverage

    _, pool = runner.config_and_pool(ep.config_name)
    world = runner.world_of(ep)

    # Human player's aggregate top-5% coverage (no threshold or per-vial truth revealed)
    human_designs = [d for r in ep.rounds for d in r["designs"]]
    human_df = (
        pd.DataFrame(human_designs, columns=list(pool.columns))
        if human_designs
        else pd.DataFrame(columns=list(pool.columns))
    )
    human_cov = top5_coverage(world, human_df)
    human_curve: list[float] = []
    h_best: float | None = None
    for r in ep.rounds:
        for o in r["observations"]:
            if o["status"] == "ok" and o["value"] is not None:
                v = float(o["value"])
                h_best = v if h_best is None else max(h_best, v)
            human_curve.append(round(h_best, 2) if h_best is not None else 0.0)
    human_auc = round(float(np.mean(human_curve)), 1) if human_curve else None

    out: dict[str, Any] = {
        "you": {
            "name": "You",
            "n_runs": len(human_designs),
            "best_measured": round(h_best, 1) if h_best is not None else None,
            "auc": human_auc,
            "top5_hits": human_cov["hits"],
            "top5_total": human_cov["pool_top5"],
            "top5_pct": human_cov["coverage_pct"],
            "top5_curve": human_cov["curve"],
        }
    }
    labels = {
        "bo": "Bayesian Optimisation",
        "random": "Random Search",
    }
    for key in ("bo", "random"):
        r_list = state[key]["rounds"]
        curve: list[float] = []
        best: float | None = None
        ok_n = lod_n = fail_n = 0
        runs_review: list[dict[str, Any]] = []
        all_idxs: list[int] = []
        run_no = 0
        for r in r_list:
            for idx, o in zip(r["indices"], r["observations"], strict=True):
                run_no += 1
                all_idxs.append(int(idx))
                st = str(o["status"])
                val = float(o["value"]) if st == "ok" and o["value"] is not None else None
                if st == "ok" and val is not None:
                    ok_n += 1
                    best = val if best is None else max(best, val)
                elif st == "< LOD":
                    lod_n += 1
                else:
                    fail_n += 1
                curve.append(round(best, 2) if best is not None else 0.0)
                if ep.finished:
                    runs_review.append(
                        {
                            "run": run_no,
                            "round": int(r["round"]),
                            "idx": int(idx),
                            "status": st,
                            "value": val,
                        }
                    )

        r_df = (
            pool.iloc[all_idxs].reset_index(drop=True)
            if all_idxs
            else pd.DataFrame(columns=list(pool.columns))
        )
        r_cov = top5_coverage(world, r_df)
        entry: dict[str, Any] = {
            "name": labels[key],
            "n_runs": run_no,
            "best_measured": round(best, 1) if best is not None else None,
            "auc": round(float(np.mean(curve)), 1) if curve else None,
            "curve": curve,
            "top5_hits": r_cov["hits"],
            "top5_total": r_cov["pool_top5"],
            "top5_pct": r_cov["coverage_pct"],
            "top5_curve": r_cov["curve"],
            "ok": ok_n,
            "lod": lod_n,
            "failed": fail_n,
        }
        if ep.finished:
            entry["score"] = state[key].get("score")
            entry["runs"] = runs_review
        out[key] = entry
    return out
