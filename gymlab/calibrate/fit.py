"""NUTS fits with the acceptance diagnostics of Section 6.5.

NUTS through NumPyro (PyMC's model compiled to JAX; the C backend is unavailable here, D-012):
4 chains, 1,000 tuning and 1,000 kept draws, target_accept 0.99 (the plan's 0.9 and 0.95
left divergences in the SBC, D-036). If a fit fails only on effective sample size, it is run
once more with twice the draws ("raise if effective sample size is short", Section 6.5).
A fit is accepted only if R̂ ≤ 1.01 for every parameter, bulk and tail ESS ≥ 400, there are
zero divergences and E-BFMI > 0.3. A fit that fails is reported, not used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import arviz as az
import pymc as pm

from gymlab.calibrate.guard import DataGuard
from gymlab.calibrate.model import ModelSpec, build_model
from gymlab.calibrate.priors import PriorSpec
from gymlab.worlds.design import Encoded

RHAT_MAX = 1.01
ESS_MIN = 400
EBFMI_MIN = 0.3
# A version 3 fit that fails narrowly is refitted once at double length (PI, D-080): in Arm B,
# 70 of 109 rejected fits had R-hat at most 1.02 and at most two divergences.
NEAR_RHAT_MAX = 1.05
NEAR_DIVERGENCES_MAX = 2


@dataclass(frozen=True)
class Diagnostics:
    rhat_max: float
    ess_bulk_min: float
    ess_tail_min: float
    divergences: int
    ebfmi_min: float

    @property
    def ess_short(self) -> bool:
        return self.ess_bulk_min < ESS_MIN or self.ess_tail_min < ESS_MIN

    @property
    def only_ess_short(self) -> bool:
        return (self.ess_short and self.rhat_max <= RHAT_MAX and self.divergences == 0
                and self.ebfmi_min > EBFMI_MIN)  # fmt: skip

    @property
    def near_miss(self) -> bool:
        """Rejected, but narrowly: R-hat at most 1.05 and at most two divergences (D-080)."""
        return (not self.accepted and self.rhat_max <= NEAR_RHAT_MAX
                and self.divergences <= NEAR_DIVERGENCES_MAX)  # fmt: skip

    @property
    def accepted(self) -> bool:
        return (self.rhat_max <= RHAT_MAX and self.ess_bulk_min >= ESS_MIN
                and self.ess_tail_min >= ESS_MIN and self.divergences == 0
                and self.ebfmi_min > EBFMI_MIN)  # fmt: skip


def free_variables(model: pm.Model) -> list[str]:
    return [v.name for v in model.free_RVs]


def diagnose(idata: Any, names: list[str], exact: bool = False) -> Diagnostics:
    """``exact`` (version 3, D-075): R̂ and ESS unrounded, so "R̂ ≤ 1.01" means what it says
    (rounded to two decimals it accepted up to 1.0149; D-061)."""
    summary = az.summary(idata, var_names=names, kind="diagnostics",
                         round_to="none" if exact else 2)  # fmt: skip
    return Diagnostics(
        rhat_max=float(summary["r_hat"].max()),
        ess_bulk_min=float(summary["ess_bulk"].min()),
        ess_tail_min=float(summary["ess_tail"].min()),
        divergences=int(idata.sample_stats["diverging"].values.sum()),
        ebfmi_min=float(np.min(az.bfmi(idata))),  # type: ignore[no-untyped-call]
    )


def fit(
    spec: ModelSpec,
    priors: PriorSpec,
    guard: DataGuard,
    rows: list[int],
    enc: Encoded,
    y: np.ndarray,
    seed: int,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.99,
    progressbar: bool = False,
    retry_short_ess: bool = True,
    refit_near_miss: bool = True,
    initvals: dict[str, Any] | None = None,
    pointwise: bool = False,
    train: np.ndarray | None = None,
) -> tuple[Any, Diagnostics]:
    """Fit the calibration rows ``rows`` (encoded as ``enc``, outcomes ``y``) by NUTS.

    ``pointwise`` adds each row's log-likelihood as the ``log_likelihood`` group (PSIS-LOO).
    ``train`` (boolean mask over ``rows``) fits only those rows; every row's log-likelihood is
    recorded, so the held-out rows can be scored (k-fold cross-validation). Held-out rows are
    calibration rows too: the guard checks all of them.
    """
    guard.check_fit_rows(rows)
    if len(rows) != enc.z.shape[0] or len(rows) != len(y):
        raise ValueError("rows, encoded designs and outcomes must have the same length")
    model = build_model(spec, priors, enc, y=y, pointwise=pointwise, train=train)
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept,
                          initvals=initvals,
                          random_seed=seed, nuts_sampler="numpyro", progressbar=progressbar,
                          compute_convergence_checks=False)  # fmt: skip
    diag = diagnose(idata, free_variables(model), exact=spec.protocol_version >= 3)
    if spec.protocol_version >= 3 and refit_near_miss and diag.near_miss:
        # D-080: one refit with twice the tuning and kept draws, judged by the same rule
        with model:
            idata = pm.sample(draws=2 * draws, tune=2 * tune, chains=chains,
                              target_accept=target_accept, initvals=initvals,
                              random_seed=seed + 1, nuts_sampler="numpyro",
                              progressbar=progressbar,
                              compute_convergence_checks=False)  # fmt: skip
        diag = diagnose(idata, free_variables(model), exact=True)
        idata.attrs["gymlab_retry"] = "refitted at double length after a near miss (D-080)"
    elif retry_short_ess and diag.only_ess_short:
        with model:
            idata = pm.sample(draws=2 * draws, tune=tune, chains=chains,
                              target_accept=target_accept, random_seed=seed + 1,
                              nuts_sampler="numpyro", progressbar=progressbar,
                              compute_convergence_checks=False)  # fmt: skip
        diag = diagnose(idata, free_variables(model), exact=spec.protocol_version >= 3)
        idata.attrs["gymlab_retry"] = "doubled draws after short ESS"
    if pointwise or train is not None:
        idata.add_groups(log_likelihood=idata.posterior[["loglik"]].rename({"loglik": "y"}))
    _release_compiled()
    return idata, diag


def _release_compiled() -> None:
    """Each fit compiles a new JAX program; without this a long-running worker grows by a few
    hundred megabytes per fit (seen in the SBC)."""
    import gc

    import jax

    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
