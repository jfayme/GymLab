"""GP-EI and random search on a lookup landscape (Section 11.4; M9 and the GP-EI effort of
Appendix D).

GP-EI follows the baseline table: BoTorch, batch qLogEI, Matérn 5/2 ARD on standardised
descriptors and conditions, batch 5 for Shields as in EDBO. The first batch is random. After
each batch the GP is refitted by maximum marginal likelihood on all observations so far (yield
standardised), and the next 5 designs are chosen by sequential greedy maximisation of qLogEI
over the designs not yet run. Random search draws batches of 5 without replacement.

The effort is the number of experiments until the best observed yield reaches 90% of the
landscape's maximum, counted in whole batches, and capped at ``BUDGET``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

BATCH = 5
BUDGET = 300
TARGET = 0.9


@dataclass(frozen=True)
class Run:
    strategy: str
    seed: int
    experiments: int  # to reach TARGET × max (BUDGET + BATCH if never reached)
    reached: bool
    fit_failures: int = 0  # GP hyperparameter fits that raised (counted, no longer silent)


def _goal(y: np.ndarray) -> float:
    return TARGET * float(np.max(y))


def random_search(y: np.ndarray, seed: int, truth: np.ndarray | None = None) -> Run:
    """``truth`` (optional): judge success on true yields while ``y`` is what is observed
    (noisy worlds, D-068); by default the observed landscape is also the judge, as in M9."""
    judge = y if truth is None else truth
    order = np.random.default_rng(np.random.SeedSequence([seed, 0xA5])).permutation(len(y))
    hits = np.flatnonzero(judge[order] >= _goal(judge))
    if hits.size == 0 or hits[0] >= BUDGET:
        return Run("random", seed, BUDGET + BATCH, False)
    return Run("random", seed, int(BATCH * (hits[0] // BATCH + 1)), True)


def gp_ei(x: np.ndarray, y: np.ndarray | None, seed: int, truth: np.ndarray | None = None,
          model: str = "default",
          observe: Callable[[list[int], int], np.ndarray] | None = None) -> Run:  # fmt: skip
    """GP-EI, batch 5, on the candidate pool ``x``.

    ``model``: "default" is BoTorch's standard SingleTaskGP (dimension-scaled lengthscale
    priors) on inputs scaled to [0, 1] over the pool; "legacy" is the bare Matérn 5/2 ARD
    kernel without priors on unscaled inputs used before D-073 (M9 of D-064, the dial study of
    D-068). ``observe(rows, round)``: readings of those pool rows in that round (noise that
    changes between rounds); without it, ``y`` holds one fixed reading per design."""
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from botorch.optim.optimize import optimize_acqf_discrete
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood

    if model not in ("default", "legacy"):
        raise ValueError(f"model must be 'default' or 'legacy', got {model!r}")
    if y is None and observe is None:
        raise ValueError("give the readings y or an observe function")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xE1]))
    judge = truth if truth is not None else y
    if judge is None:
        raise ValueError("success needs the true values (truth) when readings come from observe")
    goal = _goal(judge)
    n = len(judge)
    tx = torch.as_tensor(x, dtype=torch.float64)
    lo, hi = tx.min(dim=0).values, tx.max(dim=0).values
    bounds = torch.stack([lo, torch.where(hi > lo, hi, lo + 1.0)])  # constant columns: no scaling
    seen: dict[int, float] = {}

    def read(rows: list[int], round_index: int) -> None:
        vals = observe(rows, round_index) if observe is not None else y[rows]  # type: ignore[index]
        seen.update({r: float(v) for r, v in zip(rows, vals, strict=True)})

    chosen = [int(i) for i in rng.choice(n, BATCH, replace=False)]
    read(chosen, 0)
    failures, round_index = 0, 1
    while True:
        best = float(np.max(judge[chosen]))
        if best >= goal:
            return Run("gp_ei", seed, len(chosen), True, failures)
        if len(chosen) >= BUDGET:
            return Run("gp_ei", seed, BUDGET + BATCH, False, failures)
        train_x = tx[chosen]
        train_y = torch.as_tensor([seen[i] for i in chosen], dtype=torch.float64).unsqueeze(-1)
        if model == "legacy":
            kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=x.shape[1]))
            gp = SingleTaskGP(train_x, train_y, covar_module=kernel,
                              outcome_transform=Standardize(m=1))  # fmt: skip
        else:
            gp = SingleTaskGP(train_x, train_y,
                              input_transform=Normalize(d=x.shape[1], bounds=bounds),
                              outcome_transform=Standardize(m=1))  # fmt: skip
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        except Exception:  # the initial hyperparameters stay; counted in the record
            failures += 1
        rest = np.setdiff1d(np.arange(n), chosen)
        acq = qLogExpectedImprovement(gp, best_f=train_y.max())
        cand, _ = optimize_acqf_discrete(acq, q=BATCH, choices=tx[rest], unique=True)
        picked = [int(rest[np.flatnonzero((x[rest] == c.numpy()).all(axis=1))[0]]) for c in cand]
        read(picked, round_index)
        round_index += 1
        chosen += picked
