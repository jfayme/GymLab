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


def gp_ei(x: np.ndarray, y: np.ndarray, seed: int, truth: np.ndarray | None = None) -> Run:
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim.optimize import optimize_acqf_discrete
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xE1]))
    judge = y if truth is None else truth
    goal = _goal(judge)
    tx = torch.as_tensor(x, dtype=torch.float64)
    chosen = list(rng.choice(len(y), BATCH, replace=False))
    while True:
        best = float(np.max(judge[chosen]))
        if best >= goal:
            return Run("gp_ei", seed, len(chosen), True)
        if len(chosen) >= BUDGET:
            return Run("gp_ei", seed, BUDGET + BATCH, False)
        train_x = tx[chosen]
        train_y = torch.as_tensor(y[chosen], dtype=torch.float64).unsqueeze(-1)
        kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=x.shape[1]))
        model = SingleTaskGP(train_x, train_y, covar_module=kernel,
                             outcome_transform=Standardize(m=1))  # fmt: skip
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        except Exception:  # a failed fit keeps the initial hyperparameters
            pass
        rest = np.setdiff1d(np.arange(len(y)), chosen)
        acq = qLogExpectedImprovement(model, best_f=train_y.max())
        cand, _ = optimize_acqf_discrete(acq, q=BATCH, choices=tx[rest], unique=True)
        picked = [int(rest[np.flatnonzero((x[rest] == c.numpy()).all(axis=1))[0]]) for c in cand]
        chosen += picked
