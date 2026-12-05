"""Dials (EXECUTION_PLAN.md, Section 9.1): numbers in [0, 1]; at 0 the world is the calibrated
draw. Implemented: ``sparsity`` (D-048), and the plan's ``noise``, ``roughness``, ``alignment``
and ``hidden`` (hidden phenomenon) dials, brought forward from Phase 3 (P3.1) at the PI's request
(D-067). The hidden phenomenon has one operator so far, the parallel pathway; the plan's other
hidden-phenomenon operator, the role switch, comes with the operator library (Section 9.2).

**Sparsity** sets how skewed the yield landscape is towards low yields: the share of the
candidate pool that is inactive (true yield below ``Y_CUT``, the Sigman y-cut of 10%). Real
screening sets range from well distributed to heavily skewed (Haas, Kalyani and Sigman, Sci.
Adv. 11, eadt3013 (2025), p. 2 and Fig. 1B), and a sparse-hit landscape asks different things
of an agent (exploration with little signal).

It acts on the chemistry, not on the reported numbers: the design-dependent part of ln k′_cat
(descriptor slopes, matching terms and per-level and per-pair effects) is stretched about the
most active design by a factor s ≥ 1,

    ln k′_cat,i  →  α + u_max + s · (u_i − u_max),     u_i = ln k′_cat,i − (α + condition terms),

so the fastest catalyst system keeps its rate and every other system becomes less active (larger
differences between catalysts, as in sparse real screens). No rate rises anywhere, so no yield
rises and the inactive share grows monotonically with s. Temperature and concentration effects,
the side and deactivation processes and the gates are untouched, so activation energies stay
physical. The dial maps to a target inactive share, base + dial · (``MAX_SHARE`` − base), and s
is found by bisection, capped at ``S_MAX``.

Cost, stated plainly: the fastest system is not always the best-yielding one (a side reaction or
the gate can compete there), so the optimum y* can fall. On ten prior worlds at dial 1 it fell
from 59 to 37 and from 78 to 47 in two, by 1 to 13 points in five, and not at all in three. y*
is recomputed for the dialled world, so regret stays fair. Anchoring on the yield optimum instead
was tried and rejected: faster systems then gain activity, the optimum moves and rises (59 to 85,
68 to 100), the share stops being monotone and the target was missed in 7 of 10 worlds. A
transform of the reported yields would keep every ranking and was rejected too (D-048).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from gymlab.kinetics.rates import LFER
from gymlab.worlds.design import Encoded
from gymlab.worlds.params import ParallelPathway, RoughField, WorldParams
from gymlab.worlds.truth import field_inputs, log_rate_constants, true_yield

Y_CUT = 10.0  # percent-yield default; make_world passes 10% of the configuration's range
MAX_SHARE = 0.9
S_MAX = 4.0
BISECTIONS = 30
# The plan's dials (Section 9.1), brought forward from Phase 3 at the PI's request (D-067), and
# sparsity (D-048). Applied in this order; each draws from its own seeded stream.
KNOWN = ("sparsity", "noise", "roughness", "alignment", "hidden", "substrate")

# Noise (Section 9.1; constants the plan leaves open are recorded in D-067)
T_DF = 3.0  # Student-t₃ relative errors
REL_GAIN = 4.0  # σ_rel × (1 + 4·dial)
ROUND_SD = 4.0  # yield %, per-round offset sd at dial 1
DRIFT_SD = 1.5  # yield % per round, random-walk step sd at dial 1
FAIL_GAIN = 0.10  # p_fail + 0.10·dial
CEILING_AT_1 = 0.7  # detector ceiling as a share of y_max at dial 1 (applies above 0.5)
PROCESS_SD = 0.4  # sd of per-run shifts of ln k′ at dial 1
# Roughness
RFF_K = 512  # random Fourier features
ELL0 = (1.5, 0.5)  # two length scales (standardised units), shortened by 70% at dial 1
A_MAX = 1.5  # amplitude on ln k′ at dial 1 (a₀ = the calibrated residual scale)
NU = 1.5  # Matérn ν = 3/2
SHARED_FIELD = False  # independent fields on turnover and side reaction, as the plan says
TOP = 0.9  # near-best: true yield at least 90% of the pool's best (M9's target)
SHIFT_MIN = -8.0  # lowest constant shift of ln k′_cat when restoring the near-best count
# Hidden phenomenon: parallel pathway (Section 9.2 ranges)
SHARE_RANGE = (0.10, 0.60)  # rate share at the design centre, from dial 0+ to 1
BETA_RANGE = (0.75, 1.5)  # |β| of the new pathway's two slopes


def _scaled(params: WorldParams, s: float, u_max: float) -> WorldParams:
    cat = params.process_index("cat")
    lf = params.lfer
    alpha = np.asarray(lf.alpha, dtype=float).copy()
    beta = np.asarray(lf.beta, dtype=float).copy()
    gamma = np.asarray(lf.gamma, dtype=float).copy()
    alpha[cat] += (1.0 - s) * u_max
    beta[cat] *= s
    if gamma.size:
        gamma[cat] *= s
    level = {}
    for f, e in params.level_effects.items():
        e2 = np.asarray(e, dtype=float).copy()
        e2[:, cat] *= s
        level[f] = e2
    pair = {}
    for k, e in params.pair_effects.items():
        e2 = np.asarray(e, dtype=float).copy()
        e2[:, :, cat] *= s
        pair[k] = e2
    lfer = LFER(alpha=np.asarray(alpha, dtype=np.float64), beta=np.asarray(beta, dtype=np.float64),
                gamma=np.asarray(gamma, dtype=np.float64),
                order=np.asarray(lf.order, dtype=np.float64),
                energy=np.asarray(lf.energy, dtype=np.float64))  # fmt: skip
    return replace(params, lfer=lfer, level_effects=level, pair_effects=pair)


def design_part(params: WorldParams, pool: Encoded) -> np.ndarray:
    """u_i: the design-dependent part of ln k′_cat (descriptors, matching, residual effects)."""
    cat = params.process_index("cat")
    full = log_rate_constants(params, pool)[:, cat]
    bare = _scaled(params, 0.0, 0.0)  # every design-dependent term of cat set to zero
    return np.asarray(full - log_rate_constants(bare, pool)[:, cat])


def inactive_share(params: WorldParams, pool: Encoded, y_cut: float = Y_CUT) -> float:
    return float(np.mean(true_yield(params, pool) < y_cut))


def apply_sparsity(
    params: WorldParams, pool: Encoded, dial: float, y_cut: float = Y_CUT
) -> tuple[WorldParams, dict[str, float]]:
    if not 0.0 <= dial <= 1.0:
        raise ValueError(f"sparsity dial must be in [0, 1], got {dial}")
    base = inactive_share(params, pool, y_cut)
    if dial == 0.0:
        return params, {"s": 1.0, "inactive_share": base, "target": base}
    target = base + dial * (MAX_SHARE - base)
    u_max = float(np.max(design_part(params, pool)))
    lo, hi = 1.0, S_MAX
    if inactive_share(_scaled(params, hi, u_max), pool, y_cut) <= target:
        s = hi
    else:
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if inactive_share(_scaled(params, mid, u_max), pool, y_cut) < target:
                lo = mid
            else:
                hi = mid
        s = hi
    out = _scaled(params, s, u_max)
    return out, {"s": s, "inactive_share": inactive_share(out, pool, y_cut), "target": target}


def _rng(seed: int, k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, 9100 + k]))


def apply_noise(params: WorldParams, dial: float) -> WorldParams:
    """Noisier measurement (Section 9.1): Student-t₃ relative errors scaled ×(1 + 4·dial),
    per-round offsets, drift across rounds, per-run process noise on ln k′, more failed runs
    and, above 0.5, a detector ceiling. The true landscape does not change."""
    n = params.noise
    ceiling = n.y_max * (1.0 - (1.0 - CEILING_AT_1) * (dial - 0.5) / 0.5) if dial > 0.5 else None
    gain = 1.0 + REL_GAIN * dial
    bounded = n.form == "bounded"  # the bounded form scales σ_tot (D-075)
    noise = replace(n, t_df=T_DF, sigma_abs=n.sigma_abs * (gain if bounded else 1.0),
                    sigma_rel=n.sigma_rel * (1.0 if bounded else gain),
                    round_sd=ROUND_SD * dial, drift_sd=DRIFT_SD * dial,
                    process_sd=PROCESS_SD * dial, p_fail=n.p_fail + FAIL_GAIN * dial,
                    ceiling=ceiling)  # fmt: skip
    return replace(params, noise=noise)


def residual_part(params: WorldParams, pool: Encoded) -> np.ndarray:
    """(D, P) residual part of ln k′: per-level, per-pair effects and any roughness field."""
    bare = replace(params, level_effects={}, pair_effects={}, roughness=None)
    return np.asarray(log_rate_constants(params, pool) - log_rate_constants(bare, pool))


def mechanistic_share_with_conditions(params: WorldParams, pool: Encoded) -> float:
    """Share of the variance of ln k′_cat over the pool explained by the mechanistic terms
    (descriptors, conditions, gates aside), Section 9.1's world-level check."""
    cat = params.process_index("cat")
    full = log_rate_constants(params, pool)[:, cat]
    mech = full - residual_part(params, pool)[:, cat]
    vm, vr = float(np.var(mech)), float(np.var(full - mech))
    return vm / (vm + vr) if vm + vr > 0 else 1.0


def apply_roughness(params: WorldParams, pool: Encoded, dial: float, seed: int) -> WorldParams:
    """A rougher landscape (Section 9.1): a seeded Matérn-3/2 field over descriptors and
    conditions (random Fourier features at two length scales, shortened by up to 70%) added to
    ln k′_cat and ln k′_side, raising the residual amplitude from its calibrated value a₀
    towards A_MAX; and extra per-level and per-pair effects scaled the same way."""
    rng = _rng(seed, 1)
    cat, side = params.process_index("cat"), params.process_index("side")
    a0 = float(np.std(residual_part(params, pool)[:, cat]))
    add = dial * max(A_MAX - a0, 0.0)
    x = field_inputs(pool)
    centre, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    d_in, half = x.shape[1], RFF_K // 2
    ell = np.repeat(np.asarray(ELL0) * (1.0 - 0.7 * dial), half)
    z = rng.normal(size=(RFF_K, d_in))
    u = rng.chisquare(2 * NU, size=RFF_K)
    omega = z / ell[:, None] * np.sqrt(2 * NU / u)[:, None]  # Matérn spectral density
    phase = rng.uniform(0.0, 2.0 * np.pi, size=RFF_K)
    weight = rng.normal(size=(RFF_K, len(params.processes)))
    if SHARED_FIELD:  # turnover and side reaction share an intermediate (D-034): one field
        weight[:, side] = weight[:, cat]
    amp = np.zeros(len(params.processes))
    amp[[cat, side]] = add
    field = RoughField(omega=omega, phase=phase, weight=weight, amp=amp, centre=centre,
                       scale=scale)  # fmt: skip
    # extra per-level and per-pair effects on cat and side, sd add/2 each
    names = list(pool.component_names)
    n_lv = {f: int(pool.level_index[:, i].max()) + 1 for i, f in enumerate(names)}
    mask = np.zeros(len(params.processes))
    mask[[cat, side]] = 1.0

    def draw(shape: tuple[int, ...]) -> np.ndarray:
        e = rng.normal(0.0, add / 2, size=(*shape, len(params.processes))) * mask
        if SHARED_FIELD:
            e[..., side] = e[..., cat]
        return e

    level = {f: np.asarray(e, dtype=float).copy() for f, e in params.level_effects.items()}
    for f in names:
        extra = draw((n_lv[f],))
        level[f] = level.get(f, np.zeros_like(extra)) + extra
    pair = {k: np.asarray(e, dtype=float).copy() for k, e in params.pair_effects.items()}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            extra = draw((n_lv[a], n_lv[b]))
            pair[(a, b)] = pair.get((a, b), np.zeros_like(extra)) + extra
    return replace(params, roughness=field, level_effects=level, pair_effects=pair)


def near_best(params: WorldParams, pool: Encoded) -> int:
    """Designs whose true yield is at least 90% of the pool's best."""
    y = true_yield(params, pool)
    return int(np.sum(y >= TOP * y.max()))


def keep_top(before: WorldParams, after: WorldParams, pool: Encoded) -> tuple[WorldParams, float]:
    """Structural dials change where the good designs are and how rugged the landscape is,
    but must not enlarge the near-best region (D-067). In saturating kinetics extra variance
    in the rates lifts many designs onto the 100% plateau, which makes a world *easier* to
    search (M9, D-064). If it grew, ln k′_cat (both routes) is lowered by the smallest
    constant that brings the near-best count back to the world's own value."""
    target = near_best(before, pool)
    if near_best(after, pool) <= target:
        return after, 0.0
    cat = after.process_index("cat")

    def shifted(c: float) -> WorldParams:
        alpha = np.asarray(after.lfer.alpha, dtype=float).copy()
        alpha[cat] += c
        return replace(after, lfer=after.lfer._replace(alpha=np.asarray(alpha, dtype=np.float64)))

    lo, hi = SHIFT_MIN, 0.0  # count(lo) ≤ target is assumed; hi is too broad
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        if near_best(shifted(mid), pool) <= target:
            lo = mid
        else:
            hi = mid
    return shifted(lo), lo


def apply_alignment(params: WorldParams, dial: float, seed: int) -> WorldParams:
    """Chemical intuition made less reliable (Section 9.1): each descriptor slope flips sign
    with probability 0.5·dial (no coefficient is marked structural in the configurations);
    above 0.3, each process's slopes are reassigned to other descriptors with probability dial.
    Above 0.5 the card hides component names (World.name_map). Every draw is made whatever
    the dial, so a larger dial extends the changes of a smaller one."""
    rng = _rng(seed, 2)
    beta = np.asarray(params.lfer.beta, dtype=float).copy()
    _, m = beta.shape
    u_flip = rng.random(m)
    u_perm = rng.random()
    perm = rng.permutation(m)
    # a descriptor's effect flips on every process at once: turnover and the side reaction share
    # an intermediate (D-034), so flipping them apart would make implausibly selective designs
    beta[:, u_flip < 0.5 * dial] *= -1.0
    if dial > 0.3 and u_perm < dial:  # descriptors swap roles, on every process at once
        beta = beta[:, perm]
    return replace(params, lfer=params.lfer._replace(beta=np.asarray(beta, dtype=np.float64)))


def apply_hidden(params: WorldParams, pool: Encoded, dial: float,
                 seed: int) -> tuple[WorldParams, dict[str, Any]]:  # fmt: skip
    """A hidden phenomenon (Sections 9.1-9.2): operator "parallel pathway". A second productive
    route, with its own two descriptor slopes (|β| in [0.75, 1.5]) and a rate share of 10% to
    60% of turnover at the design centre (rising with the dial), on which the steric gate does
    not act. The card never mentions it; the layer is recorded for the evaluator."""
    rng = _rng(seed, 3)
    m = len(pool.descriptor_names)
    pick = rng.choice(m, size=min(2, m), replace=False)
    mags = rng.uniform(*BETA_RANGE, size=len(pick))
    signs = rng.choice([-1.0, 1.0], size=len(pick))
    beta = np.zeros(m)
    beta[pick] = mags * signs
    share = SHARE_RANGE[0] + (SHARE_RANGE[1] - SHARE_RANGE[0]) * dial
    # a rate *share*: the two routes split the turnover the world had at the design centre
    # (k1 → (1 − s) k1, k2 = s k1 there), so the new route redistributes activity, it does not
    # add it; away from the centre they diverge with their own slopes
    cat = params.process_index("cat")
    alpha = np.asarray(params.lfer.alpha, dtype=float).copy()
    alpha[cat] += np.log(1.0 - share)
    path = ParallelPathway(delta_alpha=float(np.log(share / (1.0 - share))), beta=beta)
    layer = {"operator": "parallel_pathway", "dial": dial, "share_at_centre": round(share, 3),
             "beta": {pool.descriptor_names[i]: round(float(beta[i]), 3) for i in pick},
             "gate": "does not act on it"}  # fmt: skip
    lfer = params.lfer._replace(alpha=np.asarray(alpha, dtype=np.float64))
    return replace(params, parallel=path, lfer=lfer), layer


Layers = list[dict[str, Any]]


def apply_dials(params: WorldParams, pool: Encoded, dials: dict[str, float],
                y_cut: float = Y_CUT, seed: int = 0,
                config: Any = None) -> tuple[WorldParams, Layers]:  # fmt: skip
    """Apply dials in a fixed order: substrate (the chemistry itself; needs ``config``),
    alignment, hidden phenomenon, roughness, sparsity (which targets an inactive share, so it
    acts on the final landscape), noise. Returns the new parameters and the layer specs that
    join the world's identity."""
    unknown = set(dials) - set(KNOWN)
    if unknown:
        raise ValueError(f"unknown dials {sorted(unknown)}; implemented: {list(KNOWN)}")
    for k, v in dials.items():
        if not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{k} dial must be in [0, 1], got {v}")
    layers: Layers = []
    if dials.get("substrate", 0.0):  # invented layer (D-072); guarded like the structural dials
        from gymlab.worlds.substrates import apply_substrate

        if config is None:
            raise ValueError("the substrate dial needs the configuration")
        before = params
        params, layer = apply_substrate(params, pool, float(dials["substrate"]), seed, config)
        params, layer["shift_ln_k_cat"] = keep_top(before, params, pool)
        layers.append(layer)
    if dials.get("alignment", 0.0):  # guarded too: flips widened the top in a preview (D-068)
        before = params
        params = apply_alignment(params, float(dials["alignment"]), seed)
        params, _ = keep_top(before, params, pool)
    if dials.get("hidden", 0.0):
        before = params
        params, layer = apply_hidden(params, pool, float(dials["hidden"]), seed)
        params, layer["shift_ln_k_cat"] = keep_top(before, params, pool)
        layers.append(layer)
    if dials.get("roughness", 0.0):
        before = params
        params = apply_roughness(params, pool, float(dials["roughness"]), seed)
        params, _ = keep_top(before, params, pool)
    if dials.get("sparsity", 0.0):
        params, _ = apply_sparsity(params, pool, float(dials["sparsity"]), y_cut)
    if dials.get("noise", 0.0):
        params = apply_noise(params, float(dials["noise"]))
    return params, layers


def describe(dials: dict[str, Any]) -> str:
    return ", ".join(f"{k} {float(v):g}" for k, v in sorted(dials.items())) or "none"


def descriptor_share(params: WorldParams, pool: Encoded) -> float:
    """The mechanistic share, one definition from version 3 on (D-075, 6c): the share of the
    variance of ln k′_cat over the pool explained by the descriptor terms, conditions and gates
    excluded, against the structured residuals (per level, per pair, the GP part and any
    roughness field). The plan's 0.5 floor applies to it, for calibrated core worlds too."""
    cat = params.process_index("cat")
    beta = np.asarray(params.lfer.beta)[cat]
    desc = np.asarray(pool.z) @ beta
    resid = residual_part(params, pool)[:, cat]
    vd, vr = float(np.var(desc)), float(np.var(resid))
    return vd / (vd + vr) if vd + vr > 0 else 1.0
