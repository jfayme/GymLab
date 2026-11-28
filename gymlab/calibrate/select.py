"""Structure selection inside the calibration subsample only (EXECUTION_PLAN.md, Section 6.5;
R1; P1.6).

Candidates come from the configuration: modules set to ``infer`` (product inhibition, the
off-cycle reservoir) and pairs of the pairwise-matching operator set to ``infer``. The
template alternative T2 is a candidate only if the priors file says ``compare: true`` (the
Shields configuration fixes T1; T2 is checked once in the P1.8 sensitivity analysis, D-039).
Each is compared with the base model by PSIS-LOO (ArviZ):

- a candidate is kept if Δelpd ≥ 4 **and** Δelpd ≥ 2 standard errors of the difference;
  otherwise the simpler model stays;
- for a row that is the only calibration row of its pair cell (ligand × base), the pair
  random effect is integrated out of that row's likelihood by Gauss–Hermite quadrature before
  importance sampling (integrated PSIS-LOO; Vehtari et al. 2016, JMLR 17(103)). The effect then
  touches no other row, so this is exact, and it removes the high Pareto k that a row's own
  random effect causes (D-039);
- if more than 10% of either model's points still have Pareto k > 0.7, both are compared by
  10-fold cross-validation instead (folds seeded, the same folds for every model). Fold fits
  are for scoring only and are lighter (4 chains, 500 tuning and 500 kept draws); a fold fit
  with divergences or R-hat > 1.05 fails, and a model with a failed fold is not kept (D-039);
- a candidate whose fit fails the Section 6.5 diagnostics is not kept (a fit that fails is
  reported, not used).

Procedure (docs/decisions.md, D-038): every candidate is compared with the base model. If
several are kept, the model with all of them is fitted and kept only if it beats the best
single addition by the same rule; otherwise the best single addition is kept. T2 and product
inhibition exclude each other (no joint closed form); the one with the larger Δelpd stays.

Every row that enters any fit passes through the DataGuard first. Validation and test rows
cannot reach this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gymlab.calibrate.fit import Diagnostics, fit
from gymlab.calibrate.guard import DataGuard
from gymlab.calibrate.model import ModelSpec
from gymlab.calibrate.priors import PriorSpec
from gymlab.config import ChemistryConfig
from gymlab.worlds.design import Encoded

DELTA_MIN = 4.0
SE_MULTIPLE = 2.0
PARETO_K_BAD = 0.7
PARETO_SHARE_MAX = 0.10
K_FOLDS = 10
# fold fits have their own refit (CV_REFIT), not the full fit's near-miss refit (D-080)
CV_FIT = {"draws": 500, "tune": 500, "retry_short_ess": False, "refit_near_miss": False}
# A fold fit that fails its check is refitted once at double length before it counts as failed
# (D-044: in version 1, failed base folds left selection degenerate in 27 of 52 subsamples).
CV_REFIT = {"draws": 1000, "tune": 1000, "retry_short_ess": False, "refit_near_miss": False}


@dataclass(frozen=True)
class Candidate:
    name: str
    changes: dict[str, Any]
    # For a data-proposed candidate (a screened gate), the procedure re-run on a training fold:
    # training mask -> changes, or None when the screen proposes nothing there (base model).
    per_fold: Callable[[np.ndarray], dict[str, Any] | None] | None = None


@dataclass(frozen=True)
class Score:
    """Pointwise expected log predictive density of one fitted structure."""

    label: str
    method: str  # "loo" or "kfold"
    elpd_i: np.ndarray
    pareto_bad_share: float
    diagnostics: Diagnostics
    ok: bool = True  # the fits behind the score pass their checks

    @property
    def elpd(self) -> float:
        return float(self.elpd_i.sum())


@dataclass(frozen=True)
class Comparison:
    candidate: str
    method: str
    delta: float
    se: float
    kept: bool
    reason: str


@dataclass
class Selection:
    spec: ModelSpec
    idata: Any
    diagnostics: Diagnostics
    comparisons: list[Comparison] = field(default_factory=list)
    method: str = "loo"
    # with ``on: selected``, the descriptors the base fit selected on these rows (D-078)
    selected: list[str] | None = None

    @property
    def label(self) -> str:
        return self.spec.structure_label

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "structure": self.label,
            "changes": {"matching": [list(p) for p in self.spec.matching],
                        "product_inhibition": self.spec.product_inhibition,
                        "off_cycle": self.spec.off_cycle, "template": self.spec.template,
                        "extra_gates": [[g[0], g[1], list(g[2]), g[3], g[4]]
                                        for g in self.spec.extra_gates]},
            "accepted": self.diagnostics.accepted,
            "comparisons": [c.__dict__ for c in self.comparisons],
        }  # fmt: skip
        if self.selected is not None:
            out["selected"] = list(self.selected)
        return out


def candidates(config: ChemistryConfig, spec: ModelSpec, priors: PriorSpec) -> list[Candidate]:
    out: list[Candidate] = []
    if spec.family == "t1_reduced":
        if config.modules.product_inhibition.mode == "infer":
            out.append(Candidate("product_inhibition", {"product_inhibition": True}))
        for module in ("activation", "deactivation_2nd"):
            if getattr(config.modules, module).mode == "infer":
                out.append(Candidate(module, {module: True}))
        oc = config.modules.off_cycle
        if oc.mode == "infer":
            comp = oc.component
            if comp is None:
                raise ValueError("off_cycle: infer needs the trapping component")
            out.append(Candidate(f"off_cycle:{comp}", {"off_cycle": comp}))
    pm_ = config.operators.get("pairwise_matching")
    if pm_ is not None and pm_.mode == "infer":
        for a, b in pm_.pairs or []:
            out.append(Candidate(f"matching:{a}-{b}", {"matching": ((a, b),)}))
    t2 = priors.raw.get("structure", {}).get("template_T2", {})
    if spec.family == "t1_reduced" and t2.get("compare", False):
        out.append(Candidate("template:T2", {"template": "T2"}))
    return out


GATE_THETA_SD = 0.5  # z units: the cut is known to about half a level spacing


def active_cut(config: ChemistryConfig, priors: PriorSpec) -> float:
    """The value at which a run counts as active: the priors file's ``gate_screen.y_cut`` if
    set, else 10% of the reported range (10% yield for percent yields; D-047, D-056)."""
    from gymlab.calibrate.threshold_screen import Y_CUT_FRACTION

    own = priors.raw.get("structure", {}).get("gate_screen", {}).get("y_cut")
    return float(own) if own is not None else config.measurement.fraction(Y_CUT_FRACTION)


SELECTED = "selected"  # threshold.on: screen the descriptors the base fit selects (D-078)
SELECTED_LEVEL = 0.80  # the central posterior interval of a turnover slope that excludes zero
SELECTED_MAX = 4  # at most this many, by absolute posterior median


def selects_descriptors(config: ChemistryConfig) -> bool:
    """True where the screen searches the descriptors the base fit selects (D-078)."""
    thr = config.operators.get("threshold")
    return thr is not None and thr.mode == "infer" and thr.on == SELECTED


def slope_summary(spec: ModelSpec, idata: Any) -> dict[str, tuple[float, float, float]]:
    """Each descriptor's turnover slope: the lower end, median and upper end of its 80% central
    posterior interval (the 10% quantile, the median and the 90% quantile), in the
    configuration's order. The interval the selection reads (D-078, D-081)."""
    beta = np.asarray(idata.posterior["beta"].values)  # (chain, draw, process, descriptor)
    b = beta[..., spec.pidx("cat"), :].reshape(-1, beta.shape[-1])
    tail = (1.0 - SELECTED_LEVEL) / 2.0
    lo, hi = np.quantile(b, [tail, 1.0 - tail], axis=0)
    med = np.median(b, axis=0)
    return {r: (float(lo[m]), float(med[m]), float(hi[m]))
            for m, r in enumerate(spec.descriptor_names)}  # fmt: skip


def selected_descriptors(spec: ModelSpec, idata: Any) -> list[str]:
    """The descriptors a fit selects (D-078): those whose turnover slope has an 80% central
    posterior interval excluding zero; if more than four, the four with the largest absolute
    posterior median. In the configuration's order."""
    s = slope_summary(spec, idata)
    names = list(s)
    chosen = [m for m, (lo, _, hi) in enumerate(s.values()) if lo > 0.0 or hi < 0.0]
    chosen = sorted(chosen, key=lambda m: -abs(s[names[m]][1]))[:SELECTED_MAX]
    return [names[m] for m in sorted(chosen)]


def gate_candidates(config: ChemistryConfig, spec: ModelSpec, priors: PriorSpec, enc: Encoded,
                    y: np.ndarray, seed: int, selected: list[str] | None = None,
                    selected_for: Callable[[np.ndarray], list[str] | None] | None = None,
                    ) -> list[Candidate]:  # fmt: skip
    """Gates proposed by the activity-cliff screen when the threshold operator is ``infer``
    (D-047): one candidate per nomination rank, each re-screened inside every training fold.

    With ``on: selected`` (D-078) the screen searches only ``selected``, the descriptors the
    base fit on these rows selects, and a training fold's re-screen only
    ``selected_for(train)``, the descriptors that fold's own base fit selects (None: that fold
    has no base fit, so no gate there)."""
    from gymlab.calibrate.threshold_screen import screen

    thr = config.operators.get("threshold")
    if thr is None or thr.mode != "infer":
        return []
    by_selection = thr.on == SELECTED
    if by_selection and selected is None:
        raise ValueError("on: selected screens the base fit's descriptors: pass them")
    fixed = (
        None
        if thr.on in (None, "auto") or by_selection
        else ([thr.on] if isinstance(thr.on, str) else thr.on)
    )
    target = thr.target or "cat"
    y_cut = active_cut(config, priors)
    names = spec.descriptor_names

    def nominate(mask: np.ndarray, allowed: list[str] | None) -> list[Any]:
        keep = [m for m, ref in enumerate(names) if allowed is None or ref in allowed]
        if not keep:
            return []
        sub = enc.z[mask][:, keep]
        return screen(sub, tuple(names[m] for m in keep), enc.level_index[mask],
                      enc.component_names, np.asarray(y)[mask], spec.lod, seed, y_cut)  # fmt: skip

    def changes_of(n: Any) -> dict[str, Any]:
        return {"extra_gates": ((n.descriptor, n.sign, (target,), n.cut, GATE_THETA_SD),)}

    full = nominate(np.ones(len(y), dtype=bool), selected if by_selection else fixed)
    out = []
    for rank, n in enumerate(full):

        def per_fold(train: np.ndarray, rank: int = rank) -> dict[str, Any] | None:
            if by_selection:
                allowed = selected_for(train) if selected_for is not None else None
                if allowed is None:
                    return None
            else:
                allowed = fixed
            fold = nominate(train, allowed)
            return changes_of(fold[rank]) if len(fold) > rank else None

        label = f"gate:{n.descriptor}{'+' if n.sign > 0 else '-'}"
        out.append(Candidate(label, changes_of(n), per_fold))
    return out


def _merge(changes: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in changes:
        for k, v in c.items():
            out[k] = out.get(k, ()) + v if k in ("matching", "extra_gates") else v
    return out


GH_NODES = 24


def censored_loglik(y: np.ndarray, mu: np.ndarray, sigma_abs: np.ndarray, sigma_rel: np.ndarray,
                    spec: ModelSpec) -> np.ndarray:  # fmt: skip
    """NumPy twin of model.pointwise_log_likelihood, with the spec's reporting convention
    (D-056); y broadcasts against mu."""
    from scipy import stats

    from gymlab.calibrate.noise import BOUNDED
    from gymlab.calibrate.noise import sd as noise_sd

    sigma = noise_sd(mu, sigma_abs, sigma_rel, spec.noise_form, spec.y_high)
    y = np.broadcast_to(y, mu.shape)
    dens = stats.t(4) if spec.robust else stats.norm
    high = spec.censor_high if spec.censor_high is not None else 0.0
    if spec.noise_form == BOUNDED:  # censoring matches measure() (D-075)
        low = y < spec.lod
        top = (y >= high) if spec.censor_high is not None else np.zeros(y.shape, bool)
    else:
        low = y <= spec.y_low
        top = (y >= spec.y_high) if spec.censor_high is not None else np.zeros(y.shape, bool)
    return np.asarray(np.where(low, stats.norm.logcdf((spec.lod - mu) / sigma),
                    np.where(top, stats.norm.logcdf((mu - high) / sigma),
                             dens.logpdf((y - mu) / sigma) - np.log(sigma))))  # fmt: skip


def integrated_loglik(spec: ModelSpec, idata: Any, enc: Encoded, y: np.ndarray) -> np.ndarray:
    """(S, n) pointwise log-likelihood; rows alone in their pair cell have that cell's random
    effect integrated over its prior N(0, τ²) (Gauss–Hermite, ``GH_NODES`` nodes)."""
    from scipy.special import logsumexp

    from gymlab.kinetics.reduced import structured_yield_jax

    post = idata.posterior
    n = len(y)
    ll = np.array(idata.log_likelihood["y"].values.reshape(-1, n))
    if not spec.residual_pairs or spec.family != "t1_reduced":
        return ll

    def flat(name: str) -> np.ndarray:
        return np.asarray(post[name].values.reshape(-1, *post[name].shape[2:]))

    x, w = np.polynomial.hermite.hermgauss(GH_NODES)
    nodes, logw = np.sqrt(2.0) * x, np.log(w / np.sqrt(np.pi))
    kc, ks, lam = flat("part_kc"), flat("part_ks"), flat("part_lam")
    kappa0 = flat("part_kappa0") if "part_kappa0" in post else None
    phi = flat("part_phi") if "part_phi" in post else None
    from gymlab.calibrate.noise import names as noise_names

    first, second = noise_names(spec.noise_form)
    sa, sr = flat(first)[:, None, None], flat(second)[:, None, None]
    done = np.zeros(n, dtype=bool)
    for a, b in spec.residual_pairs:
        ia = enc.level_index[:, enc.component_names.index(a)]
        ib = enc.level_index[:, enc.component_names.index(b)]
        cell = ia * spec.n_levels[b] + ib
        counts = np.bincount(cell, minlength=spec.n_levels[a] * spec.n_levels[b])
        rows = np.flatnonzero((counts[cell] == 1) & ~done)
        if rows.size == 0:
            continue
        tau = flat(f"tau_{a}_{b}")[:, None, None]
        e = flat(f"re_{a}_{b}")[:, ia[rows], ib[rows]][:, :, None]
        shift = np.exp(tau * (nodes[None, None, :] - e))  # (S, m, Q)
        kc_q = kc[:, rows, None] * shift
        ks_q = ks[:, rows, None] * (shift if spec.residual_on_side else 1.0)
        kw: dict[str, Any] = {"template": spec.template, "b_equiv": spec.b_equiv}
        if kappa0 is not None:
            kw["kappa0"] = kappa0[:, rows, None]
        if phi is not None:
            kw["phi"] = phi[:, rows, None]
        mu = 100.0 * np.asarray(structured_yield_jax(kc_q, ks_q, lam[:, rows, None], **kw))
        llq = censored_loglik(y[rows][None, :, None], mu, sa, sr, spec)
        ll[:, rows] = logsumexp(llq + logw[None, None, :], axis=-1)
        done[rows] = True
    return ll


def loo_score(idata: Any, label: str, diag: Diagnostics, spec: ModelSpec | None = None,
              enc: Encoded | None = None, y: np.ndarray | None = None) -> Score:  # fmt: skip
    """PSIS-LOO; integrated for singleton pair cells when ``spec``, ``enc`` and ``y`` are given."""
    import arviz as az

    data = idata
    if spec is not None and enc is not None and y is not None and spec.residual_pairs:
        ll = integrated_loglik(spec, idata, enc, y)
        data = idata.copy()
        data.log_likelihood["y"].values[...] = ll.reshape(data.log_likelihood["y"].shape)
    loo = az.loo(data, pointwise=True)  # type: ignore[no-untyped-call]
    k = np.asarray(loo.pareto_k)
    bad = float(np.mean(k > PARETO_K_BAD))
    return Score(label, "loo", np.asarray(loo.loo_i), bad, diag, ok=diag.accepted)


CV_RHAT_MAX = 1.05


def cv_fit_ok(d: Diagnostics) -> bool:
    """A fold fit only scores held-out rows: no divergences and R-hat <= 1.05 (D-039). The
    full-fit rule (R-hat <= 1.01 on every parameter of all 10 folds at 500 draws) would fail
    by chance often enough to bias selection towards the base model."""
    return d.divergences == 0 and d.rhat_max <= CV_RHAT_MAX


def kfold_folds(n: int, seed: int, k: int = K_FOLDS) -> np.ndarray:
    """Fold index per row: a seeded random partition into k near-equal folds."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x6F1D]))
    return rng.permutation(np.arange(n) % k)


def kfold_score(spec: ModelSpec, priors: PriorSpec, guard: DataGuard, rows: list[int],
                enc: Encoded, y: np.ndarray, seed: int, folds: np.ndarray,
                spec_for_fold: Callable[[np.ndarray], ModelSpec] | None = None,
                on_fold: Callable[[np.ndarray, Any], None] | None = None,
                **fit_kw: Any) -> Score:  # fmt: skip
    """elpd_i of each row from the fit without its fold: log mean_s p(y_i | θ_s). With
    ``spec_for_fold`` the structure itself is chosen on each training fold (a screened gate).
    ``on_fold(train, idata)`` sees each training fold's final fit (D-078: what the base model
    selects there)."""
    from scipy.special import logsumexp

    elpd = np.full(len(rows), np.nan)
    worst: Diagnostics | None = None
    ok = True
    kw = {**fit_kw, **CV_FIT}
    for f in np.unique(folds):
        held = folds == f
        s = spec_for_fold(~held) if spec_for_fold is not None else spec
        idata, diag = fit(s, priors, guard, rows, enc, y, seed=seed + int(f), train=~held,
                          **kw)  # fmt: skip
        if not cv_fit_ok(diag):
            idata, diag = fit(s, priors, guard, rows, enc, y, seed=seed + 500 + int(f),
                              train=~held, **{**kw, **CV_REFIT})  # fmt: skip
        if on_fold is not None and cv_fit_ok(diag):
            on_fold(~held, idata)
        ll = idata.log_likelihood["y"].values.reshape(-1, len(rows))[:, held]
        elpd[held] = logsumexp(ll, axis=0) - np.log(ll.shape[0])
        if worst is None or not cv_fit_ok(diag):
            worst = diag
        ok = ok and cv_fit_ok(diag)
    assert worst is not None
    return Score(spec.structure_label, "kfold", elpd, float("nan"), worst, ok=ok)


def compare(base: Score, cand: Score, name: str) -> Comparison:
    d = cand.elpd_i - base.elpd_i
    delta, se = float(d.sum()), float(np.sqrt(len(d) * np.var(d, ddof=1)))
    if cand.method != base.method:  # scores from different estimators are not comparable
        delta = se = float("nan")
    if not base.ok:
        return Comparison(name, cand.method, delta, se, False, "reference fit failed its checks")
    if not cand.ok:
        return Comparison(name, cand.method, delta, se, False, "candidate fit failed its checks")
    kept = delta >= DELTA_MIN and delta >= SE_MULTIPLE * se
    why = (f"Δelpd {delta:.1f} ≥ {DELTA_MIN:g} and ≥ {SE_MULTIPLE:g} SE ({se:.1f})" if kept
           else f"Δelpd {delta:.1f}, SE {se:.1f}: below the rule")  # fmt: skip
    return Comparison(name, cand.method, delta, se, kept, why)


def select(config: ChemistryConfig, spec: ModelSpec, priors: PriorSpec, guard: DataGuard,
           rows: list[int], enc: Encoded, y: np.ndarray, seed: int,
           **fit_kw: Any) -> Selection:  # fmt: skip
    """Choose the structure on the calibration rows ``rows`` only."""
    guard.check_fit_rows(rows)
    # with ``on: selected`` the screen runs after the base fit, on what it selects (D-078)
    by_selection = selects_descriptors(config)
    cands = candidates(config, spec, priors)
    if not by_selection:
        cands += gate_candidates(config, spec, priors, enc, y, seed)
    fits: dict[str, tuple[ModelSpec, Any, Diagnostics]] = {}
    picked: list[str] | None = None  # what the base fit selects on all these rows
    fold_picked: dict[bytes, list[str]] = {}  # ... and on each training fold

    def mask_key(train: np.ndarray) -> bytes:
        return np.asarray(train, dtype=bool).tobytes()

    def record_fold(train: np.ndarray, idata: Any) -> None:
        fold_picked[mask_key(train)] = selected_descriptors(spec, idata)

    def fold_spec(names: list[str]) -> Callable[[np.ndarray], ModelSpec] | None:
        """For candidates proposed by data: the structure re-chosen on each training fold."""
        chosen = [c for c in cands if c.name in names]
        if not any(c.per_fold for c in chosen):
            return None

        def build(train: np.ndarray) -> ModelSpec:
            parts = []
            for c in chosen:
                ch = c.per_fold(train) if c.per_fold else c.changes
                if ch is not None:
                    parts.append(ch)
            return spec.with_structure(**_merge(parts)) if parts else spec

        return build

    def run(label: str, s: ModelSpec, k: int) -> tuple[ModelSpec, Any, Diagnostics]:
        idata, diag = fit(s, priors, guard, rows, enc, y, seed=seed + 1000 * k, pointwise=True,
                          **fit_kw)  # fmt: skip
        fits[label] = (s, idata, diag)
        return fits[label]

    _, base_idata, base_diag = run("base", spec, 0)
    if by_selection and base_diag.accepted:
        picked = selected_descriptors(spec, base_idata)
        cands += gate_candidates(
            config,
            spec,
            priors,
            enc,
            y,
            seed,
            selected=picked,
            selected_for=lambda train: fold_picked.get(mask_key(train)),
        )
    if not base_diag.accepted or not cands:
        return Selection(spec, base_idata, base_diag, selected=picked)
    scores = {"base": loo_score(base_idata, "base", base_diag, spec, enc, y)}
    for k, c in enumerate(cands, start=1):
        s, idata, diag = run(c.name, spec.with_structure(**_merge([c.changes])), k)
        scores[c.name] = loo_score(idata, c.name, diag, s, enc, y)

    method = "loo"
    # version 3 (D-075, change 7): a gate the screen proposed from these same rows is scored
    # by k-fold, re-screened in every fold; PSIS-LOO would flatter it
    screened = spec.protocol_version >= 3 and any(c.per_fold for c in cands)
    if screened or any(sc.pareto_bad_share > PARETO_SHARE_MAX for sc in scores.values()):
        method = "kfold"
        folds = kfold_folds(len(rows), seed)
        for name, (s, _, d) in list(fits.items()):  # the base model first
            if d.accepted:  # a rejected full fit is not kept whatever its score
                # the base model's folds record what it selects there, for the re-screens
                rec = record_fold if name == "base" and by_selection else None
                scores[name] = kfold_score(s, priors, guard, rows, enc, y, seed + 7, folds,
                                           fold_spec([name]), on_fold=rec, **fit_kw)  # fmt: skip
            if name == "base" and not scores["base"].ok:
                break  # no candidate can be kept against failed base folds: skip their folds
    comparisons = [compare(scores["base"], scores[c.name], c.name) for c in cands]
    kept = sorted((cmp for cmp in comparisons if cmp.kept), key=lambda x: -x.delta)
    names = [cmp.candidate for cmp in kept]
    for a, b in (("template:T2", "product_inhibition"), ("activation", "deactivation_2nd")):
        if a in names and b in names:  # no joint closed form: the larger Δelpd stays
            names.remove(names[max(names.index(a), names.index(b))])
    if not names:
        s, idata, diag = fits["base"]
        return Selection(s, idata, diag, comparisons, method, picked)
    best = names[0]
    if len(names) > 1:
        changes = _merge([next(c.changes for c in cands if c.name == n) for n in names])
        joint = " + ".join(names)
        s, idata, diag = run(joint, spec.with_structure(**changes), len(cands) + 1)
        if method == "kfold" and diag.accepted:
            sc = kfold_score(s, priors, guard, rows, enc, y, seed + 7,
                             kfold_folds(len(rows), seed), fold_spec(names), **fit_kw)  # fmt: skip
        else:
            sc = loo_score(idata, joint, diag, s, enc, y)
        cmp = compare(scores[best], sc, joint)
        comparisons.append(cmp)
        if cmp.kept:
            return Selection(s, idata, diag, comparisons, method, picked)
    s, idata, diag = fits[best]
    return Selection(s, idata, diag, comparisons, method, picked)
