"""Activity-cliff screen: Sigman-group univariate threshold analysis (P1.6 extension; D-047).

A gate is a reactivity cliff on one descriptor: designs on one side of a threshold are
(nearly) inactive. Which descriptor carries a cliff, and in which direction, depends on the
chemistry, so the calibration must not hard-wire it. This screen **proposes** gates from the
calibration rows only; the Section 6.5 rule (Δelpd ≥ 4 and ≥ 2 SE) decides whether a proposed
gate is kept.

The split follows the Sigman group's single-parameter threshold analysis (MIT licence;
github.com/SigmanGroup/threshold, commit 5bc6d2b; Newman-Stonebraker et al., Science 374, 301
(2021); reviewed in Haas, Kalyani and Sigman, Sci. Adv. 11, eadt3013 (2025), pp. 3–4, Fig. 2B):

- a run is active if its yield is at least ``y_cut`` (user-defined: the paper's example uses
  10% yield; the threshold tool's notebook default is 5);
- per descriptor, a one-node decision tree (``max_depth=1``) with class weights
  {inactive: 1, active: 20}, which makes the chosen threshold "the most robust (exhibiting
  nearly no false negatives)" (Sci. Adv. p. 3);
- each split is reported with accuracy, F1, Matthews correlation (MCC) and recall, as the tool
  reports them.

Changed here (D-053): the split is the threshold with the **largest MCC**, in either direction,
with recall breaking ties, not the weighted tree's split. A gate-recovery study on prior worlds
showed the 1 : 20 weighting chasing a single borderline active run (11% yield, just above the
y-cut, by noise) and moving the threshold past a dozen inactive runs, so a plain cliff failed the
test. The test statistic is MCC, so choosing the split by MCC is also the coherent choice; the
tie-break keeps the tool's preference for not discarding active runs. ``one_node_split`` keeps
the tool's exact rule for reference.

Added here, because 50 points are few and many descriptors are searched: a permutation test.
The descriptor values are permuted **among levels** (runs that share a ligand stay together),
and the null is the maximum MCC over all screened descriptors, which controls false cliffs
family-wise. A descriptor is screened only if its component has at least ``MIN_LEVELS``
distinct levels in the rows (with fewer, a threshold is a split of a handful of points). At
most ``MAX_GATES`` gates are nominated, on different components (the Ullmann decision tree of
Samha et al., Sci. Adv. 10, eadn3478 (2024) combines thresholds on three components).

Seeded, and cheap enough to run inside every cross-validation fold, which it must be: a
threshold chosen on all calibration rows has seen the held-out rows of each fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_LEVELS = 8
Y_CUT = 10.0  # yield (%) defining an active run (Sci. Adv. 2025, p. 3: 10% in the Ni example)
Y_CUT_FRACTION = 0.10  # the same cut as a share of the reported range (D-056)
CLASS_WEIGHT = 20.0  # active : inactive, the threshold tool's setting (nearly no false negatives)
ALPHA = 0.05
MAX_GATES = 2
PERMUTATIONS = 500


@dataclass(frozen=True)
class Split:
    threshold: float
    sign: float  # +1: active above the threshold; −1: active below
    accuracy: float
    f1: float
    mcc: float
    recall: float


@dataclass(frozen=True)
class Nomination:
    descriptor: str  # "factor.descriptor"
    sign: float
    cut: float  # in the descriptor's standardised units
    accuracy: float
    f1: float
    mcc: float
    recall: float
    p: float  # permutation p-value (maximum MCC over the screened descriptors)


def one_node_split(x: np.ndarray, active: np.ndarray, class_weight: float = CLASS_WEIGHT) -> Split:
    """The threshold tool's split: a depth-1 decision tree with class weights."""
    from sklearn.metrics import f1_score, matthews_corrcoef, recall_score
    from sklearn.tree import DecisionTreeClassifier

    y = active.astype(int)
    tree = DecisionTreeClassifier(
        max_depth=1, class_weight={0: 1.0, 1: class_weight}, random_state=0
    ).fit(x.reshape(-1, 1), y)
    if tree.tree_.node_count < 3:  # no split possible
        return Split(float("nan"), 1.0, float(np.mean(y == 0)), 0.0, 0.0, 0.0)
    thr = float(tree.tree_.threshold[0])
    right = tree.tree_.children_right[0]
    sign = 1.0 if np.argmax(tree.tree_.value[right][0]) == 1 else -1.0
    pred = ((x > thr) if sign > 0 else (x <= thr)).astype(int)
    return Split(
        thr,
        sign,
        float(np.mean(pred == y)),
        float(f1_score(y, pred, zero_division=0)),
        float(matthews_corrcoef(y, pred)),
        float(recall_score(y, pred, zero_division=0)),
    )


def mcc_split(x: np.ndarray, active: np.ndarray) -> Split:
    """The threshold (midway between adjacent values) with the largest Matthews correlation,
    in either direction; ties go to the higher recall, then to the lower threshold."""
    y = np.asarray(active, dtype=bool)
    xs = np.unique(x)
    if xs.size < 2 or y.all() or not y.any():
        return Split(float("nan"), 1.0, float(np.mean(~y)), 0.0, 0.0, 0.0)
    thr = 0.5 * (xs[:-1] + xs[1:])
    above = x[None, :] > thr[:, None]
    best: tuple[float, float, int, float] | None = None  # (mcc, recall, -index, sign)
    for sign, pred in ((1.0, above), (-1.0, ~above)):
        tp = (pred & y).sum(axis=1).astype(float)
        fp = (pred & ~y).sum(axis=1).astype(float)
        fn = (~pred & y).sum(axis=1).astype(float)
        tn = (~pred & ~y).sum(axis=1).astype(float)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1.0), 0.0)
        recall = tp / (tp + fn)
        for i in range(thr.size):
            key = (float(mcc[i]), float(recall[i]), -i, sign)
            if best is None or key[:3] > best[:3]:
                best = key
    assert best is not None
    t = float(thr[-best[2]])
    sign = best[3]
    pred = (x > t) if sign > 0 else (x <= t)
    tp = float(np.sum(pred & y))
    f1 = 2 * tp / (np.sum(pred) + np.sum(y)) if (np.sum(pred) + np.sum(y)) else 0.0
    return Split(t, sign, float(np.mean(pred == y)), float(f1), best[0], best[1])


def screen(
    z: np.ndarray,
    names: tuple[str, ...],
    level_index: np.ndarray,
    component_names: tuple[str, ...],
    y: np.ndarray,
    lod: float,
    seed: int,
    y_cut: float = Y_CUT,
    permutations: int = PERMUTATIONS,
) -> list[Nomination]:
    """Nominated gates for the rows (encoded descriptors ``z``, levels, measured ``y``)."""
    y = np.asarray(y, dtype=float)
    active = y >= max(y_cut, lod)
    if active.all() or not active.any():
        return []
    cols = []
    for m, ref in enumerate(names):
        comp = ref.split(".")[0]
        if comp not in component_names:
            continue
        lv = level_index[:, component_names.index(comp)]
        if len(np.unique(lv)) >= MIN_LEVELS:
            cols.append((m, ref, comp, lv))
    if not cols:
        return []
    observed = [(mcc_split(z[:, m], active), ref, comp) for m, ref, comp, _ in cols]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xC11F]))
    null_max = np.empty(permutations)
    for b in range(permutations):
        best = 0.0
        for m, _, _, lv in cols:
            levels = np.unique(lv)
            first = {int(level): z[lv == level, m][0] for level in levels}
            shuffled = rng.permutation([first[int(level)] for level in levels])
            remap = dict(zip((int(level) for level in levels), shuffled, strict=True))
            xp = np.array([remap[int(level)] for level in lv])
            best = max(best, mcc_split(xp, active).mcc)
        null_max[b] = best
    candidates = []
    for split, ref, comp in observed:
        p = float((1 + np.sum(null_max >= split.mcc)) / (permutations + 1))
        if p < ALPHA and np.isfinite(split.threshold) and split.mcc > 0:
            candidates.append((split, ref, comp, p))
    out, used = [], set()
    for split, ref, comp, p in sorted(candidates, key=lambda c: (-c[0].mcc, c[3])):
        if comp in used:  # one gate per component
            continue
        used.add(comp)
        out.append(
            Nomination(
                ref,
                split.sign,
                split.threshold,
                split.accuracy,
                split.f1,
                split.mcc,
                split.recall,
                p,
            )
        )
        if len(out) == MAX_GATES:
            break
    return out
