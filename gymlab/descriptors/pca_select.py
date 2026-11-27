"""Outcome-free choice of representative descriptors for a catalogue class (D-075, change 6).

For any chemistry: curate the class's descriptor table (complete for the levels a configuration
uses, few missing values, no constants, no duplicates), standardise with the class-wide median
and IQR (Section 4.3), and keep the principal components that explain a set share of the
variance. Each component then names one descriptor: the one loading most heavily on it that is
not yet taken (Jolliffe, *Appl. Stat.* 21, 160-173, 1972, method B4). No outcome is read, so the
choice can be made once per catalogue, before any fit. The share (90% by default) is a
convention fixed before any fit; other shares are reported as sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

VARIANCE = 0.90
CLIP = 10.0  # standardised values beyond ±10 IQR are clipped for the PCA only


@dataclass(frozen=True)
class Selection:
    chosen: list[str]  # in component order
    components: int
    explained: float  # cumulative variance share of the kept components
    candidates: int  # descriptors after curation


def curate(table: pd.DataFrame, required: list[str] | None = None,
           max_missing: float = 0.0) -> pd.DataFrame:  # fmt: skip
    """Numeric columns known for every ``required`` row, with at most ``max_missing`` missing
    over the class, not constant and not duplicated."""
    num = table.select_dtypes("number")
    if required:
        num = num[num.columns[num.loc[required].notna().all()]]
    num = num.loc[:, num.isna().mean() <= max_missing]
    # the catalogue rule standardises by the IQR, so a descriptor needs a non-zero one
    num = num.loc[:, (num.quantile(0.75) - num.quantile(0.25)) > 0]
    return num.loc[:, ~num.T.duplicated()]


def standardise(table: pd.DataFrame) -> pd.DataFrame:
    """Class-wide median and IQR (the catalogue rule); the standard deviation where IQR is 0."""
    med = table.median()
    iqr = table.quantile(0.75) - table.quantile(0.25)
    iqr = iqr.where(iqr > 0, table.std())
    return (table - med) / iqr


def representatives(table: pd.DataFrame, variance: float = VARIANCE) -> Selection:
    """k = the components needed for ``variance``; then the descriptors are clustered into k
    groups by correlation (average linkage on 1 − |r|) and each group's medoid is kept, the
    member with the highest mean |r| to the rest of its group (ties by name). Jolliffe's B4
    (the heaviest loading per component) can pick one property twice when components share
    variance, because those components are then arbitrary rotations; the medoid cannot."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    z = standardise(table).clip(-CLIP, CLIP)
    z = z.fillna(z.median())
    z = (z - z.mean()) / z.std()
    _, s, _ = np.linalg.svd(z.to_numpy(dtype=float), full_matrices=False)
    share = s**2 / np.sum(s**2)
    k = int(np.searchsorted(np.cumsum(share), variance) + 1)
    r = np.abs(np.corrcoef(z.to_numpy(dtype=float), rowvar=False))
    dist = np.clip(1.0 - r, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    groups = fcluster(linkage(squareform(dist, checks=False), method="average"), k,
                      criterion="maxclust")  # fmt: skip
    names = [str(c) for c in table.columns]
    chosen: list[str] = []
    for g in sorted(set(groups), key=lambda g: min(i for i in range(len(names)) if groups[i] == g)):
        members = [i for i in range(len(names)) if groups[i] == g]
        centrality = [(-float(np.mean(r[i, members])), names[i]) for i in members]
        chosen.append(min(centrality)[1])
    return Selection(chosen, k, float(np.sum(share[:k])), table.shape[1])
