"""Phase 0 data audit: marginal summaries only (P0.6; findings R5 and R18).

    uv run python -m gymlab.validate.audit

Writes ``reports/phase0_data_audit.md`` and ``data/splits/hypbo_bb_test.json``.

Allowed: the overall outcome distribution, share of zeros, ranges, missing values, duplicates,
design completeness. **Not computed:** outcome statistics by factor level, interactions,
optima or any landscape statistic. Those are validation quantities (M7, M10). Test-tier data
(the Shields extended set and the HypBO BB test split) get structural checks only (D-017).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from gymlab.validate.splits import (
    COMPONENTS,
    HYPBO_SEED,
    SPLITS,
    hypbo_bb_test_split,
    is_control,
    write_split,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DESIGN = ["Ligand_SMILES", "Base_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"]


def outcome_summary(y: pd.Series, zero_tol: float = 0.0) -> dict[str, float]:
    """Marginal summary of one outcome column (no grouping, by construction)."""
    v = pd.to_numeric(y, errors="coerce")
    q = v.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {
        "n": int(v.notna().sum()),
        "missing": int(v.isna().sum()),
        "zeros": int((v.abs() <= zero_tol).sum()),
        "zero_share": float((v.abs() <= zero_tol).mean()),
        "negative": int((v < 0).sum()),
        "mean": float(v.mean()),
        "sd": float(v.std()),
        **{
            f"q{round(float(k) * 100):02d}": float(x)
            for k, x in zip(q.index.to_list(), q.to_list(), strict=True)
        },
    }


def histogram(y: pd.Series, edges: Sequence[float]) -> list[tuple[str, int]]:
    counts, _ = np.histogram(pd.to_numeric(y, errors="coerce").dropna(), bins=list(edges))
    labels = [f"[{edges[i]:g}, {edges[i + 1]:g})" for i in range(len(edges) - 1)]
    labels[-1] = labels[-1][:-1] + "]"
    return list(zip(labels, (int(c) for c in counts), strict=True))


def _table(rows: list[list[object]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _f(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def audit_shields() -> list[str]:
    path = RAW / "shields" / "experiment_index.csv"
    df = pd.read_csv(path)
    lines = [
        "## 1. Shields direct arylation grid (validation tier)",
        "",
        f"File `data/raw/shields/experiment_index.csv` (SHA-256 {_sha(path)}…): "
        f"{len(df)} rows × {df.shape[1]} columns.",
        "",
    ]
    levels = {
        c: sorted(df[c].unique().tolist(), key=(float if c in ("Concentration", "Temp_C") else str))
        for c in DESIGN
    }
    full = 1
    for c in DESIGN:
        full *= len(levels[c])
    combos = df[DESIGN].astype(str).agg("|".join, axis=1)
    expected = {"|".join(map(str, t)) for t in product(*(levels[c] for c in DESIGN))}
    lines += ["**Design (structure).**", ""]
    lines += _table(
        [
            [
                c,
                len(levels[c]),
                ", ".join(map(str, levels[c]))
                if c in ("Concentration", "Temp_C")
                else "(SMILES; see data card)",
            ]
            for c in DESIGN
        ],
        ["Column", "Levels", "Values"],
    )
    lines += [
        "",
        f"- Full factorial size {full}; distinct design rows {combos.nunique()}; "
        f"duplicated design rows {int(combos.duplicated().sum())}; missing combinations "
        f"{len(expected - set(combos))}.",
        f"- Exact duplicate rows (design and yield): {int(df.duplicated().sum())}. "
        f"Missing values: {int(df.isna().sum().sum())}. `entry` runs "
        f"{df['entry'].min()}–{df['entry'].max()} without gaps: "
        f"{bool((df['entry'].sort_values().diff().dropna() == 1).all())}.",
        "",
    ]
    s = outcome_summary(df["yield"])
    y = pd.to_numeric(df["yield"])
    decimals = int(y.map(lambda v: len(f"{v}".split(".")[1]) if "." in f"{v}" else 0).max())
    lines += ["**Yield (%), all 1,728 points, marginal only.**", ""]
    lines += _table(
        [
            [
                s["n"],
                s["missing"],
                s["zeros"],
                _f(100 * s["zero_share"], 1) + "%",
                s["negative"],
                int((y > 100).sum()),
                _f(s["mean"]),
                _f(s["sd"]),
            ]
        ],
        ["n", "missing", "exactly 0", "share 0", "< 0", "> 100", "mean", "sd"],
    )
    lines += [""]
    lines += _table(
        [[_f(s[k]) for k in ("q00", "q10", "q25", "q50", "q75", "q90", "q100")]],
        ["min", "10%", "25%", "median", "75%", "90%", "max"],
    )
    lines += [
        "",
        f"Recorded with at most {decimals} decimals (SI p. 62: rounded to 2 digits). "
        f"Yields in (0, 1%]: {int(((y > 0) & (y <= 1)).sum())}; ≥ 99%: "
        f"{int((y >= 99).sum())}.",
        "",
        "Histogram (10% bins):",
        "",
    ]
    hist = histogram(y, [0, 1e-9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    hist[0] = ("exactly 0", hist[0][1])
    hist[1] = ("(0, 10)", hist[1][1])
    lines += _table([[lab, c] for lab, c in hist], ["Yield bin (%)", "Count"])
    lines += [
        "",
        "No yield statistics by ligand, base, solvent, concentration or temperature "
        "are computed (R18; they belong to M7 and M10 in Phase 1).",
        "",
    ]
    return lines


def audit_shields_extended() -> list[str]:
    path = RAW / "shields_extended" / "experiment_index.csv"
    ext = pd.read_csv(path)
    grid = pd.read_csv(RAW / "shields" / "experiment_index.csv")
    lines = [
        "## 2. Shields extended set (test tier: structure only)",
        "",
        f"File `data/raw/shields_extended/experiment_index.csv` (SHA-256 {_sha(path)}…): "
        f"{len(ext)} rows. **No yield statistics computed** (D-017).",
        "",
    ]
    rows = []
    others = DESIGN[1:]
    full_other = int(np.prod([grid[c].nunique() for c in others]))
    for lig, sub in ext.groupby("Ligand_SMILES"):
        present = sub[others].astype(str).agg("|".join, axis=1)
        absent_levels = {
            c: sorted(set(grid[c].astype(str)) - set(sub[c].astype(str))) for c in others
        }
        absent = "; ".join(f"{c}: {v}" for c, v in absent_levels.items() if v) or "none"
        rows.append(
            [
                f"`{lig}`",
                len(sub),
                f"{present.nunique()} of {full_other}",
                int(present.duplicated().sum()),
                absent,
            ]
        )
    lines += _table(
        rows,
        [
            "Ligand",
            "Runs",
            "Distinct base×solvent×conc×T",
            "Duplicates",
            "Main-grid levels never used",
        ],
    )
    in_grid = ext["Ligand_SMILES"].isin(set(grid["Ligand_SMILES"])).sum()
    lines += [
        "",
        f"- Missing values: {int(ext.drop(columns=['yield']).isna().sum().sum())} in "
        f"the design columns. Extended-set ligands also in the main grid: {int(in_grid)} "
        f"rows (expected 0).",
        "",
    ]
    return lines


def audit_hypbo() -> list[str]:
    comb_path = RAW / "hypbo" / "her_data_combined.csv"
    comb = pd.read_csv(comb_path)
    bb = comb[comb["Who"] == "BB"].reset_index(drop=True)
    sc = comb[comb["Who"] == "SC"].reset_index(drop=True)
    test_rows = hypbo_bb_test_split(bb[COMPONENTS])
    write_split(
        SPLITS / "hypbo_bb_test.json",
        "hypbo_bb_test",
        test_rows,
        len(bb),
        "Row positions within the BB subset of her_data_combined.csv (equivalently "
        "her_data_bb.csv). Strata: campaign fifth x control/search; seeded; drawn from "
        "inputs only (gymlab.validate.splits).",
    )
    test_mask = np.zeros(len(bb), dtype=bool)
    test_mask[test_rows] = True
    bb_cal_val = bb[~test_mask]
    lines = [
        "## 3. HypBO / Burger et al. formulation data",
        "",
        f"File `data/raw/hypbo/her_data_combined.csv` (SHA-256 {_sha(comb_path)}…): "
        f"{len(comb)} rows; BB {len(bb)}, SC {len(sc)}.",
        "",
        "**Test split drawn first.** "
        f"{len(test_rows)} BB rows ({100 * len(test_rows) / len(bb):.1f}%) are set aside "
        f"as the test tier. They are stratified by campaign fifth × control/search row, "
        f"seed {HYPBO_SEED}, drawn from inputs only (D-026). They are listed in "
        "`data/splits/hypbo_bb_test.json` and **excluded from every outcome summary "
        "below**.",
        "",
    ]
    ctrl = is_control(bb[COMPONENTS])
    lines += [
        f"- BB control rows (P10 and L-cysteine only): {int(ctrl.sum())}; in the test "
        f"split: {int(ctrl[test_mask].sum())}. Search rows in the test split: "
        f"{int((~ctrl[test_mask]).sum())}.",
        "",
    ]
    lines += ["**Component amounts (inputs; P10 in mg, others in mL of stock).**", ""]
    rows = []
    for name, d in (("BB", bb), ("SC", sc)):
        for c in COMPONENTS:
            v = d[c]
            rows.append(
                [
                    name,
                    c,
                    _f(v.min(), 3),
                    _f(v.median(), 3),
                    _f(v.max(), 3),
                    _f(100 * (v.abs() > 0.05).mean(), 1) + "%",
                    int((v < 0).sum()),
                    int(v.isna().sum()),
                ]
            )
    lines += _table(
        rows, ["Subset", "Component", "min", "median", "max", "share used", "< 0", "missing"]
    )
    liq = [c for c in COMPONENTS if c != "P10-MIX1"]
    lines += [""]
    for name, d in (("BB", bb), ("SC", sc)):
        tot = d[liq].sum(axis=1)
        dup_in = int(d[COMPONENTS].round(6).duplicated().sum())
        lines.append(
            f"- {name}: total liquid {tot.min():.3f}–{tot.max():.3f} mL (limit 5 mL); "
            f"duplicated input rows {dup_in}; exact duplicate rows "
            f"{int(d.duplicated().sum())}."
        )
    lines += [
        "",
        "**Target (µmol H₂ in 60 min), marginal only.** BB excludes the test split; "
        "SC is a separate batch.",
        "",
    ]
    rows = []
    for name, d in (("BB (calibration and validation)", bb_cal_val), ("SC", sc)):
        s = outcome_summary(d["Target"])
        rows.append(
            [
                name,
                s["n"],
                s["missing"],
                s["zeros"],
                _f(100 * s["zero_share"], 1) + "%",
                s["negative"],
                _f(s["q00"]),
                _f(s["q25"]),
                _f(s["q50"]),
                _f(s["q75"]),
                _f(s["q100"]),
                _f(s["mean"]),
                _f(s["sd"]),
            ]
        )
    lines += _table(
        rows,
        [
            "Subset",
            "n",
            "missing",
            "exactly 0",
            "share 0",
            "< 0",
            "min",
            "25%",
            "median",
            "75%",
            "max",
            "mean",
            "sd",
        ],
    )
    zero_share = outcome_summary(bb_cal_val["Target"])["zero_share"]
    lines += [
        "",
        f"- M6 rule (Section 8.3: use M6 only if zeros are ≥ 5% of BB): BB zero share "
        f"{100 * zero_share:.1f}%, so M6 is "
        f"{'used' if zero_share >= 0.05 else 'not used'} for the formulation world.",
        "- No Target statistics by component, amount or batch are computed (R18).",
        "",
    ]
    hist_edges = [0, 1e-9, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35]
    for name, d in (("BB (calibration and validation)", bb_cal_val), ("SC", sc)):
        h = histogram(d["Target"], hist_edges)
        h[0] = ("exactly 0", h[0][1])
        h[1] = ("(0, 2)", h[1][1])
        lines += [f"Histogram of Target, {name}:", ""]
        lines += _table([[lab, c] for lab, c in h], ["Target bin (µmol)", "Count"])
        lines += [""]
    return lines


def main() -> int:
    lines = [
        "# Phase 0 data audit (P0.6)",
        "",
        "Generated by `uv run python -m gymlab.validate.audit`; do not edit by hand. "
        "**Marginal summaries only**: distributions, share of zeros, ranges, duplicates, design "
        "completeness. Nothing here is grouped by factor level, and no interaction, optimum or "
        "landscape statistic is computed (R18). Test tiers get structure only (D-017). The "
        "descriptor notes (P0.5) were committed before this audit was first run (commit "
        "0348c06).",
        "",
    ]
    lines += audit_shields()
    lines += audit_shields_extended()
    lines += audit_hypbo()
    out = ROOT / "reports" / "phase0_data_audit.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
