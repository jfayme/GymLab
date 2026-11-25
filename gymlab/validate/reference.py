"""Reference trajectories for M9 (P0.7; plan R14): EDBO GP-EI runs and the human game.

    uv run python -m gymlab.validate.reference

Writes long-format tables to the git-ignored ``data/processed/reference_trajectories/`` and a
report, ``reports/phase0_reference_trajectories.md``, that checks the extraction against
statements in the Shields SI (pp. 82-83). Best-so-far curves describe optimiser behaviour; no
landscape statistic of the grid is computed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "reference_trajectories"
BATCH = 5
N_EXP = 100


def gp_ei_long() -> pd.DataFrame:
    raw = pd.read_csv(
        RAW / "shields_reference" / "arylation_bo_results_GP-EI_bs=5.csv", index_col=0
    )
    a = raw.to_numpy(dtype=float)
    runs, steps = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
    return pd.DataFrame({
        "run": runs.ravel(),
        "experiment": steps.ravel() + 1,
        "batch": steps.ravel() // BATCH + 1,
        "yield": a.ravel(),
        "best_so_far": np.maximum.accumulate(a, axis=1).ravel(),
    })  # fmt: skip


def human_long() -> pd.DataFrame:
    raw = pd.read_csv(RAW / "shields_reference" / "arylation_game_summary.csv")
    rows = []
    for player, r in raw.iterrows():
        best = -np.inf
        for i in range(1, N_EXP + 1):
            y = r[f"yield_{i}"]
            if pd.isna(y):
                continue
            best = max(best, float(y))
            rows.append({
                "player": int(str(player)), "area": r["area"], "expertise": r["expertise"],
                "experience": r["experience"], "experiment": i, "batch": (i - 1) // BATCH + 1,
                "ligand": r[f"ligand_{i}"], "base": r[f"base_{i}"], "solvent": r[f"solvent_{i}"],
                "concentration": float(r[f"conc_{i}"]), "temperature": float(r[f"temp_{i}"]),
                "yield": float(y), "best_so_far": best,
            })  # fmt: skip
    return pd.DataFrame(rows)


def grid_lookup() -> dict[tuple[str, str, str, float, float], float]:
    """(ligand, base, solvent, concentration, temperature) names -> grid yield."""
    d = RAW / "shields"
    grid = pd.read_csv(d / "experiment_index.csv")

    def names(file: str, smiles: str, name: str) -> dict[str, str]:
        table = pd.read_csv(d / file)
        return dict(zip(table[smiles].astype(str), table[name].astype(str), strict=True))

    lig = names("ligand-list.csv", "Ligand_SMILES", "Ligand")
    base = names("base-list.csv", "Base_SMILES", "Base")
    solv = names("solvent-list.csv", "Solvent_SMILES", "Solvent")
    keys = zip(
        grid["Ligand_SMILES"].astype(str).map(lig),
        grid["Base_SMILES"].astype(str).map(base),
        grid["Solvent_SMILES"].astype(str).map(solv),
        grid["Concentration"].astype(float).round(3),
        grid["Temp_C"].astype(float).round(1),
        strict=True,
    )
    return dict(zip(keys, grid["yield"].astype(float), strict=True))


def batch_curves(bo: pd.DataFrame, human: pd.DataFrame, ceiling: float) -> pd.DataFrame:
    """Per batch: BO mean max-observed yield; human raw mean and its lower and upper bounds."""
    n_batches = N_EXP // BATCH
    bo_b = bo.groupby(["run", "batch"])["best_so_far"].max().unstack()
    hb = human.groupby(["player", "batch"])["best_so_far"].max().unstack()
    hb = hb.reindex(columns=range(1, n_batches + 1))
    lower = hb.ffill(axis=1)  # stopped players keep their best (SI p. 82)
    played = hb.notna().to_numpy()
    last = played.shape[1] - 1 - np.argmax(played[:, ::-1], axis=1)  # last batch played
    after = np.arange(played.shape[1])[None, :] > last[:, None]
    upper = pd.DataFrame(np.where(after, ceiling, lower.to_numpy()), columns=lower.columns)
    return pd.DataFrame({
        "batch": range(1, n_batches + 1),
        "bo_mean": bo_b.mean().to_numpy(),
        "bo_sd": bo_b.std().to_numpy(),
        "human_raw_mean": hb.mean().to_numpy(),
        "human_raw_n": hb.notna().sum().to_numpy(),
        "human_lower_mean": lower.mean().to_numpy(),
        "human_upper_mean": upper.mean().to_numpy(),
    })  # fmt: skip


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bo, human = gp_ei_long(), human_long()
    bo.to_csv(OUT / "gp_ei_bs5_long.csv", index=False, lineterminator="\n")
    human.to_csv(OUT / "human_game_long.csv", index=False, lineterminator="\n")
    lookup = grid_lookup()
    ceiling = max(lookup.values())

    keys = list(zip(human.ligand, human.base, human.solvent, human.concentration.round(3),
                    human.temperature.round(1), strict=True))  # fmt: skip
    found = [k in lookup for k in keys]
    agree = [
        abs(lookup[k] - y) < 1e-6 for k, y, f in zip(keys, human["yield"], found, strict=True) if f
    ]
    grid_values = set(np.round(list(lookup.values()), 2))
    bo_in_grid = float(np.isin(np.round(bo["yield"], 2), list(grid_values)).mean())

    curves = batch_curves(bo, human, ceiling)
    curves.to_csv(OUT / "batch_curves.csv", index=False, lineterminator="\n")

    best_h = human.groupby("player")["best_so_far"].max()
    best_bo = bo.groupby("run")["best_so_far"].max()
    h1 = human[human.batch == 1].groupby("player")["best_so_far"].max()
    b1 = bo[bo.batch == 1].groupby("run")["best_so_far"].max()
    t, p = stats.ttest_ind(h1, b1, equal_var=False)
    played = human.groupby("player")["experiment"].max()

    checks = [
        ("Human players within 1% of the maximum yield", "28/50 (SI p. 82)",
         f"{int((best_h >= 0.99 * ceiling).sum())}/{len(best_h)}"),
        ("Human players within 5% of the maximum yield", "32/50 (SI p. 82)",
         f"{int((best_h >= 0.95 * ceiling).sum())}/{len(best_h)}"),
        ("BO runs reaching the optimal yield", "100% (SI p. 82)",
         f"{100 * float((best_bo >= ceiling).mean()):.0f}% "
         f"({int((best_bo >= ceiling).sum())}/{len(best_bo)})"),
        ("Batch 1 max observed yield, human vs BO, Welch t-test", "t = 2.99, p = 0.0035 (SI p. 83)",
         f"t = {float(t):.2f}, p = {float(p):.4f}"),
    ]  # fmt: skip
    lines = [
        "# Phase 0 reference trajectories (P0.7)",
        "",
        "Generated by `uv run python -m gymlab.validate.reference`; do not edit by hand. Tables "
        "are in the git-ignored `data/processed/reference_trajectories/` (`gp_ei_bs5_long.csv`, "
        "`human_game_long.csv`, `batch_curves.csv`).",
        "",
        "## Extraction",
        "",
        f"- **EDBO GP-EI** (`arylation_bo_results_GP-EI_bs=5.csv`): {bo.run.nunique()} runs × "
        f"{bo.experiment.max()} experiments, batch 5. Each cell is the yield of that experiment; "
        f'best-so-far is the running maximum. This matches SI Fig. S51 ("BO performance over 50 '
        f'random initializations ... EI ... batch size = 5", SI p. 75). {100 * bo_in_grid:.1f}% '
        "of the GP-EI yields are values that occur in the grid.",
        f"- **Human game** (`arylation_game_summary.csv`): {human.player.nunique()} players, "
        f"{len(human)} experiments ({played.min()}–{played.max()} per player; "
        f"{int((played % BATCH != 0).sum())} players end on an incomplete batch). Rules: batches "
        "of 5, up to 20 batches, with stopping allowed (SI p. 76).",
        f"- **Consistency with the grid:** {sum(found)}/{len(found)} human experiments name a "
        f"design in the 1,728 grid, and {sum(agree)}/{len(agree)} of those report exactly the "
        "grid's yield.",
        "",
        "## Checks against the published statements",
        "",
        "| Statement | Published | Reproduced |",
        "| --- | --- | --- |",
        *[f"| {a} | {b} | {c} |" for a, b, c in checks],
        "",
        "## Batch curves (mean maximum observed yield, %)",
        "",
        "Human bounds as in SI p. 82: the lower bound assumes stopped players find nothing better; "
        "the upper bound assumes they reach the maximum in their next batch. The raw mean averages "
        "only the players still playing.",
        "",
        "| Batch | BO mean (sd) | Human raw mean (n) | Human lower | Human upper |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {bt} | {bm:.1f} ({bs:.1f}) | {hm:.1f} ({hn}) | {lo:.1f} | {up:.1f} |"
            for bt, bm, bs, hm, hn, lo, up in zip(
                *(curves[c].to_list() for c in curves.columns), strict=True
            )
        ],
        "",
        "Published shape (SI p. 82, Figs S57–S60): the raw human average closely follows the "
        "lower bound until batch 11, and the upper bound closely follows the BO average. Compare "
        "the columns above.",
        "",
    ]
    (ROOT / "reports" / "phase0_reference_trajectories.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("\n".join(f"{a}: published {b}; reproduced {c}" for a, b, c in checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
