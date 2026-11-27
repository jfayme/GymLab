"""Parameter recovery and simulation-based calibration (EXECUTION_PLAN.md, Section 8.5; P1.5).

    uv run python -m gymlab.calibrate.sbc run --n 100 --workers 5 [--config toy_two_substrate]
    uv run python -m gymlab.calibrate.sbc report

For each simulation i (seeded by (seed, i)):

1. draw "true" parameters from the model's own prior (the same PyMC model the fits use),
   with the noise-free yields of that draw at the chosen designs (the model's ``mu_pool``;
   the worlds' truth is not used, Section 3.3);
2. simulate n_cal measured yields at random designs of the pool, with that draw's noise and
   detection limit (failed runs are not part of a fit);
3. fit by NUTS through a DataGuard holding only those rows;
4. record each scalar parameter's rank among the posterior draws, its posterior mean and
   variance, and the fit diagnostics.

Ranks of a calibrated inference are uniform (Talts et al. 2018). Contraction
1 − var_post / var_prior < 0.2 marks a parameter as prior-driven (Section 6.7). Such
parameters set how much generated worlds vary, rather than being errors.

Results go to data/processed/sbc/<chemistry>_ncal<n>.jsonl, one line per simulation
(resumable). Slopes fixed at zero by ``process_descriptors`` are not tracked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "sbc"
SEED = 20261125
CONFIGS = ("shields_direct_arylation", "toy_two_substrate")


def scalar_parameters(draw: dict[str, Any], spec: Any) -> dict[str, np.ndarray]:
    """Flatten the scalar quantities SBC tracks (values have trailing parameter axes)."""
    out: dict[str, np.ndarray] = {}
    masked = set(spec.beta_mask)
    for j, p in enumerate(spec.processes):
        out[f"alpha_{p}"] = np.asarray(draw["alpha"])[..., j]
        if spec.has_order:
            out[f"order_{p}"] = np.asarray(draw["order"])[..., j]
        if "energy" in draw:
            out[f"E_{p}"] = np.asarray(draw["energy"])[..., j]
        for m, ref in enumerate(spec.descriptor_names):
            if (j, m) not in masked:
                out[f"beta_{p}[{ref}]"] = np.asarray(draw["beta"])[..., j, m]
    for k in (
        "ln_K_iA",
        "ln_K_A",
        "ln_K_B",
        "gate_theta",
        "gate_width",
        "sigma_abs",
        "sigma_rel",
        "sigma_tot",
        "noise_w",
    ):
        if k in draw:
            out[k] = np.asarray(draw[k])
    for k in draw:
        if str(k).startswith("tau_"):
            out[str(k)] = np.asarray(draw[k])
    return out


def _context(config: str) -> tuple[Any, ...]:
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import load_priors
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import default_encoder

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{config}.yaml")
    priors = load_priors(cfg.chemistry)
    enc = default_encoder(cfg)
    pool = candidate_pool(cfg)
    spec = model_spec(cfg, enc, priors)
    return cfg, priors, enc, pool, spec


def one_simulation(
    i: int, n_cal: int, seed: int, config: str = CONFIGS[0], target_accept: float = 0.99
) -> dict[str, Any]:
    import pymc as pm

    from gymlab.calibrate.fit import fit
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.model import build_model
    from gymlab.worlds.measurement import OK, measure
    from gymlab.worlds.params import NoiseParams

    _cfg, priors, enc, pool, spec = _context(config)
    ss = np.random.SeedSequence([seed, i])
    s_prior, s_rows, s_noise, s_fit = (int(x) for x in ss.generate_state(4))
    rows = sorted(np.random.default_rng(s_rows).choice(len(pool), n_cal, replace=False).tolist())
    e_cal = enc.encode(pool.iloc[rows])
    with build_model(spec, priors, e_cal, pool=e_cal):
        prior = pm.sample_prior_predictive(draws=1, random_seed=s_prior).prior
    truth_draw = {k: prior[k].values[0, 0] for k in prior.data_vars}
    from gymlab.calibrate.noise import pair as noise_pair

    first, second = noise_pair(truth_draw, spec.noise_form)
    noise = NoiseParams(float(first), float(second), spec.lod, p_fail=0.0, y_max=spec.y_high,
                        form=spec.noise_form)  # fmt: skip
    obs = measure(np.asarray(truth_draw["mu_pool"]), noise, np.random.default_rng(s_noise))
    y = np.where(obs.status == OK, obs.value, 0.0)  # "< LOD" enters the fit as a censored zero
    guard = DataGuard.build(f"sbc_{config}_{i}", calibration=rows)
    start = time.perf_counter()
    idata, diag = fit(spec, priors, guard, rows, e_cal, y, seed=s_fit, target_accept=target_accept)
    post = idata.posterior
    post_draw = {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}
    true_s = scalar_parameters(truth_draw, spec)
    post_s = scalar_parameters(post_draw, spec)
    return {
        "i": i,
        "n_cal": n_cal,
        "zeros": int((y == 0).sum()),
        "seconds": time.perf_counter() - start,
        "accepted": diag.accepted,
        "retried": "gymlab_retry" in idata.attrs,
        "diagnostics": diag.__dict__,
        "params": {
            k: {
                "true": float(true_s[k]),
                "rank": int(np.sum(post_s[k] < true_s[k])),
                "n_draws": int(post_s[k].size),
                "mean": float(post_s[k].mean()),
                "var": float(post_s[k].var()),
            }
            for k in true_s
        },
    }


def _worker(args: tuple[int, int, int, str]) -> str:
    return json.dumps(one_simulation(*args))


def model_version(config: str) -> int:
    from gymlab.config import load_config

    return int(load_config(ROOT / "configs" / "chemistry" / f"{config}.yaml").version)


def results_path(config: str, n_cal: int) -> Path:
    """Resumable results, one file per model version, so a new version never reuses old runs
    (version 1 keeps its original file name)."""
    v = model_version(config)
    return OUT / (f"{config}_ncal{n_cal}.jsonl" if v == 1 else f"{config}_v{v}_ncal{n_cal}.jsonl")


def report_name() -> str:
    v = max(model_version(c) for c in CONFIGS)
    return "phase1_sbc.md" if v == 1 else f"phase1_sbc_v{v}.md"


def run(n: int, n_cal: int, seed: int, workers: int, config: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = results_path(config, n_cal)
    done = set()
    if path.exists():
        done = {json.loads(line)["i"] for line in path.read_text(encoding="utf-8").splitlines()}
    todo = [(i, n_cal, seed, config) for i in range(n) if i not in done]
    print(f"{len(done)} done, {len(todo)} to run with {workers} workers", flush=True)
    with open(path, "a", encoding="utf-8") as fh:
        for task, line, error in run_tasks(_worker, todo, workers):
            if error is not None:  # not recorded, so a rerun retries it (D-059)
                print(f"sim {task[0]}: ERROR {short_error(error)}\n{error}", flush=True)
                continue
            fh.write(line + "\n")
            fh.flush()
            rec = json.loads(line)
            print(f"sim {rec['i']}: {rec['seconds']:.0f} s, accepted={rec['accepted']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.calibrate.sbc")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--n-cal", type=int, default=50)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--config", choices=CONFIGS, default=CONFIGS[0])
    rep = sub.add_parser("report")
    rep.add_argument("--n-cal", type=int, default=50)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.n, args.n_cal, args.seed, args.workers, args.config)
    else:
        from gymlab.calibrate.sbc_report import write_report

        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        print(write_report([results_path(c, args.n_cal) for c in CONFIGS], report_name()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
