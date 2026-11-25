"""Indicative engine timings against EXECUTION_PLAN.md Section 5.5 ("to check and not promise"):
the full Shields pool of 1,728 designs in under 1 s per world with the reduced form, and
under 30 s with the ODE, on one CPU core.

Usage:  uv run python checks/engine_performance.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import jax
import jax.numpy as jnp
import numpy as np

from gymlab.kinetics import modules
from gymlab.kinetics.reduced import reduced_yield
from gymlab.kinetics.solve import make_solver

N = 1728
rng = np.random.default_rng(0)
k_cat = rng.lognormal(np.log(1 / 24), 1.5, N) * 50
k_side = k_cat * rng.uniform(0.05, 0.5, N)
k_dec = rng.lognormal(np.log(0.5 / 24), 1.0, N)
K_S = np.full(N, 50.0)
c0 = np.full(N, 0.0045)
t = np.full(N, 24.0)

reduced = jax.jit(jax.vmap(reduced_yield))
args = [jnp.asarray(a) for a in (k_cat, k_side, k_dec, K_S, c0, t)]
reduced(*args).block_until_ready()  # compile
start = time.perf_counter()
reduced(*args).block_until_ready()
t_reduced = time.perf_counter() - start

solver = make_solver(modules.t1_cycle_rhs, c_ref=0.1)
p = np.stack([modules.param_vector({"k_cat": a, "k_side": b, "K_S": c, "k_dec": d})
              for a, b, c, d in zip(k_cat, k_side, K_S, k_dec, strict=True)])  # fmt: skip
y0 = np.stack([modules.initial_state(0.1, 0.0045)] * N)
solver(jnp.asarray(y0[:2]), jnp.asarray(p[:2]), jnp.asarray(t[:2])).block_until_ready()
start = time.perf_counter()
solver(jnp.asarray(y0), jnp.asarray(p), jnp.asarray(t)).block_until_ready()
t_ode = time.perf_counter() - start

print(f"reduced form, {N} designs: {t_reduced:.4f} s (target < 1 s)")
print(f"ODE (T1 cycle model), {N} designs: {t_ode:.2f} s (target < 30 s)")
