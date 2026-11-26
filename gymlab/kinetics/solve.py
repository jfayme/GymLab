"""ODE solution of compiled networks (EXECUTION_PLAN.md, Section 5.5).

diffrax with the stiff solver Kvaerno5, a PID step-size controller (rtol 1e-6, atol 1e-10)
and at most 10,000 steps, in float64. The implicit stages are solved by a full Newton
iteration (optimistix), and the first step size is chosen automatically. diffrax's default
chord iteration, started from a fixed small step, could stall in endless step rejections
(found by the Hypothesis mass-balance test; docs/decisions.md, D-033).

Concentrations are scaled by c_ref and time by each design's reaction time, so every solve runs
over τ ∈ [0, 1] and the tolerances mean the same thing for every design. Solutions are jitted
per network and vmapped over designs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import optimistix as optx

import gymlab.kinetics  # noqa: F401  (float64)
from gymlab.kinetics.network import CompiledNetwork

RTOL = 1e-6
ATOL = 1e-10
MAX_STEPS = 10_000


@dataclass(frozen=True)
class SolverSettings:
    rtol: float = RTOL
    atol: float = ATOL
    max_steps: int = MAX_STEPS
    newton_rtol: float = 1e-8
    newton_atol: float = 1e-12
    method: str = "kvaerno5"  # or "tsit5" (explicit) for non-stiff models inside NUTS (D-035)
    # A solve that fails (step limit) raises by default. With nan_on_failure it returns NaN
    # instead, so that NUTS rejects the proposal rather than crashing (D-037).
    nan_on_failure: bool = False


RHS = Callable[[Any, Any], Any]  # (c, params) -> dc/dt


def _solve_scaled(
    rhs: RHS, c0: Any, params: Any, t_end: Any, c_ref: float, n_out: int, s: SolverSettings
) -> Any:
    """Solve dc/dt = rhs(c, p) on [0, t_end]; return c at n_out equally spaced fractions."""

    def f(tau: Any, y: Any, args: Any) -> Any:
        return t_end * rhs(c_ref * y, args) / c_ref

    ts = jnp.linspace(0.0, 1.0, n_out) if n_out > 1 else jnp.array([1.0])
    if s.method == "tsit5":
        solver: Any = diffrax.Tsit5()
    else:
        solver = diffrax.Kvaerno5(root_finder=optx.Newton(rtol=s.newton_rtol, atol=s.newton_atol))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(f),
        solver,
        t0=0.0,
        t1=1.0,
        dt0=None,
        y0=c0 / c_ref,
        args=params,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=s.rtol, atol=s.atol),
        max_steps=s.max_steps,
        throw=not s.nan_on_failure,
    )
    if s.nan_on_failure:
        return jnp.where(sol.result == diffrax.RESULTS.successful, c_ref * sol.ys, jnp.nan)
    return c_ref * sol.ys


def make_solver(
    rhs: RHS, c_ref: float, n_out: int = 1, settings: SolverSettings | None = None
) -> Callable[[Any, Any, Any], Any]:
    """A jitted, vmapped solver: (c0 (B, S), params (B, P), t_end (B,)) -> (B, n_out, S)."""
    s = settings or SolverSettings()

    def one(c0: Any, params: Any, t_end: Any) -> Any:
        return _solve_scaled(rhs, c0, params, t_end, c_ref, n_out, s)

    return jax.jit(jax.vmap(one))


_SOLVERS: dict[tuple[int, float, int, SolverSettings], tuple[Any, Any]] = {}


def network_solver(
    net: CompiledNetwork, c_ref: float, n_out: int = 1, settings: SolverSettings | None = None
) -> Callable[[Any, Any, Any], Any]:
    """Solver for a compiled network; params are its rate-constant vectors (B, K).

    Compiled once per (network, c_ref, n_out, settings) and cached; the cache holds the network
    itself, so its id cannot be reused while the entry lives.
    """
    s = settings or SolverSettings()
    key = (id(net), float(c_ref), int(n_out), s)
    if key not in _SOLVERS:
        _SOLVERS[key] = (net, make_solver(net.rhs, c_ref, n_out, s))
    return _SOLVERS[key][1]  # type: ignore[no-any-return]


def solve_network(
    net: CompiledNetwork,
    c0: Any,
    k: Any,
    t_end: Any,
    c_ref: float = 1.0,
    n_out: int = 1,
    check_detailed_balance: bool = True,
) -> Any:
    """Convenience wrapper: batch arrays in, numpy-like array out, shape (B, n_out, S)."""
    import numpy as np

    c0 = jnp.atleast_2d(jnp.asarray(c0, dtype=jnp.float64))
    k = jnp.atleast_2d(jnp.asarray(k, dtype=jnp.float64))
    t_end = jnp.atleast_1d(jnp.asarray(t_end, dtype=jnp.float64))
    if check_detailed_balance and net.reversible:
        for row in np.asarray(k):
            net.check_detailed_balance(row)
    return network_solver(net, c_ref, n_out)(c0, k, t_end)
