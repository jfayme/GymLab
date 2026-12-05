"""Kinetic engine: mass-action networks, templates, modules, solver (EXECUTION_PLAN.md, Section 5).

Importing this package switches JAX to float64 (CLAUDE.md: use float64 in JAX). The engine
itself is built in Phase 1 (P1.1).
"""

try:
    import jax

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
except ImportError:
    pass  # web runtime uses pure NumPy for reduced-form world evaluation
