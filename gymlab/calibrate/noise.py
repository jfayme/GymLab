"""Measurement noise forms (Section 6.2; D-075, change 2).

- **affine** (versions 1 and 2): σ = σ_abs + σ_rel·μ. The scatter grows with the true yield and
  is largest at 100%.
- **bounded** (version 3): σ = σ_tot·√(w + (1 − w)·4p(1 − p)), with p = μ / y_max. One total
  scale σ_tot (the scatter at p = 0.5) and one share w ∈ (0, 1) setting the floor σ_tot·√w at
  both ends of the range: a yield near 0% or 100% cannot scatter by ±15 points. It also removes
  the ridge between σ_abs and σ_rel that made version 2's fits mix poorly (D-061). Under this
  form the likelihood censors at the same thresholds the world's ``measure()`` reports at.

The priors file chooses the form (``noise.form``; affine when absent). Every function here works
on NumPy arrays and on PyTensor variables alike.
"""

from __future__ import annotations

from typing import Any

AFFINE, BOUNDED = "affine", "bounded"


def form_of(priors_raw: dict[str, Any]) -> str:
    form = str(priors_raw.get("noise", {}).get("form", AFFINE))
    if form not in (AFFINE, BOUNDED):
        raise ValueError(f"noise.form must be {AFFINE!r} or {BOUNDED!r}, got {form!r}")
    return form


def names(form: str) -> tuple[str, str]:
    """The two noise parameters, as the model and its draws name them."""
    return ("sigma_abs", "sigma_rel") if form == AFFINE else ("sigma_tot", "noise_w")


def sd(mu: Any, a: Any, b: Any, form: str, y_max: float = 100.0) -> Any:
    """Noise sd at true yield ``mu``: (a, b) = (σ_abs, σ_rel) or (σ_tot, w)."""
    if form == AFFINE:
        return a + b * mu
    p = mu / y_max
    return a * (b + (1.0 - b) * 4.0 * p * (1.0 - p)) ** 0.5


def pair(draw: Any, form: str) -> tuple[Any, Any]:
    first, second = names(form)
    return draw[first], draw[second]
