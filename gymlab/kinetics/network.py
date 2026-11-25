"""Mass-action reaction networks: the engine's core data structure (EXECUTION_PLAN.md, Section 5.7).

A network is a set of species and reactions. Each reaction has reactant and product
stoichiometry, a named rate constant, an optional reverse rate constant, and optional
reaction orders. The orders default to the reactant stoichiometry (mass action). A species
may carry an order without being consumed, as a catalyst in an empirical rate law does
(Summit's MIT cases, half order in catalyst).

    r_j = k_j · Π_i c_i^{o_ji}          dc/dt = Nᵀ r

The compiler expands reversible reactions into forward and reverse rows, finds the conserved
totals (the left null space of N), and checks detailed balance. Around every closed cycle
of reversible steps, Σ z_j ln(k_f,j / k_r,j) = 0 must hold (Wegscheider's condition), and
inconsistent constants are refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import null_space

from gymlab.config.loader import read_yaml

LIBRARY = Path(__file__).resolve().parent / "library"


class ThermodynamicInconsistencyError(ValueError):
    """Reversible steps around a closed cycle violate detailed balance."""


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: dict[str, float]
    products: dict[str, float]
    k: str
    reverse: str | None = None
    orders: dict[str, float] | None = None
    note: str | None = None


@dataclass(frozen=True)
class Network:
    name: str
    species: tuple[str, ...]
    reactions: tuple[Reaction, ...]
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        known = set(self.species)
        if len(known) != len(self.species):
            raise ValueError(f"{self.name}: duplicate species")
        names = [r.name for r in self.reactions]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate reaction names")
        for r in self.reactions:
            for part in (r.reactants, r.products, r.orders or {}):
                unknown = set(part) - known
                if unknown:
                    raise ValueError(f"{self.name}.{r.name}: unknown species {sorted(unknown)}")
            if r.reverse is not None and r.orders is not None:
                raise ValueError(f"{self.name}.{r.name}: a reversible step must be elementary")
            if any(v < 0 for v in [*r.reactants.values(), *r.products.values()]):
                raise ValueError(f"{self.name}.{r.name}: negative stoichiometry")

    @property
    def rate_constants(self) -> tuple[str, ...]:
        names: list[str] = []
        for r in self.reactions:
            for k in (r.k, r.reverse):
                if k is not None and k not in names:
                    names.append(k)
        return tuple(names)

    def compile(self) -> CompiledNetwork:
        sp = {s: i for i, s in enumerate(self.species)}
        kn = {k: i for i, k in enumerate(self.rate_constants)}
        stoich, orders, kidx, labels = [], [], [], []
        rev_rows: list[tuple[int, int, int]] = []  # (row of net change, forward k, reverse k)
        for r in self.reactions:
            net = np.zeros(len(sp))
            o = np.zeros(len(sp))
            for s, v in r.reactants.items():
                net[sp[s]] -= v
            for s, v in r.products.items():
                net[sp[s]] += v
            for s, v in (r.orders if r.orders is not None else r.reactants).items():
                o[sp[s]] = v
            stoich.append(net)
            orders.append(o)
            kidx.append(kn[r.k])
            labels.append(r.name)
            if r.reverse is not None:
                o_rev = np.zeros(len(sp))
                for s, v in r.products.items():
                    o_rev[sp[s]] = v
                rev_rows.append((len(stoich) - 1, kn[r.k], kn[r.reverse]))
                stoich.append(-net)
                orders.append(o_rev)
                kidx.append(kn[r.reverse])
                labels.append(r.name + "_rev")
        return CompiledNetwork(
            name=self.name,
            species=self.species,
            rate_constants=self.rate_constants,
            reaction_labels=tuple(labels),
            stoich=np.asarray(stoich, dtype=np.float64),
            orders=np.asarray(orders, dtype=np.float64),
            k_index=np.asarray(kidx, dtype=np.int64),
            reversible=tuple(rev_rows),
        )


@dataclass(frozen=True)
class CompiledNetwork:
    name: str
    species: tuple[str, ...]
    rate_constants: tuple[str, ...]
    reaction_labels: tuple[str, ...]
    stoich: np.ndarray  # (R, S) net change per reaction row
    orders: np.ndarray  # (R, S) reaction orders
    k_index: np.ndarray  # (R,) index into the rate-constant vector
    reversible: tuple[tuple[int, int, int], ...]

    def species_index(self, name: str) -> int:
        return self.species.index(name)

    def k_vector(self, values: dict[str, float]) -> np.ndarray:
        missing = set(self.rate_constants) - set(values)
        if missing:
            raise ValueError(f"{self.name}: missing rate constants {sorted(missing)}")
        return np.asarray([float(values[k]) for k in self.rate_constants], dtype=np.float64)

    def rates(self, c: Any, k: Any) -> Any:
        """Rate of every reaction row (JAX-traceable). Negative concentrations count as zero."""
        import jax.numpy as jnp

        cpos = jnp.clip(c, 0.0, None)
        terms = jnp.where(self.orders == 0.0, 1.0, cpos[None, :] ** self.orders)
        return k[self.k_index] * jnp.prod(terms, axis=1)

    def rhs(self, c: Any, k: Any) -> Any:
        """dc/dt = Nᵀ r (JAX-traceable)."""
        return self.stoich.T @ self.rates(c, k)

    def conservation_laws(self, tol: float = 1e-10) -> np.ndarray:
        """Rows l with l · N_jᵀ = 0 for every reaction: linear combinations conserved in time."""
        if self.stoich.size == 0:
            return np.eye(len(self.species))
        basis = null_space(self.stoich, rcond=tol)  # (S, m): stoich @ basis = 0
        return np.asarray(basis.T)

    def check_detailed_balance(self, k: np.ndarray, tol: float = 1e-8) -> None:
        """Refuse constants that violate Wegscheider's condition around a closed cycle."""
        if len(self.reversible) < 2:
            return
        n_rev = np.asarray([self.stoich[row] for row, _, _ in self.reversible])  # (Rrev, S)
        cycles = null_space(n_rev.T)  # (Rrev, m): combinations with zero net change
        if cycles.size == 0:
            return
        ln_keq = np.asarray([np.log(k[f]) - np.log(k[r]) for _, f, r in self.reversible])
        violation = np.abs(cycles.T @ ln_keq)
        if np.any(violation > tol):
            raise ThermodynamicInconsistencyError(
                f"{self.name}: detailed balance violated around a closed cycle "
                f"(|Σ z ln K| = {violation.max():.3g})"
            )


def network_from_dict(raw: dict[str, Any]) -> Network:
    reactions = tuple(
        Reaction(
            name=str(r["name"]),
            reactants={str(s): float(v) for s, v in r.get("reactants", {}).items()},
            products={str(s): float(v) for s, v in r.get("products", {}).items()},
            k=str(r["k"]),
            reverse=r.get("reverse"),
            orders=None if r.get("orders") is None
            else {str(s): float(v) for s, v in r["orders"].items()},
            note=r.get("note"),
        )
        for r in raw["reactions"]
    )  # fmt: skip
    known = {"name", "species", "reactions", "source"}
    return Network(
        name=str(raw["name"]),
        species=tuple(str(s) for s in raw["species"]),
        reactions=reactions,
        source=raw.get("source"),
        meta={k: v for k, v in raw.items() if k not in known},
    )


def load_network(name: str, library: Path = LIBRARY) -> Network:
    """A network from ``kinetics/library/<name>.yaml``."""
    return network_from_dict(read_yaml(library / f"{name}.yaml"))
