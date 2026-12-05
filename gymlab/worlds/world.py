"""A world: one chemistry, one parameter draw, dial settings, layer specs and a seed.

World identity = (configuration hash, posterior draw index, dial settings, layer specs, seed)
(Section 3.3; CLAUDE.md). Agents only see the card and ``measure``. Noise-free values come
only through ``gymlab.worlds.truth.truth``, which only the evaluator, viewer and audit may
call.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gymlab.config import ChemistryConfig, config_hash
from gymlab.worlds.card import ExperimentCard, build_card
from gymlab.worlds.design import DesignEncoder, Encoded
from gymlab.worlds.measurement import Observations, measure
from gymlab.worlds.params import WorldParams
from gymlab.worlds.truth import true_yield


@dataclass(frozen=True)
class World:
    config: ChemistryConfig
    params: WorldParams
    encoder: DesignEncoder
    draw_index: int
    seed: int
    dials: dict[str, float] = field(default_factory=dict)
    layers: tuple[dict[str, Any], ...] = ()

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "config_hash": config_hash(self.config),
            "draw_index": self.draw_index,
            "dials": dict(sorted(self.dials.items())),
            "layers": list(self.layers),
            "seed": self.seed,
        }

    @property
    def world_id(self) -> str:
        canonical = json.dumps(self.identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @property
    def card(self) -> ExperimentCard:
        override: dict[str, str] = {}
        for layer in self.layers:  # the substrate dial's analogues are the agent's to know
            override.update(layer.get("card", {}))
        names = self.name_map()
        desc: dict[str, dict[str, dict[str, float]]] = {}
        for f, table in self.encoder.z_tables.items():  # the values the rates read (D-073)
            if table.shape[1] == 0:
                continue
            ren = names.get(f, {})
            desc[f] = {ren.get(str(lv), str(lv)): {d: round(float(table.loc[lv, d]), 3)
                                                   for d in table.columns}
                       for lv in table.index}  # fmt: skip
        return build_card(self.config, self.world_id, rename=names, fixed_override=override,
                          descriptors=desc)  # fmt: skip

    def _measure_encoded(
        self, enc: Encoded, round_index: int, precomputed_mu: np.ndarray | None = None
    ) -> Observations:
        """Noisy observations from already-encoded designs (reuses ``precomputed_mu`` when
        per-run process noise is zero so landscape builds do not evaluate the grid twice)."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, round_index]))
        n = self.params.noise
        if n.process_sd > 0:  # per-run shifts of each ln k′ before integration
            prng = np.random.default_rng(np.random.SeedSequence([self.seed, round_index, 1]))
            shift = prng.normal(
                0.0, n.process_sd, size=(enc.z.shape[0], len(self.params.processes))
            )
            mu = true_yield(self.params, enc, shift=shift)
        elif precomputed_mu is not None:
            mu = precomputed_mu
        else:
            mu = true_yield(self.params, enc, shift=None)
        offset = 0.0
        if n.round_sd > 0:  # one offset shared by the batch
            b = np.random.default_rng(np.random.SeedSequence([self.seed, round_index, 2]))
            offset += float(b.normal(0.0, n.round_sd))
        if n.drift_sd > 0 and round_index > 0:  # a random walk across rounds, fixed per world
            walk = np.random.default_rng(np.random.SeedSequence([self.seed, 3]))
            offset += float(walk.normal(0.0, n.drift_sd, size=round_index).sum())
        return measure(mu, n, rng, offset=offset)

    def measure(self, designs: pd.DataFrame, round_index: int) -> Observations:
        """Noisy observations of a batch. Seeded by (world seed, round), so a replay of the
        same round gives the same numbers. The noise dial's extra terms (D-067) draw from
        their own streams, so at dial 0 nothing changes."""
        return self._measure_encoded(self.encoder.encode(designs), round_index)

    def name_map(self) -> dict[str, dict[str, str]]:
        """Anonymous names for component levels on the card (alignment dial above 0.5,
        D-067): factor -> {real level: anonymous ID}; empty when names are shown."""
        if self.dials.get("alignment", 0.0) <= 0.5:
            return {}
        from gymlab.worlds.design import component_levels

        out = {}
        for k, (f, levels) in enumerate(component_levels(self.config).items()):
            order = np.random.default_rng(np.random.SeedSequence([self.seed, 4, k])).permutation(
                len(levels)
            )
            out[f] = {lv: f"{f}-{chr(65 + int(j))}" for lv, j in zip(levels, order, strict=True)}
        return out
