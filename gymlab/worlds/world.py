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
from gymlab.worlds.design import DesignEncoder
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
        return build_card(self.config, self.world_id)

    def measure(self, designs: pd.DataFrame, round_index: int) -> Observations:
        """Noisy observations of a batch. Seeded by (world seed, round), so a replay of the
        same round gives the same numbers."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, round_index]))
        mu = true_yield(self.params, self.encoder.encode(designs))
        return measure(mu, self.params.noise, rng)
