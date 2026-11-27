"""The experiment card: what an agent is told about a world (Section 8.2).

It holds the objective, the factors and their allowed levels, the analyses with their costs,
the batch size and budget, and any resources. It holds no truth and no parameter values, and
no seed data (Section 8.2: "No seed data"). Above alignment dial 0.5, component names are
anonymous IDs (D-067).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from gymlab.config import ChemistryConfig


@dataclass(frozen=True)
class CardFactor:
    name: str
    role: str
    levels: list[str] | list[float] | None
    unit: str | None


@dataclass(frozen=True)
class ExperimentCard:
    world_id: str
    chemistry: str
    objective: str
    factors: list[CardFactor]
    fixed: dict[str, str]
    analyses: list[dict[str, float | str]]
    batch_size: int
    budget: int
    resources: list[str]
    # factor -> level (as the card names it) -> standardised descriptor values (catalogue
    # median and IQR); present also when names are anonymous (Section 9.1; D-073)
    descriptors: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=False)


def build_card(config: ChemistryConfig, world_id: str,
               rename: dict[str, dict[str, str]] | None = None,
               fixed_override: dict[str, str] | None = None,
               descriptors: dict[str, dict[str, dict[str, float]]] | None = None,
               ) -> ExperimentCard:  # fmt: skip
    """``rename`` (alignment dial above 0.5, D-067) replaces component level names with
    anonymous IDs; descriptors stay available through the configuration's resources.
    ``fixed_override`` replaces fixed entries: the substrate dial's analogues (D-072)."""
    factors = []
    for name, f in config.factors.items():
        levels = f.levels if isinstance(f.levels, list) else None
        if levels is not None and rename and name in rename:
            levels = sorted(rename[name][str(v)] for v in levels)
        factors.append(CardFactor(name=name, role=f.role, levels=levels, unit=f.unit))
    fixed = {k: f"{v.value}{' ' + v.unit if v.unit else ''}" for k, v in config.fixed.items()}
    fixed.update(fixed_override or {})
    return ExperimentCard(
        world_id=world_id,
        chemistry=config.chemistry,
        objective=config.card.objective,
        factors=factors,
        fixed=fixed,
        analyses=[{"name": a.name, "cost": a.cost} for a in config.card.analyses],
        batch_size=config.card.batch_size,
        budget=config.card.budget,
        resources=list(config.card.resources),
        descriptors=descriptors or {},
    )
