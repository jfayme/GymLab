"""Pydantic schema for chemistry configuration files (EXECUTION_PLAN.md, Section 8.1).

One YAML file per chemistry. The code reads only that file and the data it points to.
Every model forbids unknown keys, so a misspelt setting fails loudly instead of being
ignored. Cross-references (operator attachments, sign keys, pairs, the objective) are
checked against the declared factors, descriptors, latent states and processes.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TemplateId = Literal["T1", "T2", "T3", "T4", "T5", "T6"]
# What a condition or amount is, so the kinetics never guesses from a factor's name (D-056).
Quantity = Literal["temperature", "concentration", "time", "loading"]
# Names recognised when a factor declares no quantity (the configurations written before D-056).
QUANTITY_NAMES: dict[str, tuple[str, ...]] = {
    "temperature": ("temperature",),
    "concentration": ("concentration",),
    "time": ("time", "res_time"),
    "loading": ("catalyst_loading",),
}
KINETIC_TEMPLATES = ("T1", "T2")
Role = Literal["component", "amount", "condition", "fixed"]
ModuleMode = Literal["off", "on", "infer"]
OperatorMode = Literal["off", "on", "infer", "dial"]
Sign = Literal["+", "-"]

# The nine agreed operators (Section 9.2) plus the inner filter used by the formulation
# world (Section 8.3). New operators must be added here deliberately.
OperatorName = Literal[
    "pairwise_matching",
    "parallel_pathway",
    "sequential_steps",
    "threshold",
    "saturation",
    "speciation",
    "lifecycle",
    "role_switch",
    "structured_residual",
    "inner_filter",
]

LatentKind = Literal["ph_charge_balance", "ionic_strength", "light_share", "dispersion"]

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_OBJECTIVE = re.compile(r"^(maximise|minimise|reach_target)_([a-z][a-z0-9_]*)$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_name(value: str, what: str) -> str:
    if not _NAME.match(value):
        raise ValueError(f"{what} {value!r} must be lower snake case")
    return value


class Factor(_Strict):
    """A design factor. Roles follow Section 8.1."""

    role: Role
    levels: int | list[float] | list[str] | None = None
    range: tuple[float, float] | None = None
    unit: str | None = None
    descriptors: list[str] = Field(default_factory=list)
    # Part of the catalyst complex (metal precursor, ligand, catalyst, photocatalyst): by default
    # the catalyst-lifecycle slopes (activation, deactivation) use only these descriptors (D-051).
    catalyst: bool = False
    # "horseshoe": the descriptors are candidates under a shrinkage prior that selects among
    # them (D-075, PI-approved deviation from Section 4.2's three per component)
    selection: Literal["none", "horseshoe"] = "none"
    quantity: Quantity | None = None  # what an amount or condition is (D-056)
    note: str | None = None

    @model_validator(mode="after")
    def _role_rules(self) -> Factor:
        if self.catalyst and self.role != "component":
            raise ValueError("only a component can be marked as part of the catalyst")
        if self.quantity is not None and self.role not in ("amount", "condition"):
            raise ValueError("only an amount or a condition declares a quantity")
        if self.role == "component":
            if self.levels is None:
                raise ValueError("a component factor needs levels (a count or level names)")
            if isinstance(self.levels, list) and not all(isinstance(v, str) for v in self.levels):
                raise ValueError("component levels must be names, not numbers")
            if isinstance(self.levels, int) and self.levels < 2:
                raise ValueError("a component factor needs at least two levels")
            if self.range is not None:
                raise ValueError("a component factor has levels, not a range")
            if len(set(self.descriptors)) != len(self.descriptors):
                raise ValueError("duplicate descriptors")
            # Section 4.2, rule 1: at most three descriptors per component class, unless they
            # are candidates under the horseshoe's selection (D-075)
            if len(self.descriptors) > 3 and self.selection != "horseshoe":
                raise ValueError("at most three descriptors per component (Section 4.2)")
        else:
            if self.descriptors:
                raise ValueError(f"descriptors apply to components only, not role {self.role!r}")
            if self.role in ("amount", "condition"):
                if self.levels is None and self.range is None:
                    raise ValueError(f"a {self.role} factor needs numeric levels or a range")
                if isinstance(self.levels, int):
                    raise ValueError(f"a {self.role} factor needs a list of numeric levels")
                if isinstance(self.levels, list) and not all(
                    isinstance(v, int | float) for v in self.levels
                ):
                    raise ValueError(f"{self.role} levels must be numbers")
        if self.range is not None and not self.range[0] < self.range[1]:
            raise ValueError("range must be (low, high) with low < high")
        return self


class FixedValue(_Strict):
    """A fixed condition. A value without a source is rejected (P0.3 acceptance)."""

    value: float | str | None
    unit: str | None = None
    quantity: Quantity | None = None  # e.g. the reaction time when time is not a factor (D-056)
    source: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _needs_source(self) -> FixedValue:
        if self.value is not None and not (self.source and self.source.strip()):
            raise ValueError("a fixed value needs a source")
        return self


class ModuleSetting(_Strict):
    mode: ModuleMode
    component: str | None = None
    prior: str | None = None
    note: str | None = None


def _module_shorthand(value: Any) -> Any:
    """Allow ``product_inhibition: infer`` as shorthand for ``{mode: infer}``."""
    return {"mode": value} if isinstance(value, str) else value


class Modules(_Strict):
    """Switchable kinetic modules (Section 5.3). All default to off."""

    product_inhibition: ModuleSetting = ModuleSetting(mode="off")
    off_cycle: ModuleSetting = ModuleSetting(mode="off")
    activation: ModuleSetting = ModuleSetting(mode="off")
    deactivation_2nd: ModuleSetting = ModuleSetting(mode="off")
    side_2nd_order: ModuleSetting = ModuleSetting(mode="off")
    over_reaction: ModuleSetting = ModuleSetting(mode="off")

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: _module_shorthand(v) for k, v in data.items()}
        return data


class OperatorSetting(_Strict):
    """Placement of one operator (Section 9.2).

    ``dial`` means prior-driven: off in the base world, available through the dials.
    """

    mode: OperatorMode
    on: str | list[str] | None = None
    target: str | None = None
    pairs: list[tuple[str, str]] | None = None
    levels: list[str] | None = None
    component: str | None = None
    sign: Literal["+", "-", "open"] | None = None
    prior: str | None = None
    note: str | None = None

    def attachments(self) -> list[str]:
        # "auto": the activity-cliff screen searches every descriptor; "selected": only those the
        # base fit selects (D-078)
        if self.on is None or self.on in ("auto", "selected"):
            return []
        return [self.on] if isinstance(self.on, str) else list(self.on)


class SignPrior(_Strict):
    """A signed coefficient prior with its one-line chemical reason (Section 4.2, rule 2)."""

    sign: Sign
    reason: str = Field(min_length=10)


class Latent(_Strict):
    """A latent state computed from the design and never shown to the agent (Section 8.3)."""

    kind: LatentKind
    inputs: list[str] = Field(min_length=1)
    note: str | None = None


class Measurement(_Strict):
    """How the observable is reported. ``range`` is the reported scale: a value at its lower end
    means "below the detection limit" (left-censored at ``censor_low``), and a value at its upper
    end means "saturated" (right-censored at ``censor_high``) (D-056)."""

    kind: Literal["yield_percent", "amount"]
    unit: str | None = None
    censor_low: float | None = None
    censor_high: float | None = None
    range: tuple[float, float] | None = None
    noise: Literal["hetero"]
    note: str | None = None

    @model_validator(mode="after")
    def _censoring(self) -> Measurement:
        if self.censor_low is not None and self.censor_high is not None:
            if not self.censor_low < self.censor_high:
                raise ValueError("censor_low must be below censor_high")
        lo, hi = self.scale()
        if not lo < hi:
            raise ValueError("measurement range must be (low, high) with low < high")
        for v in (self.censor_low, self.censor_high):
            if v is not None and not lo <= v <= hi:
                raise ValueError("censoring limits must lie inside the measurement range")
        return self

    def scale(self) -> tuple[float, float]:
        """The reported range: as declared, or 0-100 for percent yields; amounts have no upper
        end unless declared."""
        if self.range is not None:
            return float(self.range[0]), float(self.range[1])
        return (0.0, 100.0) if self.kind == "yield_percent" else (0.0, float("inf"))

    def fraction(self, f: float) -> float:
        """A point a fraction f along the reported range (a percent-yield cut of 10 is 0.10)."""
        lo, hi = self.scale()
        if not np.isfinite(hi):
            raise ValueError("this observable has no upper end: declare measurement.range")
        return lo + f * (hi - lo)


class Batches(_Strict):
    """Data subsets treated as separate batches, each non-primary one with its own offset."""

    column: str
    primary: str
    offset_levels: list[str] = Field(default_factory=list)


class Analysis(_Strict):
    name: str
    cost: float = Field(gt=0)


class Card(_Strict):
    """Experiment-card template (Section 8.2)."""

    objective: str
    batch_size: int = Field(gt=0)
    budget: int = Field(gt=0)
    analyses: list[Analysis] = Field(min_length=1)
    resources: list[str] = Field(default_factory=list)

    @field_validator("objective")
    @classmethod
    def _objective_form(cls, value: str) -> str:
        if not _OBJECTIVE.match(value):
            raise ValueError(
                "objective must be maximise_<obs>, minimise_<obs> or reach_target_<obs>"
            )
        return value

    @model_validator(mode="after")
    def _budget(self) -> Card:
        if self.batch_size > self.budget:
            raise ValueError("batch_size exceeds budget")
        return self

    @property
    def objective_observable(self) -> str:
        match = _OBJECTIVE.match(self.objective)
        assert match is not None
        return match.group(2)


class ChemistryConfig(_Strict):
    """A complete chemistry configuration (Section 8.1; example in Appendix B)."""

    chemistry: str
    version: int = Field(ge=1)
    description: str | None = None
    data: str | None = None
    catalogue: str = "v0"
    template: TemplateId
    compare_templates: list[TemplateId] = Field(default_factory=list)
    factors: dict[str, Factor] = Field(min_length=1)
    fixed: dict[str, FixedValue] = Field(default_factory=dict)
    latent: dict[str, Latent] = Field(default_factory=dict)
    processes: list[str] = Field(min_length=1)
    modules: Modules = Modules()
    operators: dict[OperatorName, OperatorSetting] = Field(default_factory=dict)
    signs: dict[str, SignPrior] = Field(default_factory=dict)
    # Literature knowledge kept for the "literature" sensitivity variant but not used by default
    # (D-052): slope signs and a gate a configuration could impose before any fit.
    literature_signs: dict[str, SignPrior] = Field(default_factory=dict)
    literature_gate: OperatorSetting | None = None
    # Alternative descriptor sets per component for the "alt_descriptors" sensitivity variant
    alternative_descriptors: dict[str, list[str]] = Field(default_factory=dict)
    observables: list[str] = Field(min_length=1)
    measurement: Measurement
    batches: Batches | None = None
    ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    card: Card

    @field_validator("chemistry")
    @classmethod
    def _chemistry_name(cls, value: str) -> str:
        return _check_name(value, "chemistry")

    @model_validator(mode="after")
    def _cross_references(self) -> ChemistryConfig:
        for name in [*self.factors, *self.latent, *self.processes, *self.observables]:
            _check_name(name, "name")
        if len(set(self.processes)) != len(self.processes):
            raise ValueError("duplicate process names")
        clash = set(self.factors) & set(self.latent)
        if clash:
            raise ValueError(f"names used for both a factor and a latent state: {sorted(clash)}")
        if self.template in self.compare_templates:
            raise ValueError("compare_templates must not repeat the main template")
        fixed = [r for r in self.descriptor_refs()
                 if self.factors[r.split(".")[0]].selection != "horseshoe"]  # fmt: skip
        if len(fixed) > 6:  # candidates under the horseshoe do not count (D-075)
            raise ValueError("at most six descriptors in total for a base world (Section 4.2)")

        for latent_name, latent in self.latent.items():
            for ref in latent.inputs:
                if ref not in self.factors and ref not in self.latent:
                    raise ValueError(f"latent {latent_name!r}: unknown input {ref!r}")

        module_component = self.modules.off_cycle.component
        if module_component is not None:
            self._require_factor(module_component, "modules.off_cycle.component")

        for op_name, op in self.operators.items():
            where = f"operators.{op_name}"
            for ref in op.attachments():
                self._check_attachment(ref, where)
            if op.target is not None and op.target not in (*self.processes, "feasibility"):
                raise ValueError(f"{where}.target {op.target!r} is not a process or 'feasibility'")
            for a, b in op.pairs or []:
                self._require_factor(a, f"{where}.pairs")
                self._require_factor(b, f"{where}.pairs")
                if a == b:
                    raise ValueError(f"{where}.pairs: a factor cannot pair with itself")
            for level in op.levels or []:
                self._require_factor(level, f"{where}.levels")
            if op.component is not None:
                self._require_factor(op.component, f"{where}.component")

        if self.literature_gate is not None:
            for ref in self.literature_gate.attachments():
                self._check_attachment(ref, "literature_gate")
        for key in [*self.signs, *self.literature_signs]:
            process, sep, ref = key.partition(":")
            if not sep or process not in self.processes:
                raise ValueError(f"signs key {key!r} must be '<process>:<factor>.<descriptor>'")
            self._check_attachment(ref, f"signs[{key!r}]")

        seen: dict[str, str] = {}
        for name in self.factors:
            q = self.quantity_of(name)
            if q is None:
                if self.template in KINETIC_TEMPLATES and self.factors[name].role in (
                    "amount",
                    "condition",
                ):
                    raise ValueError(
                        f"factor {name!r}: the kinetic template must know what it is; declare "
                        "quantity: temperature, concentration, time or loading (D-056)"
                    )
                continue
            if q in seen:
                raise ValueError(f"factors {seen[q]!r} and {name!r} are both the {q}")
            seen[q] = name
        for comp, descs in self.alternative_descriptors.items():
            f = self.factors.get(comp)
            if f is None or f.role != "component":
                raise ValueError(f"alternative_descriptors: {comp!r} is not a component")
            if len(descs) > 3:
                raise ValueError("at most three descriptors per component (Section 4.2)")

        if self.card.objective_observable not in self.observables:
            raise ValueError(
                f"card objective refers to {self.card.objective_observable!r}, "
                f"which is not among the observables {self.observables}"
            )
        for analysis in self.card.analyses:
            if analysis.name not in self.observables:
                raise ValueError(f"card analysis {analysis.name!r} is not an observable")
        return self

    def _require_factor(self, name: str, where: str) -> None:
        if name not in self.factors:
            raise ValueError(f"{where}: unknown factor {name!r}")

    def quantity_of(self, name: str) -> str | None:
        """What an amount or condition factor is: declared, or recognised by its name."""
        f = self.factors[name]
        if f.role not in ("amount", "condition"):
            return None
        if f.quantity is not None:
            return f.quantity
        return next((q for q, names in QUANTITY_NAMES.items() if name in names), None)

    def factor_for(self, quantity: str) -> str | None:
        """The factor that is this quantity, if any (unique by validation)."""
        return next((n for n in self.factors if self.quantity_of(n) == quantity), None)

    def fixed_for(self, quantity: str) -> FixedValue | None:
        return next((v for v in self.fixed.values() if v.quantity == quantity), None)

    def with_literature(self) -> ChemistryConfig:
        """This configuration with its literature signs and gate imposed before any fit (the
        "literature" sensitivity variant, D-052)."""
        ops = dict(self.operators)
        if self.literature_gate is not None:
            ops["threshold"] = self.literature_gate
        return self.model_copy(
            update={"signs": {**self.literature_signs, **self.signs}, "operators": ops}
        )

    def _check_attachment(self, ref: str, where: str) -> None:
        """Check an attachment.

        Valid forms: ``factor.descriptor``, a non-component ``factor``, or ``latent.<name>``.
        """
        head, sep, tail = ref.partition(".")
        if head == "latent":
            if tail not in self.latent:
                raise ValueError(f"{where}: unknown latent state {tail!r}")
            return
        self._require_factor(head, where)
        factor = self.factors[head]
        if sep:
            if tail not in factor.descriptors:
                raise ValueError(f"{where}: factor {head!r} has no descriptor {tail!r}")
        elif factor.role == "component" and factor.descriptors:
            raise ValueError(f"{where}: attach to a descriptor of component {head!r}, not the name")

    def descriptor_refs(self) -> list[str]:
        """All ``factor.descriptor`` pairs declared by the configuration."""
        return [f"{f}.{d}" for f, factor in self.factors.items() for d in factor.descriptors]
