"""DataGuard: which rows may be fitted (EXECUTION_PLAN.md, Section 3.3; plan R1; CLAUDE.md).

A DataGuard records the row indices of the calibration, validation and test tiers of one
dataset. Every fit function takes a DataGuard and the rows it is about to fit, and raises if
any of them is a validation or test row. Structure choices (Section 6.5) use calibration
rows only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field


class ForbiddenRowsError(PermissionError):
    """A fit, prior or structure choice was handed validation or test rows."""


@dataclass(frozen=True)
class DataGuard:
    dataset: str
    calibration: frozenset[int]
    validation: frozenset[int] = field(default_factory=frozenset)
    test: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for a, b, name in ((self.calibration, self.validation, "calibration/validation"),
                           (self.calibration, self.test, "calibration/test"),
                           (self.validation, self.test, "validation/test")):  # fmt: skip
            if a & b:
                raise ValueError(f"{self.dataset}: {name} tiers overlap on {sorted(a & b)[:5]}")

    @classmethod
    def build(cls, dataset: str, calibration: Iterable[int], validation: Iterable[int] = (),
              test: Iterable[int] = ()) -> DataGuard:  # fmt: skip
        def rows(xs: Iterable[int]) -> frozenset[int]:
            return frozenset(int(i) for i in xs)

        return cls(dataset, rows(calibration), rows(validation), rows(test))

    def check_fit_rows(self, rows: Iterable[int]) -> list[int]:
        """Return the rows if all are calibration rows; raise otherwise."""
        rows = [int(i) for i in rows]
        forbidden = sorted(set(rows) & (self.validation | self.test))
        if forbidden:
            raise ForbiddenRowsError(
                f"{self.dataset}: refusing to fit validation/test rows {forbidden[:10]}"
            )
        unknown = sorted(set(rows) - self.calibration)
        if unknown:
            raise ForbiddenRowsError(
                f"{self.dataset}: rows {unknown[:10]} are not calibration rows"
            )
        return rows
