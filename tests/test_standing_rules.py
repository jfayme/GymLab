"""Static checks of the standing rules that protect the science (EXECUTION_PLAN.md, Section 3.3)."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "gymlab"

# truth() may be called only by the evaluator, viewer and audit. The worlds package defines it
# (and uses it internally to generate measurements), so it is allowed there too.
TRUTH_ALLOWED = {"evaluator", "viz", "audit", "worlds"}


def _modules() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _subpackage(path: Path) -> str:
    parts = path.relative_to(PACKAGE).parts
    return parts[0] if len(parts) > 1 else ""


def test_truth_only_where_allowed() -> None:
    offenders: list[str] = []
    for path in _modules():
        if _subpackage(path) in TRUTH_ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = {alias.name for alias in node.names}
                if module.endswith("truth") or "truth" in names:
                    offenders.append(f"{path}:{node.lineno} imports truth")
            elif isinstance(node, ast.Import):
                if any(alias.name.endswith(".truth") for alias in node.names):
                    offenders.append(f"{path}:{node.lineno} imports truth")
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name == "truth":
                    offenders.append(f"{path}:{node.lineno} calls truth()")
    assert not offenders, "\n".join(offenders)


def test_no_imports_from_external() -> None:
    offenders: list[str] = []
    for path in [*_modules(), *sorted((ROOT / "tests").rglob("*.py"))]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(n == "external" or n.startswith("external.") for n in names):
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, "code must not be imported from external/: " + ", ".join(offenders)


def test_no_pickle_loading_in_package() -> None:
    offenders: list[str] = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                if any(n in {"pickle", "dill", "cloudpickle", "joblib"} for n in names):
                    offenders.append(f"{path}:{node.lineno}")
    assert not offenders, "pickles execute code; never load them: " + ", ".join(offenders)


def test_kinetics_uses_float64() -> None:
    import jax.numpy as jnp

    import gymlab.kinetics  # noqa: F401  (switches JAX to float64)

    assert jnp.zeros(1).dtype == jnp.float64


def test_mace_is_imported_only_by_the_descriptor_pipeline() -> None:
    """mace-torch sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD process-wide (D-030), so only
    gymlab.descriptors.mlip may import it."""
    offenders: list[str] = []
    for path in _modules():
        if path.relative_to(PACKAGE).as_posix() == "descriptors/mlip.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(n == "mace" or n.startswith("mace.") for n in names):
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, "only gymlab/descriptors/mlip.py may import mace: " + ", ".join(offenders)
