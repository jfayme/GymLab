"""HypBO's 12 expert hypotheses for the HER problem, ported as card resources (P2.5).

    uv run python -m gymlab.data.hypbo_hypotheses

HypBO (MIT licence; commit c3293fe8041c6d312e2476a6a93d0465f5f79981) defines them in
``utils.py``, ``_get_HER_hypotheses``: each is a region of the 10-component space given by
bounds and linear constraints, A_ineq · x ≤ b_ineq and A_eq · x = b_eq, over amounts in HypBO's
feature order. The code is never imported (CLAUDE.md): this module reads the source as text,
parses it with ``ast`` and evaluates only the few literal forms used there (``np.array`` of
literals, ``np.full``, ``None`` and item assignment). Anything else raises, so a change upstream
cannot be ported silently.

Output: ``configs/cards/her_hypotheses.yaml``, with HypBO's names, the source line of each
hypothesis, and the features mapped to this project's factor names.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external" / "HypBO" / "utils.py"
OUT = ROOT / "configs" / "cards" / "her_hypotheses.yaml"
COMMIT = "c3293fe8041c6d312e2476a6a93d0465f5f79981"
FEATURES = {  # HypBO feature name -> configuration factor (configs/chemistry/her_photocatalysis)
    "AcidRed871_0gL": "acid_red_87", "L-Cysteine-50gL": "l_cysteine",
    "MethyleneB_250mgL": "methylene_blue", "NaCl-3M": "nacl", "NaOH-1M": "naoh",
    "P10-MIX1": "p10", "PVP-1wt": "pvp", "RhodamineB1_0gL": "rhodamine_b", "SDS-1wt": "sds",
    "Sodiumsilicate-1wt": "sodium_silicate",
}  # fmt: skip
KEYS = ("lb", "ub", "coeff_inequalities", "const_inequalities", "coeff_equalities",
        "const_equalities")  # fmt: skip


class Unsupported(ValueError):
    pass


def _value(node: ast.expr, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        fn = node.func.attr
        if fn == "array" and len(node.args) == 1:
            return np.asarray(ast.literal_eval(node.args[0]), dtype=float)
        if fn == "full" and len(node.args) == 2:
            n = _value(node.args[0], env)
            return np.full(int(n), float(ast.literal_eval(node.args[1])))
        if fn == "copy" and len(node.args) == 1:
            return np.array(_value(node.args[0], env), dtype=float)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        return len(_value(node.args[0], env))
    if isinstance(node, ast.List):
        return [ast.literal_eval(e) for e in node.elts]
    if isinstance(node, ast.Constant | ast.UnaryOp):
        return ast.literal_eval(node)
    raise Unsupported(f"line {node.lineno}: {ast.unparse(node)[:80]}")


def _names(node: ast.expr) -> Any:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.List):
        return [_names(e) for e in node.elts]
    raise Unsupported(f"line {node.lineno}: {ast.unparse(node)[:80]}")


def extract(source: str) -> list[dict[str, Any]]:
    tree = ast.parse(source)
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get_HER_hypotheses"
    )
    env: dict[str, Any] = {}
    groups: dict[str, list[Any]] = {}
    out = []
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr):  # docstring
            continue
        if isinstance(stmt, ast.Return):
            break
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise Unsupported(f"line {stmt.lineno}: {ast.unparse(stmt)[:80]}")
        target, value = stmt.targets[0], stmt.value
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            env[target.value.id][int(ast.literal_eval(target.slice))] = float(
                ast.literal_eval(value)
            )
            continue
        if not isinstance(target, ast.Name):
            raise Unsupported(f"line {stmt.lineno}: {ast.unparse(stmt)[:80]}")
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "Hypothesis"
        ):
            kw = {k.arg: _value(k.value, env) for k in value.keywords}
            out.append({"name": kw["name"], "variable": target.id, "line": stmt.lineno,
                        **{k: kw.get(k) for k in KEYS}})  # fmt: skip
            continue
        if (
            isinstance(value, ast.List)
            and value.elts
            and all(isinstance(e, ast.Name | ast.List) for e in value.elts)
        ):  # groupings of hypotheses into scenarios: kept as variable names
            groups[target.id] = [_names(e) for e in value.elts]
            continue
        env[target.id] = _value(value, env)
    if "feature_names" not in env or list(env["feature_names"]) != list(FEATURES):
        raise Unsupported("feature names differ from the expected HypBO order")
    by_var = {h["variable"]: h["name"] for h in out}

    def resolve(x: Any) -> Any:
        if isinstance(x, list):
            return [resolve(y) for y in x]
        if x in by_var:
            return by_var[x]
        if x in groups:
            return resolve(groups[x])
        raise Unsupported(f"unknown name in a scenario: {x!r}")

    scenarios = [resolve(g) for g in groups.get("scenarios_list", [])]
    flat = [[s] if isinstance(s, str) else s for s in scenarios]
    for h in out:
        h["scenarios"] = flat
    return out


def _plain(x: Any) -> Any:
    return None if x is None else np.asarray(x, dtype=float).tolist()


def write() -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    hyps = extract(text)
    doc = {
        "source": {"repository": "https://github.com/Ablatif6c/HypBO", "commit": COMMIT,
                   "file": "utils.py", "function": "_get_HER_hypotheses", "licence": "MIT",
                   "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
        "features": list(FEATURES.values()),
        "units": "P10 in mg; every other component in mL of stock solution (as the data)",
        "note": ("Each hypothesis is the region lb <= x <= ub with A_ineq x <= b_ineq and "
                 "A_eq x = b_eq, over the features in this order. Names as HypBO gives them."),
        "scenarios": hyps[0]["scenarios"] if hyps else [],
        "hypotheses": [{"name": h["name"], "source_line": h["line"],
                        **{k: _plain(h[k]) for k in KEYS}} for h in hyps],
    }  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(yaml.safe_dump(doc, sort_keys=False, width=100), encoding="utf-8")
    return OUT


def main() -> int:
    path = write()
    n = len(yaml.safe_load(path.read_text(encoding="utf-8"))["hypotheses"])
    print(f"{path}: {n} hypotheses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def load() -> dict[str, Any]:
    return dict(yaml.safe_load(OUT.read_text(encoding="utf-8")))


def contains(h: dict[str, Any], x: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Which designs ``x`` (D, 10; features in the file's order) lie in hypothesis ``h``."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    ok = np.all((x >= np.asarray(h["lb"]) - tol) & (x <= np.asarray(h["ub"]) + tol), axis=1)
    if h["coeff_inequalities"] is not None:
        a, b = np.asarray(h["coeff_inequalities"]), np.asarray(h["const_inequalities"])
        ok &= np.all(x @ a.T <= b + tol, axis=1)
    if h["coeff_equalities"] is not None:
        a, b = np.asarray(h["coeff_equalities"]), np.asarray(h["const_equalities"])
        ok &= np.all(np.abs(x @ a.T - b) <= 1e-6, axis=1)
    return np.asarray(ok)
