"""Pages built from the repository's own files: reports, decisions, the validation log, the guide,
and the charts of the results explorer (server-side SVG; no chart library, no build step)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import markdown
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

COLOURS = {"grey": "#7cbcc6", "gp_descriptors": "#d4a373", "gp_onehot": "#7ca5c4"}  # coastal dark
LABELS = {
    "grey": "Grey box (GymLab)",
    "gp_descriptors": "GP, descriptors",
    "gp_onehot": "GP, one-hot",
}


def render_markdown(text: str) -> str:
    return str(markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"]))


def title_of(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, flags=re.M)
    return m.group(1).strip() if m else fallback


def arm_b_summary() -> dict[str, Any]:
    """Current Version 3 Arm B simulation-study figures read from committed reports."""
    arm_b = REPORTS / "phase1_data_requirements_arm_b.md"
    ard = REPORTS / "phase1_data_requirements_ard.md"
    out: dict[str, Any] = {
        "has_arm_b": arm_b.exists(),
        "has_ard": ard.exists(),
        "chosen_p0": None,
        "ard_fits": None,
        "p0_accepted": None,
    }
    if arm_b.exists():
        txt = arm_b.read_text(encoding="utf-8")
        m_p0 = re.search(r"\*\*Chosen p0 = (\d+)\*\*", txt)
        if m_p0:
            out["chosen_p0"] = int(m_p0.group(1))
        counts = re.findall(r"^\|\s*\d+\s*\|\s*(\d+)/(\d+)\s*\|", txt, flags=re.M)
        if counts:
            ok = sum(int(a) for a, _ in counts)
            tot = sum(int(b) for _, b in counts)
            out["p0_accepted"] = f"{ok}/{tot}"
    if ard.exists():
        txt = ard.read_text(encoding="utf-8")
        m_ard = re.search(r"ARD fits:\s*(\d+)", txt)
        if m_ard:
            out["ard_fits"] = int(m_ard.group(1))
    return out


def grouped_reports() -> list[tuple[str, list[dict[str, str]]]]:
    """Group script-generated markdown reports into plain-English categories for Dev Docs."""
    groups: list[tuple[str, list[dict[str, str]]]] = [
        ("Version 3 & Data-Requirements Study (Arm B)", []),
        ("Validation, Calibration & Dials", []),
        ("Prior Predictive & Mechanism Checks", []),
        ("Phase Summaries & Data Audits", []),
    ]
    for r in list_reports():
        n = r["name"]
        if "data_requirements" in n or "version3" in n:
            groups[0][1].append(r)
        elif "validation" in n or "sbc" in n or "dial" in n:
            groups[1][1].append(r)
        elif any(
            k in n for k in ("prior_predictive", "gate_recovery", "selection_recovery", "lifecycle")
        ):
            groups[2][1].append(r)
        else:
            groups[3][1].append(r)
    return [(title, items) for title, items in groups if items]


def list_reports() -> list[dict[str, str]]:
    out = []
    for p in sorted(REPORTS.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        out.append({"name": p.stem, "title": title_of(text, p.stem)})
    return out


def report(name: str) -> tuple[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise FileNotFoundError(name)
    p = REPORTS / f"{name}.md"
    text = p.read_text(encoding="utf-8")
    return title_of(text, name), render_markdown(text)


def doc(name: str) -> tuple[str, str]:
    p = DOCS / f"{name}.md"
    text = p.read_text(encoding="utf-8")
    return title_of(text, name), render_markdown(text)


def task_status() -> list[dict[str, str]]:
    """Rows of the task table in reports/stop1_summary.md (generated locally, committed)."""
    p = REPORTS / "stop1_summary.md"
    rows = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\| (P\d\.\d+) \| (.+?) \| (.+?) \|$", line)
            if m:
                status = m.group(3)
                state = "done" if status == "done" else ("partial" if "done" in status else "todo")
                rows.append(
                    {"task": m.group(1), "what": m.group(2), "status": status, "state": state}
                )
    return rows


def latest(prefix: str, folder: Path = REPORTS, suffix: str = ".md") -> tuple[int, Path] | None:
    """The highest-version file ``<prefix>.md`` (version 1) or ``<prefix>_v<N>.md``."""
    found = []
    for p in folder.glob(f"{prefix}*{suffix}"):
        m = re.fullmatch(rf"{re.escape(prefix)}(?:_v(\d+))?", p.name[: -len(suffix)])
        if m:
            found.append((int(m.group(1) or 1), p))
    return max(found) if found else None


def headline() -> dict[str, Any]:
    """The latest validation version's verdict, for the overview."""
    out: dict[str, Any] = {"verdict": "not run", "version": None, "report": None}
    hit = latest("phase1_validation")
    if hit:
        _, p = hit
        m = re.search(r"Pass levels M1–M8 for version (\d+): \*\*(\w+)\*\*", p.read_text("utf-8"))
        if m:
            out = {"verdict": m.group(2), "version": int(m.group(1)), "report": p.stem}
        m9 = re.search(r"\*\*M9 pass[^*]*: (yes|no)\.\*\*", p.read_text("utf-8"))
        out["m9"] = None if m9 is None else ("pass" if m9.group(1) == "yes" else "fail")
    sbc = latest("phase1_sbc")
    out["sbc_report"] = sbc[1].stem if sbc else None
    return out


# ---- results explorer ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def validation_data() -> dict[str, Any]:
    """Per-subsample metrics of the latest exported validation version (export_results)."""
    hit = latest("validation", REPORTS / "data", ".json")
    if hit is None:
        return {"version": None, "subsamples": []}
    return dict(json.loads(hit[1].read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def sbc_data() -> dict[str, Any]:
    p = REPORTS / "data" / "sbc_shields.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"parameters": []}


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def strip_chart(
    metric: str,
    label: str,
    threshold: float | None,
    lo: float = 0.0,
    hi: float = 1.0,
    band: tuple[float, float] | None = None,
) -> str:
    """Dots per subsample (n_cal = 50, accepted grey-box fits) for each model, median marked."""
    subs = [s for s in validation_data()["subsamples"] if s["n_cal"] == 50 and "grey" in s]
    w, h, left, right, row = 640, 154, 150, 42, 36

    def x(v: float) -> float:
        return left + (min(max(v, lo), hi) - lo) / (hi - lo) * (w - left - right)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(label)}">']
    if band is not None:
        bx0, bx1 = x(band[0]), x(band[1])
        parts.append(
            f'<rect x="{bx0:.1f}" y="10" width="{bx1 - bx0:.1f}" height="{h - 40}" '
            f'class="pass-band"/>'
            f'<text x="{(bx0 + bx1) / 2:.1f}" y="14" class="tick pass-label" '
            f'text-anchor="middle">pass {band[0]:g}–{band[1]:g}</text>'
        )
    for t in np.linspace(lo, hi, 6):
        parts.append(
            f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="10" y2="{h - 30}" class="grid"/>'
            f'<text x="{x(t):.1f}" y="{h - 14}" class="tick" text-anchor="middle">'
            f"{t:.1f}</text>"
        )
    if threshold is not None:
        parts.append(
            f'<line x1="{x(threshold):.1f}" x2="{x(threshold):.1f}" y1="6" '
            f'y2="{h - 30}" class="pass"/><text x="{x(threshold) + 4:.1f}" y="14" '
            f'class="tick pass-label">pass {threshold:g}</text>'
        )
    rng = np.random.default_rng(0)
    for i, model in enumerate(("grey", "gp_descriptors", "gp_onehot")):
        pairs = [
            (s.get("key", ""), float(s[model][metric]))
            for s in subs
            if model in s and metric in s[model] and np.isfinite(s[model][metric])
        ]
        vals = np.array([v for _, v in pairs], dtype=float)
        cy = 34 + i * row
        parts.append(
            f'<text x="{left - 10}" y="{cy + 4}" class="row-label" text-anchor="end">'
            f"{LABELS[model]}</text>"
        )
        for key, v in pairs:
            jitter = rng.uniform(-7, 7)
            parts.append(
                f'<circle cx="{x(v):.1f}" cy="{cy + jitter:.1f}" r="3.2" '
                f'fill="{COLOURS[model]}" fill-opacity="0.62">'
                f"<title>{LABELS[model]} ({_esc(key)}): {v:.2f}</title></circle>"
            )
        if len(vals):
            med = float(np.median(vals))
            parts.append(
                f'<line x1="{x(med):.1f}" x2="{x(med):.1f}" y1="{cy - 12}" '
                f'y2="{cy + 12}" stroke="{COLOURS[model]}" stroke-width="3"/>'
                f'<text x="{w - 6}" y="{cy + 4}" class="tick" text-anchor="end">'
                f"{med:.2f}</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def learning_curve() -> str:
    data = validation_data()["subsamples"]
    w, h, left, bottom = 420, 220, 50, 34
    ns = [25, 50, 100]
    x = {n: left + i * (w - left - 30) / 2 for i, n in enumerate(ns)}

    def y(v: float) -> float:
        return 14 + (1 - v) * (h - bottom - 14)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Learning curve, median Spearman">']
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{w - 20}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
            f'<text x="{left - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">'
            f"{t:.2f}</text>"
        )
    for n in ns:
        parts.append(
            f'<text x="{x[n]:.1f}" y="{h - 12}" class="tick" text-anchor="middle">'
            f"n_cal = {n}</text>"
        )
    for model in ("grey", "gp_descriptors", "gp_onehot"):
        pts = []
        for n in ns:
            vals = [
                s[model]["M1_spearman"]
                for s in data
                if s["n_cal"] == n and "grey" in s and model in s
            ]
            if vals:
                pts.append((x[n], y(float(np.median(vals))), len(vals)))
        if pts:
            d = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in pts)
            parts.append(
                f'<polyline points="{d}" fill="none" stroke="{COLOURS[model]}" stroke-width="2.5"/>'
            )
            for px, py, k in pts:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{COLOURS[model]}">'
                    f"<title>{LABELS[model]}: {k} fits</title></circle>"
                )
    parts.append("</svg>")
    return "".join(parts)


def sbc_grid() -> str:
    params = sbc_data()["parameters"]
    cols, cw, ch = 4, 150, 78
    rows = (len(params) + cols - 1) // cols
    w, h = cols * cw, rows * ch
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="SBC rank histograms">']
    for i, p in enumerate(params):
        ox, oy = (i % cols) * cw, (i // cols) * ch
        counts = p["hist"]
        top = max(max(counts), 1)
        expected = sum(counts) / len(counts)
        bw = (cw - 20) / len(counts)
        for j, c in enumerate(counts):
            bh = c / top * 40
            parts.append(
                f'<rect x="{ox + 10 + j * bw:.1f}" y="{oy + 52 - bh:.1f}" '
                f'width="{bw - 1.5:.1f}" height="{bh:.1f}" class="bar"/>'
            )
        ey = oy + 52 - expected / top * 40
        flag = " flagged" if p["p_uniform"] < 0.01 else ""
        parts.append(
            f'<line x1="{ox + 10}" x2="{ox + cw - 10}" y1="{ey:.1f}" y2="{ey:.1f}" '
            f'class="expected"/><text x="{ox + 10}" y="{oy + 66}" class="tick{flag}">'
            f"{_esc(p['parameter'][:24])}</text>"
            f'<text x="{ox + 10}" y="{oy + 76}" class="tick">p = {p["p_uniform"]:.2f}'
            f"</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def summary_numbers() -> dict[str, Any]:
    data = validation_data()
    subs = data["subsamples"]
    main = [s for s in subs if s["n_cal"] == 50]
    used = [s["grey"] for s in main if s["accepted"] and "grey" in s]
    sbc = sbc_data()

    def med(k: str) -> float | None:
        vals = [g[k] for g in used if k in g]
        return round(float(np.median(vals)), 2) if vals else None

    return {
        "version": data.get("version"),
        "rho": med("M1_spearman"),
        "recall": med("M2_top5_recall"),
        "subsamples": len(subs),
        "n50": len(main),
        "n50_accepted": sum(1 for s in main if s["accepted"]),
        "sbc_n": sbc.get("n", 0),
        "sbc_accepted": sbc.get("accepted", 0),
        "sbc_flagged": sum(1 for p in sbc["parameters"] if p["p_uniform"] < 0.01),
        "sbc_params": len(sbc["parameters"]),
    }
