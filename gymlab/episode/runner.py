"""Episode runner, version 0 (EXECUTION_PLAN.md, Section 11.1).

An agent (or a person in the web console) receives the experiment card. Each round it submits a
batch of designs, with its current claims (Appendix C; may be empty), and receives observations:
a value, ``failed`` or ``< LOD``. The runner enforces the batch size, the budget and the allowed
levels, and keeps the record, which the agent cannot change. Finishing scores the episode with
the evaluator (Finding, Section 11.2).

Worlds are drawn from the priors of the configuration (no real-data posterior is needed, so the
public site can host them). Each episode's world seed is random, stored server-side and never
returned, so nobody can rebuild the world, and the explorer's worlds use seeds below MIN_SEED,
which episodes never draw.

Storage is SQLite (standard library): one row per episode, the record as JSON.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gymlab.config import ChemistryConfig, load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.measurement import FAILED, LOD, OK
from gymlab.worlds.sampler import SYNTHETIC_Z_SEED, prior_world
from gymlab.worlds.world import World

ROOT = Path(__file__).resolve().parents[2]
PLAYABLE = ("shields_direct_arylation",)
MIN_SEED = 1_000_000  # explorer worlds use seeds below this (D-069)
SYNTHETIC_ENV = "GYMLAB_SYNTHETIC_DESCRIPTORS"
REAL, SYNTHETIC = "real", "synthetic"


def descriptor_mode() -> str:
    """Which descriptors new worlds use (D-062, D-070), from GYMLAB_SYNTHETIC_DESCRIPTORS:
    "1" synthetic; "auto" (the website) real once the kraken-derived table of the playable
    configuration's catalogue version is on its data volume, synthetic until then (D-077);
    anything else real, where a missing table fails loudly."""
    value = os.environ.get(SYNTHETIC_ENV, "")
    if value == "1":
        return SYNTHETIC
    if value == "auto":
        from gymlab.descriptors import lookup

        version = config_and_pool(PLAYABLE[0])[0].catalogue
        return REAL if lookup.phosphine_path(version).exists() else SYNTHETIC
    return REAL


def synthetic_descriptors() -> bool:
    """True where the site serves new worlds on synthetic descriptor tables (D-062)."""
    return descriptor_mode() == SYNTHETIC


def encoder_for(cfg: ChemistryConfig, mode: str) -> DesignEncoder | None:
    """The synthetic encoder for ``mode`` "synthetic"; None (the real catalogue) otherwise."""
    if mode == SYNTHETIC:
        return DesignEncoder(cfg, synthetic_z_tables(cfg, SYNTHETIC_Z_SEED))
    return None


def site_encoder(cfg: ChemistryConfig) -> DesignEncoder | None:
    """The descriptor encoder for worlds this runner serves (D-062).

    The catalogue's phosphine class comes from kraken, whose terms are unconfirmed (D-021): the
    table is git-ignored and never in the website image. Where ``GYMLAB_SYNTHETIC_DESCRIPTORS=1``
    (set only by the Dockerfile), worlds use seeded synthetic descriptor tables instead, and the
    pages say so. Anywhere else this returns None, the real catalogue is used, and a missing
    table still fails loudly: nothing in the research pipeline falls back silently.
    """
    return encoder_for(cfg, descriptor_mode())


def _legacy_mode() -> str:
    """The mode of an episode stored before episodes recorded theirs (D-070): the website ran
    only on synthetic descriptors until then, everywhere else only on real ones."""
    return SYNTHETIC if os.environ.get(SYNTHETIC_ENV) in ("1", "auto") else REAL


class EpisodeError(ValueError):
    """A request the runner refuses (shown to the agent with the reason)."""


@dataclass
class Episode:
    id: str
    config_name: str
    seed: int
    created: float
    rounds: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    score: dict[str, Any] | None = None
    dials: dict[str, float] = field(default_factory=dict)
    # the descriptors the world was built on: an episode keeps them, even if the site's mode
    # changes while it runs (installing the kraken table, D-070)
    descriptors: str = REAL

    @property
    def used(self) -> int:
        return sum(len(r["designs"]) for r in self.rounds)


_CACHE: dict[str, tuple[ChemistryConfig, pd.DataFrame]] = {}


def config_and_pool(name: str) -> tuple[ChemistryConfig, pd.DataFrame]:
    if name not in PLAYABLE:
        raise EpisodeError(f"unknown configuration {name!r}; playable: {list(PLAYABLE)}")
    if name not in _CACHE:
        cfg = load_config(ROOT / "configs" / "chemistry" / f"{name}.yaml")
        _CACHE[name] = (cfg, candidate_pool(cfg))
    return _CACHE[name]


@lru_cache(maxsize=64)
def _world(config_name: str, seed: int, dials: tuple[tuple[str, float], ...],
           mode: str = REAL) -> World:  # fmt: skip
    cfg, _ = config_and_pool(config_name)
    return prior_world(cfg, seed, encoder=encoder_for(cfg, mode), dials=dict(dials))


def world_of(ep: Episode) -> World:
    """The episode's hidden world (cached: a dialled world costs a bisection to build)."""
    return _world(ep.config_name, ep.seed, tuple(sorted(ep.dials.items())), ep.descriptors)


def check_dials(dials: Any) -> dict[str, float]:
    """Dials an episode may set (Section 9.1; sparsity D-048, the others D-067)."""
    from gymlab.worlds.dials import KNOWN

    if dials in (None, {}):
        return {}
    if not isinstance(dials, dict) or set(dials) - set(KNOWN):
        raise EpisodeError(f"dials must be an object with keys from {list(KNOWN)}")
    out = {}
    for k, v in dials.items():
        try:
            value = float(v)
        except (TypeError, ValueError) as e:
            raise EpisodeError(f"dial {k} must be a number in [0, 1]") from e
        if not 0.0 <= value <= 1.0:
            raise EpisodeError(f"dial {k} must be in [0, 1]")
        if value:
            out[k] = value
    return out


def public_card(ep: Episode) -> dict[str, Any]:
    card: dict[str, Any] = dict(json.loads(world_of(ep).card.to_json()))
    card["budget_used"] = ep.used
    card["budget_left"] = card["budget"] - ep.used
    return card


def name_maps(ep: Episode) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """(real → shown, shown → real) level names; empty unless the alignment dial hides names
    (above 0.5, D-067). The record keeps real names; agents only ever see the shown ones."""
    fwd = world_of(ep).name_map()
    return fwd, {f: {v: k for k, v in m.items()} for f, m in fwd.items()}


def shown_rounds(ep: Episode) -> list[dict[str, Any]]:
    """The record as the agent sees it (anonymous names where the card uses them)."""
    fwd, _ = name_maps(ep)
    if not fwd:
        return ep.rounds
    out = []
    for r in ep.rounds:
        designs = [{c: fwd.get(c, {}).get(str(v), v) for c, v in d.items()} for d in r["designs"]]
        out.append({**r, "designs": designs})
    return out


def validate_designs(
    ep: Episode, designs: list[dict[str, Any]], max_batch: int | None = None
) -> pd.DataFrame:
    cfg, pool = config_and_pool(ep.config_name)
    _, back = name_maps(ep)
    if back and isinstance(designs, list):  # the agent names levels as the card does
        designs = [{c: back.get(c, {}).get(str(v), f"\0{v}") if c in back else v
                    for c, v in d.items()} if isinstance(d, dict) else d
                   for d in designs]  # fmt: skip
    if ep.finished:
        raise EpisodeError("the episode is finished")
    if not isinstance(designs, list) or not designs:
        raise EpisodeError("send a non-empty list of designs")
    limit = cfg.card.batch_size if max_batch is None else max_batch
    if len(designs) > limit:
        raise EpisodeError(f"batch too large: {len(designs)} > batch size {limit}")
    if ep.used + len(designs) > cfg.card.budget:
        raise EpisodeError(f"budget exceeded: {cfg.card.budget - ep.used} experiments left")
    rows = []
    for i, d in enumerate(designs):
        if not isinstance(d, dict) or set(d) != set(pool.columns):
            raise EpisodeError(f"design {i}: give exactly the factors {list(pool.columns)}")
        row = {}
        for col in pool.columns:
            allowed = pool[col].unique()
            value = d[col]
            if pool[col].dtype.kind in "fi":
                try:
                    value = float(value)
                except (TypeError, ValueError) as e:
                    raise EpisodeError(f"design {i}: {col} must be a number") from e
                match = [a for a in allowed if abs(float(a) - value) <= 1e-9 * max(1.0, abs(value))]
            else:
                match = [a for a in allowed if str(a) == str(value)]
            if not match:
                shown = str(value).lstrip("\0")  # never echo a real name the card hides
                raise EpisodeError(f"design {i}: {col}={shown!r} is not an allowed level")
            row[col] = match[0]
        rows.append(row)
    return pd.DataFrame(rows, columns=list(pool.columns))


def observe(ep: Episode, designs: pd.DataFrame) -> list[dict[str, Any]]:
    obs = world_of(ep).measure(designs, round_index=len(ep.rounds))
    out = []
    for v, s in zip(obs.value, obs.status, strict=True):
        if s == OK:
            out.append({"status": "ok", "value": round(float(v), 2)})
        elif s == LOD:
            out.append({"status": "< LOD", "value": None})
        elif s == FAILED:
            out.append({"status": "failed", "value": None})
        else:
            out.append({"status": str(s), "value": None})
    return out


def play_round(
    ep: Episode,
    designs: list[dict[str, Any]],
    claims: Any = None,
    max_batch: int | None = None,
) -> dict[str, Any]:
    df = validate_designs(ep, designs, max_batch=max_batch)
    observations = observe(ep, df)
    record = {
        "round": len(ep.rounds) + 1,
        "time": time.time(),
        "designs": df.astype(object).to_dict("records"),
        "observations": observations,
        "claims": claims if isinstance(claims, dict) else {},
    }
    ep.rounds.append(record)
    return record


def finish(ep: Episode) -> dict[str, Any]:
    from gymlab.evaluator.finding import finding

    if not ep.finished:
        _, pool = config_and_pool(ep.config_name)
        cfg, _ = config_and_pool(ep.config_name)
        designs = [d for r in ep.rounds for d in r["designs"]]
        df = pd.DataFrame(designs, columns=list(pool.columns))
        ep.score = finding(world_of(ep), df, batches=[len(r["designs"]) for r in ep.rounds],
                           budget=cfg.card.budget)  # fmt: skip
        ep.finished = True
    return ep.score or {}


class Store:
    """Episodes in SQLite; one connection per call, a lock around writes (one web worker)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._episode_locks: dict[str, threading.Lock] = {}
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, created REAL, "
                "config TEXT, seed INTEGER, state TEXT)"
            )

    @contextmanager
    def locked(self, episode_id: str) -> Iterator[None]:
        """One request at a time per episode: load, play and save run under this lock, so two
        simultaneous rounds cannot both pass the budget check (the site runs one process with
        several threads; D-073)."""
        with self._lock:
            lock = self._episode_locks.setdefault(episode_id, threading.Lock())
        with lock:
            yield

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def create(self, config_name: str, dials: Any = None) -> Episode:
        config_and_pool(config_name)
        checked = check_dials(dials)
        ep = Episode(
            id=secrets.token_urlsafe(12),
            config_name=config_name,
            seed=MIN_SEED + secrets.randbelow(2**62),
            created=time.time(),
            dials=checked,
            descriptors=descriptor_mode(),
        )
        self.save(ep)
        return ep

    def save(self, ep: Episode) -> None:
        state = json.dumps(
            {
                "rounds": ep.rounds,
                "finished": ep.finished,
                "score": ep.score,
                "dials": ep.dials,
                "descriptors": ep.descriptors,
            },
            default=_jsonable,
        )
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO episodes VALUES (?, ?, ?, ?, ?)",
                (ep.id, ep.created, ep.config_name, ep.seed, state),
            )

    def load(self, episode_id: str) -> Episode:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, created, config, seed, state FROM episodes WHERE id = ?", (episode_id,)
            ).fetchone()
        if row is None:
            raise KeyError(episode_id)
        state = json.loads(row[4])
        return Episode(
            id=row[0],
            created=row[1],
            config_name=row[2],
            seed=int(row[3]),
            rounds=state["rounds"],
            finished=state["finished"],
            score=state["score"],
            dials=state.get("dials", {}),
            descriptors=state.get("descriptors") or _legacy_mode(),
        )

    def count(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def public_record(ep: Episode) -> dict[str, Any]:
    """What the agent may see: never the seed or any truth."""
    return {
        "episode_id": ep.id,
        "config": ep.config_name,
        "dials": ep.dials,
        "rounds": shown_rounds(ep),
        "finished": ep.finished,
        "score": ep.score,
    }
