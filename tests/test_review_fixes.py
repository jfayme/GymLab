"""Fixes from the code review of 27 November (D-073): no real names leak from the API, rounds of
one episode run one at a time, the Finding score ignores order inside a batch and runs over
the budget, the card carries descriptors, and the home page states the M9 result."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("flask")

from gymlab.episode import runner
from gymlab.web.app import create_app

REAL_LIGANDS = ("BrettPhos", "PPhtBu2", "tBPh-CPhos", "PPh3", "X-Phos", "CgMe-PPh", "JackiePhos")
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "chemistry"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    app = create_app(tmp_path)
    app.config["TESTING"] = True
    yield app.test_client()
    runner._world.cache_clear()


def anon_design(card: dict[str, Any]) -> dict[str, Any]:
    lv = {f["name"]: f["levels"] for f in card["factors"]}
    return {
        "ligand": lv["ligand"][0],
        "base": lv["base"][0],
        "solvent": lv["solvent"][0],
        "concentration": lv["concentration"][1],
        "temperature": lv["temperature"][2],
    }


def test_the_round_reply_never_shows_hidden_names(client: Any) -> None:
    r = client.post("/api/v1/episodes", json={"dials": {"alignment": 1.0}})
    eid, card = r.get_json()["episode_id"], r.get_json()["card"]
    assert card["factors"][0]["levels"][0].startswith("ligand-")
    ok = client.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [anon_design(card)]})
    assert ok.status_code == 200
    text = ok.get_data(as_text=True)
    assert not any(name in text for name in REAL_LIGANDS), text
    assert ok.get_json()["designs"][0]["ligand"] == card["factors"][0]["levels"][0]


def test_the_card_carries_descriptors_under_the_names_it_shows(client: Any) -> None:
    card = client.post("/api/v1/episodes", json={"dials": {"alignment": 1.0}}).get_json()["card"]
    desc = card["descriptors"]
    assert set(desc) == {"ligand", "base", "solvent"}
    ligands = next(f["levels"] for f in card["factors"] if f["name"] == "ligand")
    assert sorted(desc["ligand"]) == sorted(ligands)
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    named = set(cfg.factors["ligand"].descriptors or [])  # version 3: 20 representatives (D-075)
    assert set(next(iter(desc["ligand"].values()))) == named and len(named) == 20
    plain = client.post("/api/v1/episodes", json={}).get_json()["card"]
    assert "BrettPhos" in plain["descriptors"]["ligand"]


def test_simultaneous_rounds_cannot_overrun_the_budget(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    eid = client.post("/api/v1/episodes", json={}).get_json()["episode_id"]
    card = client.get(f"/api/v1/episodes/{eid}").get_json()["card"]
    design = anon_design(card)
    for _ in range(9):  # 45 of 50 used
        assert client.post(f"/api/v1/episodes/{eid}/rounds",
                           json={"designs": [design] * 5}).status_code == 200  # fmt: skip
    slow = runner.play_round

    def play_slowly(*a: Any, **k: Any) -> Any:  # widen the window a race would need
        time.sleep(0.3)
        return slow(*a, **k)

    monkeypatch.setattr(runner, "play_round", play_slowly)
    codes: list[int] = []

    def send() -> None:
        codes.append(client.post(f"/api/v1/episodes/{eid}/rounds",
                                  json={"designs": [design] * 5}).status_code)  # fmt: skip

    threads = [threading.Thread(target=send) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200, 400]
    rec = client.get(f"/api/v1/episodes/{eid}").get_json()
    assert sum(len(r["designs"]) for r in rec["rounds"]) == 50


def test_finding_ignores_order_within_a_batch_and_runs_over_the_budget() -> None:
    from gymlab.config import load_config
    from gymlab.evaluator.finding import finding
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import prior_world
    from gymlab.worlds.truth import truth

    cfg = load_config(CONFIG / "shields_direct_arylation.yaml")
    w = prior_world(cfg, 3, encoder=runner.encoder_for(cfg, runner.SYNTHETIC))
    pool = candidate_pool(cfg)
    y = truth(w, pool)
    rows = list(np.argsort(y)[[10, 900, 1700, 20, 30]])  # one batch, the best in the middle
    a = finding(w, pool.iloc[rows], batches=[5], budget=50)
    b = finding(w, pool.iloc[rows[::-1]], batches=[5], budget=50)
    assert a["regret"] == b["regret"] and a["regret_area"] == b["regret_area"]
    assert len(set(a["regret"])) == 1  # every experiment of the batch gets the batch's best
    # the area runs over the budget: unused experiments keep the last regret
    assert a["regret_area"] == pytest.approx(a["regret"][-1], abs=1e-4) and a["budget"] == 50
    empty = finding(w, pool.iloc[[]], batches=[], budget=50)
    assert empty["best_true_found"] is None and empty["n"] == 0
    # near-duplicates (one grid step apart) count as one hit
    top = pool.iloc[[int(np.argmax(y))]]
    neighbour = top.copy()
    temps = sorted(pool["temperature"].unique())
    i = temps.index(float(top["temperature"].iloc[0]))
    neighbour["temperature"] = temps[i - 1] if i > 0 else temps[i + 1]
    both = pd.concat([top, neighbour])
    score = finding(w, both, batches=[2])
    if (truth(w, both) >= score["top1_cut"]).all():
        assert score["hits"] == 1


def test_home_page_states_the_m9_result(tmp_path: Path) -> None:
    from gymlab.web import content

    head = content.headline()
    assert head["m9"] in ("pass", "fail")
    app = create_app(tmp_path)
    app.config["TESTING"] = True
    page = app.test_client().get("/").get_data(as_text=True)
    if head["m9"] == "fail":
        assert "Fails" in page and "M9" in page
