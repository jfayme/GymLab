"""The website (public): pages render, the API enforces the card, and nothing leaks the truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("flask")

from gymlab.episode.runner import MIN_SEED
from gymlab.web.app import create_app

DESIGN = {
    "ligand": "BrettPhos",
    "base": "CsOPiv",
    "solvent": "DMAc",
    "concentration": 0.1,
    "temperature": 120.0,
}


@pytest.fixture()
def client(tmp_path: Path) -> Any:
    app = create_app(tmp_path)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/reports",
        "/reports/phase1_validation",
        "/decisions",
        "/validation-log",
        "/results",
        "/worlds",
        "/play",
        "/api",
        "/guide",
    ],
)
def test_pages_render(client: Any, path: str) -> None:
    r = client.get(path)
    assert r.status_code == 200, path
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_health_and_unknown_pages(client: Any) -> None:
    assert client.get("/health").data == b"ok"
    assert client.get("/reports/../CLAUDE").status_code == 404
    assert client.get("/worlds/12345").status_code == 404


def test_api_episode_enforces_the_card_and_hides_the_world(client: Any) -> None:
    r = client.post("/api/v1/episodes", json={"config": "shields_direct_arylation"})
    assert r.status_code == 201
    body = r.get_json()
    eid, card = body["episode_id"], body["card"]
    assert card["batch_size"] == 5 and card["budget"] == 50
    ok = client.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN], "claims": {}})
    assert ok.status_code == 200
    obs = ok.get_json()["observations"]
    assert len(obs) == 1 and obs[0]["status"] in ("ok", "< LOD", "failed")
    bad = client.post(
        f"/api/v1/episodes/{eid}/rounds", json={"designs": [{**DESIGN, "ligand": "X"}]}
    )
    assert bad.status_code == 400 and "not an allowed level" in bad.get_json()["error"]
    big = client.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN] * 6})
    assert big.status_code == 400 and "batch too large" in big.get_json()["error"]
    rec = client.get(f"/api/v1/episodes/{eid}").get_json()
    text = json.dumps(rec)
    assert "seed" not in text and "truth" not in text
    score = client.post(f"/api/v1/episodes/{eid}/finish").get_json()["score"]
    # r_n = (y* - best)/(y* - mean) can exceed 1 when the best run is below the pool mean
    assert score["regret"][-1] >= 0.0 and score["n"] == 1
    after = client.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN]})
    assert after.status_code == 400 and "finished" in after.get_json()["error"]


def test_sparsity_dial_through_the_api_and_the_play_form(client: Any) -> None:
    r = client.post(
        "/api/v1/episodes", json={"config": "shields_direct_arylation", "dials": {"sparsity": 0.5}}
    )
    assert r.status_code == 201
    eid = r.get_json()["episode_id"]
    assert client.get(f"/api/v1/episodes/{eid}").get_json()["dials"] == {"sparsity": 0.5}
    for bad in ({"sparsity": 3}, {"noise": 0.2}, "high"):
        r = client.post("/api/v1/episodes", json={"dials": bad})
        assert r.status_code == 400 and "dial" in r.get_json()["error"]
    assert client.post("/play/start", data={"sparsity": "1"}).status_code == 302
    assert client.post("/play/start", data={"sparsity": "9"}).status_code == 400
    assert 'name="sparsity"' in client.get("/play").get_data(as_text=True)


def test_budget_is_enforced(client: Any) -> None:
    eid = client.post("/api/v1/episodes", json={}).get_json()["episode_id"]
    for _ in range(10):
        assert (
            client.post(
                f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN] * 5}
            ).status_code
            == 200
        )
    r = client.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN]})
    assert r.status_code == 400 and "budget" in r.get_json()["error"]


def test_browser_play_flow(client: Any) -> None:
    r = client.post("/play/start", data={"config": "shields_direct_arylation"})
    assert r.status_code == 302
    page = r.headers["Location"]
    form = {"use_0": "on", **{f"{k}_0": str(v) for k, v in DESIGN.items()}}
    assert client.post(f"{page}/round", data=form).status_code == 302
    html = client.get(page).get_data(as_text=True)
    assert "Experiment record" in html and "BrettPhos" in html
    assert client.post(f"{page}/finish").status_code == 302
    assert "Score (Finding)" in client.get(page).get_data(as_text=True)


def test_public_site_runs_without_the_kraken_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-062: the website image has no kraken-derived table (D-021). With the switch the
    Dockerfile sets, episodes and the viewer use synthetic descriptors and say so; without it,
    nothing falls back silently."""
    import gymlab.descriptors.lookup as lookup
    from gymlab.episode import runner

    monkeypatch.setattr(lookup, "PHOSPHINES", tmp_path / "absent.csv")
    runner._world.cache_clear()
    monkeypatch.delenv(runner.SYNTHETIC_ENV, raising=False)
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    assert runner.site_encoder(cfg) is None  # the research default: the real catalogue
    with pytest.raises(FileNotFoundError):
        runner.prior_world(cfg, 5, encoder=runner.site_encoder(cfg))

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    app = create_app(tmp_path / "site")
    app.config["TESTING"] = True
    c = app.test_client()
    r = c.post("/api/v1/episodes", json={"config": "shields_direct_arylation"})
    assert r.status_code == 201
    eid = r.get_json()["episode_id"]
    ok = c.post(f"/api/v1/episodes/{eid}/rounds", json={"designs": [DESIGN], "claims": {}})
    assert ok.status_code == 200
    assert c.post(f"/api/v1/episodes/{eid}/finish").status_code == 200
    assert "Synthetic descriptors" in c.get("/worlds").get_data(as_text=True)
    assert "synthetic descriptor values" in c.get("/play").get_data(as_text=True)
    view = c.get("/worlds/1")
    assert view.status_code == 200
    assert (tmp_path / "site" / "viewer_cache" / "shields_prior_1_synthetic.html").exists()
    runner._world.cache_clear()


def test_episode_seeds_never_collide_with_showcase_worlds(tmp_path: Path) -> None:
    from gymlab.episode.runner import Store

    store = Store(tmp_path / "e.db")
    assert all(store.create("shields_direct_arylation").seed >= MIN_SEED for _ in range(20))
