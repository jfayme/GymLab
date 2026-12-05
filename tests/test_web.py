"""The website (public): pages render, the API enforces the card, and nothing leaks the truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("flask")

from gymlab.descriptors.lookup import phosphine_path
from gymlab.episode.runner import MIN_SEED, config_and_pool
from gymlab.web.app import create_app

# the kraken-derived table of the site configuration's catalogue version (v1 since D-077)
CATALOGUE = config_and_pool("shields_direct_arylation")[0].catalogue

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
        "/start",
        "/docs",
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
    assert client.get("/worlds/1000000").status_code == 404  # episodes' seeds: never shown
    assert client.get("/worlds/12345").status_code == 302  # any explorer seed (D-069)


def test_explorer_is_one_page_and_serves_the_true_landscape(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-065: the old per-world viewer opens the explorer; the landscape is truth, exactly."""
    import numpy as np

    from gymlab.episode import runner
    from gymlab.viz.landscape import designs_on_grid, unpack
    from gymlab.worlds.truth import truth

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")  # as on the public site (D-062)
    r = client.get("/worlds/2")
    assert r.status_code == 302 and r.headers["Location"].endswith("/worlds?world=2")
    page = client.get("/worlds?world=2").get_data(as_text=True)
    assert 'data-initial="2"' in page and "worlds.js" in page and "Sparsity" in page
    body = client.get("/api/v1/worlds/1/landscape").get_json()
    names = [f["name"] for f in body["factors"]]
    assert names == ["ligand", "base", "solvent", "concentration", "temperature"]
    y = unpack(body["yield_u16"])
    assert len(y) == int(np.prod(body["shape"])) and body["synthetic_descriptors"] is True
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    world = runner.prior_world(cfg, 1, encoder=runner.site_encoder(cfg))
    designs, shape = designs_on_grid(world)
    assert shape == body["shape"]
    rows = np.random.default_rng(3).choice(len(designs), 50, replace=False)
    assert np.max(np.abs(y[rows] - truth(world, designs.iloc[rows]))) <= 0.005 + 1e-9
    for f in body["factors"]:  # the real levels are grid points, so markers sit on the surface
        if f["kind"] == "continuous":
            assert all(any(abs(p - v) < 1e-6 for v in f["levels"]) for p in f["pool_levels"])
    dialled = client.get("/api/v1/worlds/1/landscape?sparsity=0.52").get_json()
    assert dialled["dials"] == {"sparsity": 0.5}  # rounded to 0.05, so caches are shared
    assert dialled["pool"]["inactive_share"] > body["pool"]["inactive_share"]
    assert client.get("/api/v1/worlds/1/landscape?colour=0.3").status_code == 400
    assert client.get("/api/v1/worlds/1000000/landscape").status_code == 404
    assert client.get("/api/v1/worlds/0/landscape").status_code == 404
    runner._world.cache_clear()


def test_any_seed_opens_a_core_world_with_its_credentials(
    client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D-069: any seed below the episodes' range is a core world; /core compares it with the
    real grid's exported statistics, and the cache stays bounded."""
    from gymlab.episode import runner
    from gymlab.viz.core import random_median, real_grid
    from gymlab.web import app as webapp

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    page = client.get("/worlds?world=424242").get_data(as_text=True)
    assert 'data-initial="424242"' in page and 'id="seed"' in page and "core world" in page
    body = client.get("/api/v1/worlds/424242/core").get_json()
    w = body["world"]
    assert {"near_best_share", "inactive_share", "random_median", "fingerprint", "dead"} <= set(w)
    assert w["random_median"] == random_median(1728, w["near_best_count"])
    real = real_grid()
    assert real is not None and body["real"]["near_best_count"] == real["near_best_count"] == 18
    assert random_median(1728, 18) == 65  # M9 simulated 67.5 on the real grid
    assert random_median(10, 0) is None and random_median(10, 10) == 5
    assert client.get("/api/v1/worlds/1000000/core").status_code == 404
    monkeypatch.setattr(webapp, "MAX_CACHED", 2)
    small = create_app(tmp_path / "small")
    small.config["TESTING"] = True
    c = small.test_client()
    for seed in (11, 12, 13):
        assert c.get(f"/api/v1/worlds/{seed}/landscape").status_code == 200
    assert len(list((tmp_path / "small" / "viewer_cache").glob("*.json"))) == 2
    runner._world.cache_clear()


def test_what_if_edits_rebuild_the_world_with_the_real_engine(
    client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D-066: set parameters, press Compute: the server applies them to the world's own
    parameters and recomputes truth; nothing is modelled in the browser."""
    from gymlab.episode import runner
    from gymlab.viz.landscape import apply_edits

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    base = client.get("/api/v1/worlds/1/landscape").get_json()
    assert set(base["model"]) >= {"energy", "time_h", "gate", "gate_descriptors"}
    fast = client.get("/api/v1/worlds/1/landscape?k_cat=4").get_json()
    assert fast["edits"] == {"k_cat": 4.0}
    assert fast["pool"]["best"]["yield"] > base["pool"]["best"]["yield"]
    gated = client.get(
        "/api/v1/worlds/1/landscape?gate=on&gate_desc=ligand.vbur_vbur_min&gate_theta=0"
        "&gate_width=0.2&gate_sign=1"
    ).get_json()
    assert gated["model"]["gate"]["descriptor"] == "ligand.vbur_vbur_min"
    assert gated["pool"]["inactive_share"] > base["pool"]["inactive_share"]
    short = client.get("/api/v1/worlds/1/landscape?time_h=2&sparsity=0.5").get_json()
    assert short["model"]["time_h"] == 2.0 and short["dials"] == {"sparsity": 0.5}
    for bad in ("k_cat=100", "E_cat=10", "gate=maybe", "gate_desc=ligand.nope", "colour=red"):
        assert client.get(f"/api/v1/worlds/1/landscape?{bad}").status_code == 400, bad
    # cached by its settings: the same what-if world is computed once
    files = {p.name for p in (tmp_path / "viewer_cache").glob("landscape_1*_e*.json")}
    assert len(files) == 3
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    from gymlab.worlds.sampler import sample_prior_params

    p = sample_prior_params(cfg, runner.site_encoder(cfg), 1)
    assert apply_edits(p, {}) is p  # no edits: the world itself
    runner._world.cache_clear()


def test_home_follows_the_latest_validation_version() -> None:
    from gymlab.web import content

    hit = content.latest("phase1_validation")
    assert hit is not None and content.headline()["version"] == hit[0] >= 2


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
    for bad in ({"sparsity": 3}, {"colour": 0.2}, "high"):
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
    assert "rxn-scheme" in html and "reagent_structures.json" in html and "record-rack" in html
    assert client.post(f"{page}/finish").status_code == 302
    assert "Score (Finding)" in client.get(page).get_data(as_text=True)

    # Static Play reagent 2D structures (12 ligands, 4 bases, 4 solvents) served without RDKit
    reag = client.get("/static/reagent_structures.json")
    assert reag.status_code == 200
    rb = reag.get_json()
    assert len(rb["reagents"]["ligand"]) == 12
    assert len(rb["reagents"]["base"]) == 4
    assert len(rb["reagents"]["solvent"]) == 4
    assert "<svg" in rb["reagents"]["ligand"]["BrettPhos"]["svg"]
    assert "<svg" in rb["reagents"]["base"]["CsOPiv"]["svg"]
    assert "<svg" in rb["reagents"]["solvent"]["DMAc"]["svg"]

    # Blind mode hides chemical names on the Play page (no leakage)
    br = client.post("/play/start", data={"config": "shields_direct_arylation", "alignment": "1"})
    assert br.status_code == 302
    bhtml = client.get(br.headers["Location"]).get_data(as_text=True)
    assert "BrettPhos" not in bhtml and "ligand-A" in bhtml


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
    assert c.get("/api/v1/worlds/1/landscape").status_code == 200  # the explorer (D-065)
    assert (tmp_path / "site" / "viewer_cache" / "landscape_1_synthetic.json").exists()
    runner._world.cache_clear()


def test_episode_seeds_never_collide_with_showcase_worlds(tmp_path: Path) -> None:
    from gymlab.episode.runner import Store

    store = Store(tmp_path / "e.db")
    assert all(store.create("shields_direct_arylation").seed >= MIN_SEED for _ in range(20))


KRAKEN = pytest.mark.skipif(not phosphine_path(CATALOGUE).exists(),
                            reason="kraken table not built")  # fmt: skip


@KRAKEN
def test_kraken_ligands_in_the_explorer(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """D-070: the picker's catalogue, worlds with a chosen ligand set, and their checks."""
    import numpy as np

    from gymlab.episode import runner
    from gymlab.viz.landscape import unpack

    monkeypatch.delenv(runner.SYNTHETIC_ENV, raising=False)  # the real catalogue
    cat = client.get("/api/v1/ligands").get_json()
    assert len(cat["entry"]) == 1558 and len(cat["original"]) == 12
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    assert cat["descriptors"] == list(cfg.factors["ligand"].descriptors or [])  # 20 (D-075)
    assert cat["n_inside"] == 12 + 80  # the Shields ligands and the two-gate domain (D-086)
    m = cat["map"]  # 20 descriptors: principal components, and no outline (D-077)
    assert m["region"] == "range" and m["labels"][0].startswith("PC1")
    assert len(m["xy"]) == 2 and all(len(a) == 1558 for a in m["xy"])
    out = cat["n_outside_descriptors"]
    assert all(n == 0 for n, inside in zip(out, cat["inside"], strict=True) if inside)
    orig = [o["entry"] for o in cat["original"]]
    base = client.get("/api/v1/worlds/5/landscape").get_json()
    same = client.get(f"/api/v1/worlds/5/landscape?ligands={','.join(orig)}").get_json()
    assert np.array_equal(unpack(base["yield_u16"]), unpack(same["yield_u16"]))
    new = [e for e in cat["entry"] if e not in orig][:5]
    q = "ligands=" + ",".join(orig[:3] + new)
    body = client.get(f"/api/v1/worlds/5/landscape?{q}&sparsity=0.3").get_json()
    levels = next(f["levels"] for f in body["factors"] if f["name"] == "ligand")
    assert levels == [o["name"] for o in cat["original"][:3]] + new
    assert [x["entry"] for x in body["ligands"]] == orig[:3] + new
    assert len(unpack(body["yield_u16"])) == int(np.prod(body["shape"]))
    core = client.get(f"/api/v1/worlds/5/core?{q}").get_json()
    assert core["world"]["near_best_count"] >= 1 and len(core["ligands"]) == 8
    for bad in (
        orig[0],
        f"{orig[0]},{orig[0]}",
        f"{orig[0]},kraken:nope",
        ",".join(cat["entry"][:17]),
    ):
        assert client.get(f"/api/v1/worlds/5/landscape?ligands={bad}").status_code == 400, bad
    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")  # synthetic site: no kraken ligands
    assert client.get("/api/v1/ligands").status_code == 404
    assert client.get(f"/api/v1/worlds/5/landscape?{q}").status_code == 400
    runner._world.cache_clear()


@KRAKEN
def test_installing_the_table_switches_new_worlds_but_not_running_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-070: the site starts synthetic ("auto", no table), accepts only the pinned table, then
    builds new worlds on real descriptors; an episode keeps the descriptors it started with."""
    import numpy as np

    import gymlab.descriptors.lookup as lookup
    from gymlab.episode import runner
    from gymlab.worlds.truth import truth

    real_bytes = lookup.phosphine_path(CATALOGUE).read_bytes()  # the site's version (D-077)
    v0_bytes = lookup.phosphine_path("v0").read_bytes() if CATALOGUE != "v0" else None
    monkeypatch.setattr(lookup, "PHOSPHINES", tmp_path / "vol" / "descriptors" / "phosphines.csv")
    monkeypatch.setenv(runner.SYNTHETIC_ENV, "auto")
    monkeypatch.delenv("GYMLAB_ADMIN_TOKEN", raising=False)
    runner._world.cache_clear()
    app = create_app(tmp_path / "site")
    app.config["TESTING"] = True
    c = app.test_client()
    assert runner.descriptor_mode() == runner.SYNTHETIC
    assert c.post("/admin/phosphines", data=real_bytes).status_code == 404  # off without a token
    monkeypatch.setenv("GYMLAB_ADMIN_TOKEN", "s3cret-token")
    ok = {"Authorization": "Bearer s3cret-token", "Content-Type": "text/csv"}
    assert (
        c.post(
            "/admin/phosphines", data=real_bytes, headers={**ok, "Authorization": "Bearer x"}
        ).status_code
        == 403
    )
    assert c.post("/admin/phosphines", data=real_bytes + b"\n", headers=ok).status_code == 400
    if v0_bytes is not None:  # another version's pinned table installs beside it, and is not used
        r0 = c.post("/admin/phosphines", data=v0_bytes, headers=ok)
        assert r0.status_code == 201 and r0.get_json()["catalogue"] == "v0"
        assert r0.get_json()["descriptors"] == runner.SYNTHETIC
    eid = c.post("/api/v1/episodes", json={}).get_json()["episode_id"]
    store = runner.Store(tmp_path / "site" / "episodes.db")
    old = store.load(eid)
    assert old.descriptors == runner.SYNTHETIC
    designs = runner.config_and_pool("shields_direct_arylation")[1].head(40)
    before = truth(runner.world_of(old), designs)
    r = c.post("/admin/phosphines", data=real_bytes, headers=ok)  # 0.3 MB: above the 64 KB default
    assert r.status_code == 201 and r.get_json()["descriptors"] == runner.REAL
    assert r.get_json()["catalogue"] == CATALOGUE
    assert lookup.phosphine_path(CATALOGUE).read_bytes() == real_bytes
    runner._world.cache_clear()
    assert store.load(eid).descriptors == runner.SYNTHETIC
    assert np.array_equal(truth(runner.world_of(store.load(eid)), designs), before)
    fresh = store.load(c.post("/api/v1/episodes", json={}).get_json()["episode_id"])
    assert fresh.descriptors == runner.REAL
    assert c.get("/api/v1/ligands").status_code == 200
    runner._world.cache_clear()


def test_substrate_dial_on_the_site(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """D-072: the explorer shows the invented layer (including independent per-family dials);
    an episode's card names the analogues."""
    from urllib.parse import quote

    from gymlab.episode import runner
    from gymlab.worlds.substrates import library

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    page = client.get("/worlds").get_data(as_text=True)
    assert 'id="sub-aryl_bromide"' in page and 'id="sub-heteroarene"' in page
    assert "Keep analogues" in page and "Random pair" in page

    body = client.get("/api/v1/worlds/3/landscape?substrate=0.5").get_json()
    layer = next(x for x in body["layers"] if x["operator"] == "substrate_analogues")
    assert layer["invented"] is True and set(layer["substrates"]) == {"aryl_bromide", "heteroarene"}

    # Per-family substrate swaps: single-family distance + exact previewed SMILES pair
    only_ar = client.get("/api/v1/worlds/3/landscape?sub_aryl_bromide=0.40").get_json()
    ar_layer = next(x for x in only_ar["layers"] if x["operator"] == "substrate_analogues")
    assert ar_layer["substrates"]["aryl_bromide"]["similarity"] < 1.0
    assert ar_layer["substrates"]["heteroarene"]["similarity"] == 1.0

    lib = library("shields_direct_arylation")
    ar_rows = lib[(lib["role"] == "aryl_bromide") & (lib["similarity"] < 1.0)]
    het_rows = lib[(lib["role"] == "heteroarene") & (lib["similarity"] < 1.0)]
    ar_smi, het_smi = str(ar_rows.iloc[1]["smiles"]), str(het_rows.iloc[-2]["smiles"])
    q = f"sub_aryl_bromide={quote(ar_smi, safe='')}&sub_heteroarene={quote(het_smi, safe='')}"
    pair = client.get(f"/api/v1/worlds/3/landscape?{q}").get_json()
    p_layer = next(x for x in pair["layers"] if x["operator"] == "substrate_analogues")
    assert p_layer["substrates"]["aryl_bromide"]["smiles"] == ar_smi
    assert p_layer["substrates"]["heteroarene"]["smiles"] == het_smi

    # Bad SMILES or mixing legacy substrate dial with per-family sub_* is rejected with 400
    assert client.get("/api/v1/worlds/3/landscape?sub_aryl_bromide=NOT_VALID").status_code == 400
    assert (
        client.get("/api/v1/worlds/3/landscape?substrate=0.5&sub_aryl_bromide=0.4").status_code
        == 400
    )

    r = client.post("/api/v1/episodes", json={"dials": {"substrate": 1}})
    assert r.status_code == 201
    card = r.get_json()["card"]
    assert card["fixed"]["limiting_reagent"] != "1-bromo-2-fluorobenzene"
    assert "invented" not in str(card) and "slopes" not in str(card)
    assert 'name="substrate"' in client.get("/play").get_data(as_text=True)
    runner._world.cache_clear()


def test_shields_reference_grid_upload_and_side_by_side_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Side-by-side Shields reference grid (D-002): 404 when absent, pinned admin upload, 3 tabs."""
    from gymlab.viz.landscape import unpack
    from gymlab.web import reference

    raw_csv = reference.ROOT / "data" / "raw" / "shields" / "experiment_index.csv"
    if not raw_csv.exists():
        pytest.skip("local Shields raw data not present")

    real_bytes = reference.build_reference_bytes()
    assert reference.payload_sha256(real_bytes) == reference.SHIELDS_REFERENCE_SHA256

    # Simulate Railway without local data/raw/shields
    monkeypatch.setattr(reference, "ROOT", tmp_path / "no_raw")
    monkeypatch.delenv("GYMLAB_ADMIN_TOKEN", raising=False)
    app = create_app(tmp_path / "vol")
    app.config["TESTING"] = True
    c = app.test_client()

    page = c.get("/worlds").get_data(as_text=True)
    assert all(f'data-tab="{t}"' in page for t in ("core", "dials", "molecules"))
    assert "ref-viewport" in page
    assert c.get("/api/v1/reference/shields").status_code == 404
    assert c.post("/admin/shields-reference", data=real_bytes).status_code == 404

    monkeypatch.setenv("GYMLAB_ADMIN_TOKEN", "ref-secret")
    hdr = {"Authorization": "Bearer ref-secret", "Content-Type": "application/json"}
    assert (
        c.post(
            "/admin/shields-reference",
            data=real_bytes,
            headers={**hdr, "Authorization": "Bearer wrong"},
        ).status_code
        == 403
    )
    assert c.post("/admin/shields-reference", data=b"{}", headers=hdr).status_code == 400
    r = c.post("/admin/shields-reference", data=real_bytes, headers=hdr)
    assert r.status_code == 201 and r.get_json()["n_experiments"] == 1728

    got = c.get("/api/v1/reference/shields")
    assert got.status_code == 200
    body = got.get_json()
    assert body["experimental"] is True and body["shape"] == [12, 4, 4, 3, 3]
    y = unpack(body["yield_u16"])
    assert len(y) == 1728 and y.min() == 0.0 and y.max() == 100.0

    # Static substrate 2D structures are committed and served without RDKit
    sub = c.get("/static/substrate_structures.json")
    assert sub.status_code == 200
    sub_body = sub.get_json()
    assert len(sub_body["roles"]["aryl_bromide"]) == 61
    assert len(sub_body["roles"]["heteroarene"]) == 61
    assert "<svg" in sub_body["svgs"]["Fc1ccccc1Br"]

    # 92 in-domain ligand 2D structures (D-021): pinned admin upload to volume
    from gymlab.web import structures

    if not phosphine_path(CATALOGUE).exists():
        return
    lig_bytes = structures.build_ligand_structures_bytes()
    assert structures.payload_sha256(lig_bytes) == structures.LIGAND_STRUCTURES_SHA256
    assert c.post("/admin/ligand-structures", data=b"{}", headers=hdr).status_code == 400
    rl = c.post("/admin/ligand-structures", data=lig_bytes, headers=hdr)
    assert rl.status_code == 201 and rl.get_json()["n_ligands"] == 92
    gl = c.get("/api/v1/structures/ligands")
    assert gl.status_code == 200 and gl.get_json()["n_ligands"] == 92


def test_lengthscale_bo_gradient_and_logei_stability() -> None:
    """Analytic Matern-5/2 ARD GP gradient matches finite differences; LogEI stays finite."""
    import numpy as np

    from gymlab.web import rivals

    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(12, 6))
    y = rng.normal(size=12)
    prior = rivals.geom_prior(x)
    assert prior.ell_0 > 0 and prior.alpha == pytest.approx(1.0 / 0.09)

    theta = np.concatenate([np.log(np.linspace(0.4, 1.8, 6)), [np.log(0.05), 0.15]])
    val, grad = rivals._neg_mll_and_grad(theta, x, y, prior)
    assert np.isfinite(val) and np.all(np.isfinite(grad))

    eps = 1e-6
    fd = np.zeros_like(theta)
    for j in range(len(theta)):
        t_hi, t_lo = theta.copy(), theta.copy()
        t_hi[j] += eps
        t_lo[j] -= eps
        f_hi, _ = rivals._neg_mll_and_grad(t_hi, x, y, prior)
        f_lo, _ = rivals._neg_mll_and_grad(t_lo, x, y, prior)
        fd[j] = (f_hi - f_lo) / (2.0 * eps)
    assert np.max(np.abs(grad - fd)) < 1e-5

    # LogEI never underflows to -inf even far below best_f (z = -50)
    mu = np.array([-50.0, -10.0, -0.5, 0.0, 2.0])
    sd = np.ones_like(mu)
    lei = rivals.log_expected_improvement(mu, sd, best_f=0.0)
    assert np.all(np.isfinite(lei)) and np.all(np.diff(lei) > 0)


def test_play_variable_plates_rivals_and_2d_space_map(client: Any) -> None:
    """Play supports 1-12 vial plates, head-to-head Random & BO rivals, and 2D map without leaks."""
    r = client.post("/play/start", data={"config": "shields_direct_arylation"})
    assert r.status_code == 302
    page = r.headers["Location"]
    eid = page.rsplit("/", 1)[-1]

    # Round 1: 8-vial plate (> API default 5, <= Play max 12)
    form8: dict[str, str] = {}
    for i in range(8):
        form8[f"use_{i}"] = "on"
        for k, v in DESIGN.items():
            form8[f"{k}_{i}"] = str(v)
    assert client.post(f"{page}/round", data=form8).status_code == 302

    # Round 2: 4-vial plate (BO now fits its GP on Round 1's 8 readings and selects 4 via LogEI)
    form4: dict[str, str] = {}
    for i in range(4):
        form4[f"use_{i}"] = "on"
        for k, v in DESIGN.items():
            form4[f"{k}_{i}"] = str(v)
    assert client.post(f"{page}/round", data=form4).status_code == 302

    # Active episode: map returns 1,728 points + rival race, hiding rival recipes and scores
    m = client.get(f"/api/v1/play/{eid}/map")
    assert m.status_code == 200
    mb = m.get_json()
    assert mb["n"] == 1728 and len(mb["points"]) == 1728
    assert mb["rivals"]["bo"]["n_runs"] == 12 and mb["rivals"]["random"]["n_runs"] == 12
    assert len(mb["rivals"]["bo"]["curve"]) == 12
    assert len(mb["rivals"]["bo"]["top5_curve"]) == 12
    assert len(mb["rivals"]["you"]["top5_curve"]) == 12
    # Repeated identical DESIGN in the test must never double-count distinct top-5% coverage
    assert mb["rivals"]["you"]["top5_hits"] in (0, 1) and mb["rivals"]["you"]["top5_total"] > 0
    assert "runs" not in mb["rivals"]["bo"] and "score" not in mb["rivals"]["bo"]
    assert "runs" not in mb["rivals"]["random"] and "score" not in mb["rivals"]["random"]

    # Page shows beginner intro, Prepare your plate, 2D map, dual-metric race, no internal jargon
    lobby_html = client.get("/play").get_data(as_text=True)
    assert "Bayesian Optimisation" in lobby_html and "lengthscale_bo" not in lobby_html
    html = client.get(page).get_data(as_text=True)
    assert "Step 1" in html and "Prepare your plate" in html and "space-map-canvas" in html
    assert "Bayesian Optimisation" in html and "Random Search" in html
    assert "Top-5% coverage" in html and "lengthscale_bo" not in html

    # Finish unlocks true-yield podium and post-game rival map footprints
    assert client.post(f"{page}/finish").status_code == 302
    m_fin = client.get(f"/api/v1/play/{eid}/map").get_json()
    assert m_fin["rivals"]["bo"]["score"]["n"] == 12
    assert m_fin["rivals"]["random"]["score"]["n"] == 12
    assert len(m_fin["rivals"]["bo"]["runs"]) == 12
    fin_html = client.get(page).get_data(as_text=True)
    assert "Score (Finding)" in fin_html and "Post-Game 2D Reaction Space Review" in fin_html

    # Blind mode map never leaks real chemical names
    br = client.post("/play/start", data={"config": "shields_direct_arylation", "alignment": "1"})
    beid = br.headers["Location"].rsplit("/", 1)[-1]
    bmap_text = client.get(f"/api/v1/play/{beid}/map").get_data(as_text=True)
    assert "BrettPhos" not in bmap_text and "ligand-A" in bmap_text


def test_bases_and_solvents_swaps_in_explorer_and_admin_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-093: alkali-alkanoate bases (always live) and Lapkin solvents (pinned volume upload)."""
    from gymlab.episode import runner
    from gymlab.web import structures
    from gymlab.worlds import components as comp

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    monkeypatch.setenv("GYMLAB_ADMIN_TOKEN", "solv-tok")
    app = create_app(tmp_path / "vol")
    app.config["TESTING"] = True
    c = app.test_client()
    hdr = {"Authorization": "Bearer solv-tok"}

    # 1. Bases catalogue (20 alkali alkanoates: 4 Shields + 8 inside + 8 Li/Na outside)
    rb = c.get("/api/v1/bases")
    assert rb.status_code == 200
    bb = rb.get_json()
    assert bb["n_eligible"] == 20 and bb["n_inside"] == 12 and bb["n_new_inside"] == 8
    assert all("<svg" in it["svg"] for it in bb["items"])

    # Base swap in landscape + core
    bl = c.get("/api/v1/worlds/5/landscape?bases=KOAc|RbOAc|CsOPiv|KO2CEt")
    assert bl.status_code == 200
    bbody = bl.get_json()
    base_lv = next(f["levels"] for f in bbody["factors"] if f["name"] == "base")
    assert base_lv == ["KOAc", "RbOAc", "CsOPiv", "KO2CEt"]
    assert len(bbody["bases"]) == 4 and all(x["inside"] for x in bbody["bases"])
    assert c.get("/api/v1/worlds/5/core?bases=KOAc|RbOAc|CsOPiv|KO2CEt").status_code == 200
    assert c.get("/api/v1/worlds/5/landscape?bases=KOAc|CsF").status_code == 400

    # 2. Pinned solvent bundle upload + comma-safe '|' solvent swaps without local Lapkin xlsx
    if not (comp.LAPKIN.exists() and comp.SOLVENT_SMILES.exists()):
        return
    solv_bytes = structures.build_solvent_bundle_bytes()
    assert structures.payload_sha256(solv_bytes) == structures.SOLVENT_BUNDLE_SHA256
    assert c.post("/admin/solvents", data=b"{}", headers=hdr).status_code == 400
    up = c.post("/admin/solvents", data=solv_bytes, headers=hdr)
    assert up.status_code == 201 and up.get_json()["n_solvents"] == 82

    # Simulate Railway: Lapkin xlsx absent, served strictly from the uploaded volume bundle
    monkeypatch.setattr(comp, "LAPKIN", tmp_path / "missing.xlsx")
    rs = c.get("/api/v1/solvents")
    assert rs.status_code == 200
    sb = rs.get_json()
    assert sb["n_eligible"] == 82 and sb["n_inside"] == 40 and sb["n_new_inside"] == 36
    assert all("<svg" in it["svg"] for it in sb["items"])

    # Combined solvent (with IUPAC comma!) + base swap in landscape and core (D-094 pools)
    q = "solvents=BuOAc|DMAc|1,3,5-trimethylbenzene|cyclohexanone&bases=KOAc|RbOAc|CsOPiv|KO2CEt"
    sl = c.get(f"/api/v1/worlds/5/landscape?{q}")
    assert sl.status_code == 200
    sbody = sl.get_json()
    solv_lv = next(f["levels"] for f in sbody["factors"] if f["name"] == "solvent")
    assert solv_lv == ["BuOAc", "DMAc", "1,3,5-trimethylbenzene", "cyclohexanone"]
    assert len(sbody["solvents"]) == 4 and len(sbody["bases"]) == 4
    sc = c.get(f"/api/v1/worlds/5/core?{q}")
    assert sc.status_code == 200 and len(sc.get_json()["solvents"]) == 4
    assert c.get("/api/v1/worlds/5/landscape?solvents=BuOAc|2,4-pentanedione").status_code == 400
    # Outside D-094 pool is rejected cleanly when D-094 is active
    base_cat = comp.base_catalogue(runner.config_and_pool("shields_direct_arylation")[0])
    if getattr(base_cat, "pool", ()):
        assert c.get("/api/v1/worlds/5/landscape?bases=KOAc|RbO2CEt").status_code == 400
    runner._world.cache_clear()


def test_base_swap_pool_enforcement_and_metadata(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-093/D-094: pool base swaps work with no external data; outside-pool bases return 400."""
    from gymlab.episode import runner
    from gymlab.worlds import components as comp

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    cat = comp.base_catalogue(cfg)

    rb = client.get("/api/v1/bases")
    assert rb.status_code == 200
    bb = rb.get_json()
    assert bb["pool"] == list(cat.pool)
    by_name = {it["name"]: it for it in bb["items"]}
    for name in cat.pool:
        assert by_name[name]["in_pool"] is True
        assert by_name[name]["distance"] == pytest.approx(float(cat.distance[name]), abs=1e-4)
        assert by_name[name]["raw"]["pka_water"] == pytest.approx(
            float(cat.info.loc[name, "pka_water"]), abs=1e-2
        )
    assert by_name["LiOAc"]["in_pool"] is False

    pool_base = cat.pool[0]
    chosen = ["KOAc", pool_base, "CsOPiv", "KOPiv"]
    q = "|".join(chosen)
    r = client.get(f"/api/v1/worlds/5/landscape?bases={q}")
    assert r.status_code == 200
    body = r.get_json()
    levels = next(f["levels"] for f in body["factors"] if f["name"] == "base")
    assert levels == chosen
    assert [b["name"] for b in body["bases"]] == chosen
    assert all("distance" in b and "pka_water" in b for b in body["bases"])
    assert client.get(f"/api/v1/worlds/5/core?bases={q}").status_code == 200

    bad = client.get("/api/v1/worlds/5/landscape?bases=KOAc|LiOAc")
    assert bad.status_code == 400 and "pool" in bad.get_json()["error"]
    assert client.get("/api/v1/worlds/5/core?bases=KOAc|LiOAc").status_code == 400
    assert client.get("/api/v1/worlds/5/landscape?bases=KOAc|RbO2CEt").status_code == 400
    runner._world.cache_clear()


def test_solvent_picker_degrades_gracefully_without_lapkin(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When solvent_catalogue raises FileNotFoundError, pages stay up and show a plain note."""
    from gymlab.episode import runner
    from gymlab.worlds import components as comp

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")

    def _missing(_cfg: Any) -> Any:
        raise FileNotFoundError("no Lapkin workbook on this server")

    monkeypatch.setattr(comp, "solvent_catalogue", _missing)

    page = client.get("/worlds")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'data-solvents-available="0"' in html
    assert "solvent swaps need the Lapkin table on this server" in html

    r_cat = client.get("/api/v1/solvents")
    assert r_cat.status_code == 404
    assert r_cat.get_json()["installed"] is False
    assert "solvent swaps need the Lapkin table on this server" in r_cat.get_json()["error"]

    r_swap = client.get("/api/v1/worlds/5/landscape?solvents=BuOAc|cyclohexanone")
    assert r_swap.status_code == 400
    assert "solvent swaps need the Lapkin table on this server" in r_swap.get_json()["error"]
    assert client.get("/api/v1/worlds/5/core?solvents=BuOAc|cyclohexanone").status_code == 400

    # Other endpoints and base swaps remain unaffected
    assert client.get("/api/v1/worlds/5/landscape").status_code == 200
    assert client.get("/api/v1/bases").status_code == 200
    runner._world.cache_clear()


def test_substrate_invented_note_appears_across_pages(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-089: every page describing the substrate dial notes that its effects are invented."""
    from gymlab.episode import runner

    monkeypatch.setenv(runner.SYNTHETIC_ENV, "1")
    for path in ("/worlds", "/play", "/api", "/"):
        r = client.get(path)
        assert r.status_code == 200, path
        text = r.get_data(as_text=True).lower()
        assert "invented" in text, path
        assert "one substrate pair" in text, path
        assert "experimental data" in text, path

    body = client.get("/api/v1/worlds/3/landscape?substrate=0.5").get_json()
    layer = next(x for x in body["layers"] if x["operator"] == "substrate_analogues")
    assert "invented" in layer["basis"] and "one substrate pair" in layer["basis"]
    runner._world.cache_clear()


def test_web_runtime_runs_without_jax_or_scipy_stats(tmp_path: Path) -> None:
    """Railway web image excludes jax/jaxlib to keep RAM low; verify all web paths work without
    JAX and that /worlds does not pull in scipy.stats."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['jax'] = None; sys.modules['jax.numpy'] = None; sys.modules['jaxlib'] = None; "
        "from gymlab.web.app import create_app; "
        f"app = create_app({str(tmp_path)!r}); c = app.test_client(); "
        "assert c.get('/').status_code == 200; "
        "assert c.get('/api/v1/worlds/1/landscape').status_code == 200; "
        "assert c.get('/api/v1/worlds/1/core').status_code == 200; "
        "assert c.get('/api/v1/worlds/2/landscape?roughness=0.5').status_code == 200; "
        "assert c.post('/api/v1/episodes', "
        "json={'config': 'shields_direct_arylation'}).status_code == 201; "
        "assert 'scipy.stats' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={**__import__("os").environ, "GYMLAB_SYNTHETIC_DESCRIPTORS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
