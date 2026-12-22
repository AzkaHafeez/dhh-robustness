"""The website around the demo: routes, and nothing loaded from another host."""
import importlib.util
import re

import pytest

from src.utils import ROOT

DEMO = ROOT / "demo"


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("gradio")
    from fastapi.testclient import TestClient
    spec = importlib.util.spec_from_file_location("demo_site", DEMO / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with TestClient(module.create_app()) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/presentation", "/demo/", "/demo/config", "/static/css/tokens.css", "/favicon.ico",
                                  "/manifest.json"])
def test_routes(client, path):
    assert client.get(path).status_code == 200


def test_every_local_file_a_page_names_exists(client):
    for page in ("/", "/presentation"):
        for url in re.findall(r'(?:src|href)="(/[^"#]*)', client.get(page).text):
            assert client.get(url).status_code == 200, f"{page} -> {url}"


def test_no_external_resources():
    """The talk may be given without Wi-Fi: no page, stylesheet or script may load from another host."""
    load = re.compile(r"""(?:src=|<link[^>]*href=|url\(|@import|fetch\(|import\()\s*["']?\s*(?:https?:)?//""", re.I)
    files = [f for d in ("web", "static") for f in (DEMO / d).rglob("*") if f.suffix in {".html", ".css", ".js"}]
    assert files
    for f in files:
        assert not load.search(f.read_text(encoding="utf-8")), f


def test_event_audio_urls_include_the_mount_path(client):
    """Gradio drops /demo from the file URLs its events return unless root_path is set; the players then stay empty."""
    if not (DEMO / "assets" / "examples" / "dog_01.wav").exists():
        pytest.skip("run python demo/build_assets.py")
    fn = next(d["id"] for d in client.get("/demo/config").json()["dependencies"] if d["api_name"] == "example")
    body = {"data": ["Dog", "Small CNN, trained on clean clips", "Clean", "street traffic", "None", "None", False], "fn_index": fn, "session_hash": "test"}
    assert client.post("/demo/gradio_api/queue/join", json=body).status_code == 200
    with client.stream("GET", "/demo/gradio_api/queue/data?session_hash=test") as r:
        done = next(line for line in r.iter_lines() if "process_completed" in line)
    url = re.search(r'"url":\s*"([^"]+)"', done).group(1)
    assert "/demo/gradio_api/file=" in url
    assert client.get(url).status_code == 200


@pytest.fixture(scope="module")
def site():
    import json
    return json.loads((DEMO / "static" / "data" / "site.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def summary():
    import pandas as pd
    return pd.read_csv(ROOT / "results" / "tables" / "condition_summary.csv", dtype={"level": str}).set_index(
        ["model", "cond", "kind", "level"])


def test_clip_squares_match_the_critical_recall_in_the_results(site, summary):
    """The mean of the five fold recalls equals the pooled recall because every fold has 56 critical clips."""
    clips = site["clips"]
    assert len(clips["classes"]) * clips["per_class"] == 280
    for run, levels in clips["caught"].items():
        for level, hits in levels.items():
            assert len(hits) == 280 and set(hits) <= {"0", "1"}
            key = (*run.split("_"), "clean", "none") if level == "clean" else (*run.split("_"), "noise", level)
            assert hits.count("1") / 280 == pytest.approx(summary.loc[key, "critical_recall_mean"], abs=1e-3), key


def test_talk_numbers_match_the_results(site, summary):
    for i, m in enumerate(["m1", "m2", "m3", "m4"]):
        for cond in ("clean", "aug", "denoise"):
            want = 100 * summary.loc[(m, cond, "noise", "0"), "accuracy_mean"]
            assert site["summary"]["noise0"][cond][i] == pytest.approx(want, abs=.051)


@pytest.fixture(scope="module")
def deck():
    import json
    return json.loads((DEMO / "static" / "data" / "deck.json").read_text(encoding="utf-8"))


def test_slides_only_name_numbers_that_exist(site, deck):
    """Every data-v on a slide is a path into the data files. gains and ece are derived in deck.js."""
    html = (DEMO / "web" / "presentation.html").read_text(encoding="utf-8")
    paths = re.findall(r'data-v="([^"]+)"', html)
    assert len(paths) > 20
    for path in paths:
        if path.split(".")[0] in ("gains", "ece"):
            continue
        value = {**site, **deck}
        for key in path.split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        assert isinstance(value, (int, float)), path


def test_slide_data_matches_the_project(deck, summary):
    import pandas as pd
    counts, manifests = deck["counts"], ROOT / "manifests"
    assert counts["rooms_test"] == len(pd.read_csv(manifests / "rir_test.csv"))
    assert counts["noise"] + counts["music"] + counts["babble"] == len(pd.read_csv(manifests / "noise_train.csv"))
    for run in ("clean", "clean120", "aug"):
        assert deck["control"][run]["0"] == pytest.approx(100 * summary.loc[("m2", run, "noise", "0"), "accuracy_mean"], abs=.051)
    assert [t["name"] for t in deck["tiles"]] == ["crying baby", "door knock", "siren", "car horn", "glass breaking", "clock alarm", "dog"]


def test_every_slide_can_be_drawn():
    """The scenes of the page and the steps the engine expects: 15 slides, then 3 for questions."""
    html = (DEMO / "web" / "presentation.html").read_text(encoding="utf-8")
    scenes = re.split(r'<section class="scene" id="', html)[1:]
    assert [s.split('"')[0] for s in scenes] == [f"s{i}" for i in range(1, 16)] + ["b1", "b2", "b3"]
    for s in scenes:
        steps = int((re.search(r'data-steps="(\d+)"', s) or [0, 0])[1])
        used = [int(n) for n in re.findall(r'data-(?:from|to)="(\d+)"', s)]
        assert max(used, default=0) <= steps, s[:20]


def test_scripts_import_files_that_exist():
    for f in (DEMO / "static" / "js").glob("*.js"):
        for name in re.findall(r'from "\./([^"]+)"', f.read_text(encoding="utf-8")):
            assert (f.parent / name).exists(), f"{f.name} -> {name}"
