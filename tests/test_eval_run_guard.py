"""/eval/run koruma testleri: canlı kaynak reddi + aynı anda tek eval işi.

- Kamera indeksi / akış URL'si: harness döngüsü ``cap.read()`` False dönene dek
  koşar; canlı kaynakta bu hiç olmaz → iş süresiz sürer, /eval/results boş kalır.
  /eval/run bunları istek thread'inde 4xx ile reddetmeli.
- Eşzamanlılık: bir eval koşarken gelen ikinci POST yeni ağır pipeline açmamalı
  (409); iş bitince (başarı ya da hata) yeni POST yine kabul edilmeli.
Model gerekmez (AI_MODE=mock, harness sys.modules ile sahtelenir).
"""

from __future__ import annotations

import os

os.environ.setdefault("ROADGUARD_AUTOSTART", "0")
os.environ.setdefault("ROADGUARD_CAMERA_PROBE", "0")
os.environ.setdefault("AI_MODE", "mock")

import sys  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from roadguard.config import ROOT  # noqa: E402
from services.inference_api.main import create_app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def _fake_harness(monkeypatch, fn):
    fake = types.ModuleType("roadguard.eval.harness")
    fake.run_eval = fn
    monkeypatch.setitem(sys.modules, "roadguard.eval.harness", fake)


@pytest.mark.parametrize("live", ["0", "3", "rtsp://cam.local/live"])
def test_eval_run_rejects_live_source(client, monkeypatch, live):
    called = []
    _fake_harness(monkeypatch, lambda *a, **k: called.append(a) or {"status": "ok"})
    r = client.post("/eval/run", json={"source": live})
    assert 400 <= r.status_code < 500
    assert called == []  # arka plan işi hiç kuyruğa girmemeli


def test_eval_run_rejects_live_cfg_fallback(client, monkeypatch):
    """source verilmez ve config kaynağı kamera ise de reddedilmeli."""
    called = []
    _fake_harness(monkeypatch, lambda *a, **k: called.append(a) or {"status": "ok"})
    monkeypatch.setitem(client.app.state.stream.cfg.data.setdefault("runtime", {}), "source", "0")
    r = client.post("/eval/run", json={})
    assert 400 <= r.status_code < 500
    assert called == []


def test_harness_run_eval_rejects_live_source():
    from roadguard.eval.harness import run_eval

    for live in ("0", 0, "rtsp://cam.local/live", "http://cam.local/stream"):
        with pytest.raises(ValueError):
            run_eval(None, live, "data/samples/ornek_gt.json")


def test_eval_run_second_post_while_running_is_409(client, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def blocking_run_eval(cfg, source, gt, qod_comparison):
        calls.append(source)
        started.set()
        assert release.wait(10)
        return {"status": "ok", "n": len(calls)}

    _fake_harness(monkeypatch, blocking_run_eval)
    # TestClient arka plan işini yanıtla aynı çağrıda koşar → ilk POST'u ayrı
    # thread'de başlat ki iş bloklanırken ikinci POST atılabilsin.
    first = {}
    t = threading.Thread(
        target=lambda: first.setdefault("r", client.post("/eval/run", json={"source": "a.mp4"}))
    )
    t.start()
    try:
        assert started.wait(10)
        r2 = client.post("/eval/run", json={"source": "b.mp4"})
        assert r2.status_code == 409
    finally:
        release.set()
        t.join(10)
    assert first["r"].status_code == 200 and first["r"].json()["status"] == "queued"
    assert calls == [str(ROOT / "a.mp4")]  # ikinci pipeline hiç başlamadı
    # İş bitti → kilit serbest; yeni POST yine kabul edilir.
    r3 = client.post("/eval/run", json={"source": "c.mp4"})
    assert r3.status_code == 200 and r3.json()["status"] == "queued"
    assert calls == [str(ROOT / "a.mp4"), str(ROOT / "c.mp4")]


def test_eval_run_lock_released_after_harness_error(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("patladi")

    _fake_harness(monkeypatch, boom)
    assert client.post("/eval/run", json={"source": "x.mp4"}).status_code == 200
    assert client.get("/eval/results").json()["status"] == "error"
    _fake_harness(monkeypatch, lambda *a, **k: {"status": "ok"})
    r = client.post("/eval/run", json={"source": "x.mp4"})
    assert r.status_code == 200 and r.json()["status"] == "queued"
    assert client.get("/eval/results").json()["status"] == "ok"
