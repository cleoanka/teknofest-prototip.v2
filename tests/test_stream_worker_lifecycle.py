"""StreamManager worker yaşam döngüsü: başa sarmada monoton kare indeksi ve
yeniden başlatma (start → start) yarışında tek worker.

Ağır model yüklenmez (Pipeline sahte); kaynak, tmp_path'e cv2.VideoWriter ile
yazılan 5 karelik sentetik videodur (kamera / gerçek görüntü yok).
"""

from __future__ import annotations

import threading
import time
import types

import cv2
import numpy as np
import pytest

from roadguard.config import load_config
from services.inference_api.state import StreamManager


def _synthetic_video(path, n_frames: int = 5) -> str:
    w, h = 64, 48
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    if not vw.isOpened():
        pytest.skip("cv2.VideoWriter MJPG/avi yazamıyor")
    for k in range(n_frames):
        frame = np.full((h, w, 3), 40 * k, dtype=np.uint8)
        vw.write(frame)
    vw.release()
    return str(path)


def _fake_pipeline_cls(calls: list, build_delay: float = 0.0):
    """process_frame çağrılarını (thread, idx) olarak kaydeden sahte Pipeline."""

    class _FakePipeline:
        def __init__(self, cfg):
            if build_delay:
                time.sleep(build_delay)  # yavaş YOLO/EasyOCR yüklemesini taklit et
            self.fps = 0.0
            self.speed = types.SimpleNamespace(fps=0.0)
            self.emitter = types.SimpleNamespace(
                on_event=lambda *a: None, on_annotation=lambda *a: None
            )
            self.acc = types.SimpleNamespace(active_tracks=lambda: [])
            self.qod = types.SimpleNamespace(active_sessions=lambda: [])

        def process_frame(self, frame, idx):
            calls.append((threading.get_ident(), idx))
            return types.SimpleNamespace(tracks=[], signs=[], scene={}), []

    return _FakePipeline


def _wait_until(cond, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_file_rewind_keeps_frame_index_monotonic(monkeypatch, tmp_path):
    """Dosya bitip başa sarınca process_frame'e verilen idx geri gitmemeli
    (eski kod i=0 yapıyordu → [0..4, 0, 1, ...]; QoD saati/prune geri akıyordu)."""
    src = _synthetic_video(tmp_path / "synthetic.avi", n_frames=5)
    calls: list = []
    monkeypatch.setattr("services.inference_api.state.Pipeline", _fake_pipeline_cls(calls))

    sm = StreamManager(load_config())
    try:
        sm.start(source=src, bbox_overlay=False)
        assert _wait_until(lambda: len(calls) >= 12, timeout=15.0), calls
    finally:
        sm.stop()

    idxs = [i for _, i in calls]
    assert len(idxs) >= 12  # en az iki tam döngü + başa sarma
    assert all(b > a for a, b in zip(idxs[:-1], idxs[1:], strict=True)), idxs


def test_restart_while_pipeline_loading_runs_single_worker(monkeypatch, tmp_path):
    """Pipeline kurulumu stop()'un 2 sn join süresinden uzun sürerken start → start:
    eski worker modeli yükledikten sonra devam ETMEMELİ (iki worker paralel
    process_frame çağırmamalı) ve yeni akışı `running=False` ile öldürmemeli."""
    src = _synthetic_video(tmp_path / "synthetic.avi", n_frames=5)
    calls: list = []
    monkeypatch.setattr(
        "services.inference_api.state.Pipeline", _fake_pipeline_cls(calls, build_delay=3.0)
    )

    sm = StreamManager(load_config())
    try:
        sm.start(source=src, bbox_overlay=False)
        first = sm._thread
        sm.start(source=src, bbox_overlay=False)  # stop() 2 sn sonra timeout ile döner
        second = sm._thread
        assert first is not second
        # İkinci worker'ın kurulumu (~3 sn) bitsin ve birkaç kare işlesin.
        assert _wait_until(lambda: len(calls) >= 10, timeout=15.0), calls
        first.join(timeout=5.0)
        assert not first.is_alive(), "eski worker hâlâ çalışıyor"
        time.sleep(0.3)
        assert sm.running is True, "eski worker'ın çıkışı yeni akışı durdurdu"
        threads = {t for t, _ in calls}
        assert threads == {second.ident}, threads
        assert sm.pipeline is not None
    finally:
        sm.stop()
