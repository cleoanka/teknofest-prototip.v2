"""StreamManager — pipeline'ı arka planda koşturan ve MJPEG + WS besleyen runtime.

İki-kanal mimari: ham JPEG (MJPEG) ve `AnnotationFrame`/`RoadGuardEvent` WS akışları
ayrı yayılır. Pipeline arka plan thread'inde çalışır; WS push'ları event loop'a
`call_soon_threadsafe` ile güvenli aktarılır.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import cv2

from roadguard.config import load_config, resolve_source
from roadguard.pipeline import Pipeline
from services.inference_api.security import anchored_path

log = logging.getLogger("roadguard.api.stream")


class StreamManager:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.pipeline: Pipeline | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        # Her worker'ın kendi durdurma bayrağı: yeniden başlatmada eski worker (ör.
        # hâlâ model yüklüyor) yenisinin `_running=True`'sunu görüp devam etmesin.
        self._stop_evt: threading.Event | None = None
        self.source = None
        self.device = None
        self.bbox_overlay = True
        self.loop: asyncio.AbstractEventLoop | None = None
        self._raw_jpeg: bytes | None = None
        self._annot_jpeg: bytes | None = None
        self._lock = threading.Lock()
        # start/stop seri: eşzamanlı iki /stream/start isteği iç içe geçmesin.
        self._lifecycle = threading.RLock()
        self.frame_count = 0
        self.fps_actual = 0.0
        self._event_queues: set[asyncio.Queue] = set()
        self._annot_queues: set[asyncio.Queue] = set()
        self.started_at = 0.0
        # HW-001 canlı-kamera dayanıklılığı (yalnız non-file kaynak; demo dosyası
        # etkilenmez). Ardışık okuma hatasında cap yeniden açılır; üstel backoff
        # ile en çok _max_reconnect deneme. Config'ten ayarlanabilir.
        self._max_reconnect = int(self.cfg.get("stream.max_reconnect", 5))
        self._reconnect_backoff = float(self.cfg.get("stream.reconnect_backoff_s", 0.5))
        self._reconnect_backoff_max = float(self.cfg.get("stream.reconnect_backoff_max_s", 5.0))
        # Açık-kalış/okuma timeout (ms): canlı kamera takılırsa cap.read() sonsuz
        # bloklamasın. 0/None → ayarlama (geriye uyum; bazı backend desteklemez).
        self._open_timeout_ms = int(self.cfg.get("stream.open_timeout_ms", 5000))
        self._read_timeout_ms = int(self.cfg.get("stream.read_timeout_ms", 5000))
        # DoS guard: eş-zamanlı MJPEG bağlantısı ve her WS abone seti için üst sınır.
        # MJPEG sync jeneratör bir threadpool worker tutar → sınırsız bağlantı tüm
        # worker'ları bloklayıp tüm senkron uçları (status/config/tracks) DoS eder.
        # Aşılırsa MJPEG 429, WS 1013 (try-again-later) döner. Config'ten ayarlanır.
        self._max_clients = max(1, int(self.cfg.get("stream.max_clients", 16)))
        self._mjpeg_active = 0

    # --- DoS guard: eş-zamanlı MJPEG bağlantı sayacı ----------------------- #
    def try_acquire_mjpeg(self) -> bool:
        """Yeni MJPEG bağlantısı için slot ayır; sınır aşılırsa False (→ 429)."""
        with self._lock:
            if self._mjpeg_active >= self._max_clients:
                return False
            self._mjpeg_active += 1
            return True

    def release_mjpeg(self) -> None:
        with self._lock:
            self._mjpeg_active = max(0, self._mjpeg_active - 1)

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    # --- WS abonelikleri --------------------------------------------------- #
    def subscribe_events(self) -> asyncio.Queue | None:
        # DoS guard: abone seti üst sınırı aşılırsa None → handler WS'i 1013 ile kapatır.
        if len(self._event_queues) >= self._max_clients:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._event_queues.add(q)
        return q

    def unsubscribe_events(self, q) -> None:
        self._event_queues.discard(q)

    def subscribe_annotations(self) -> asyncio.Queue | None:
        if len(self._annot_queues) >= self._max_clients:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._annot_queues.add(q)
        return q

    def unsubscribe_annotations(self, q) -> None:
        self._annot_queues.discard(q)

    def _emit_event(self, e) -> None:
        # Yalnız abone varsa serialize et + fan-out yap (boşken model_dump israfı yok).
        if self._event_queues and self.loop:
            self._push(self._event_queues, e.model_dump())

    def _emit_annotation(self, a) -> None:
        if self._annot_queues and self.loop:
            self._push(self._annot_queues, a.model_dump())

    @staticmethod
    def _safe_put(q: asyncio.Queue, data: dict) -> None:
        # Event loop içinde çalışır. Dolu kuyruk (yavaş WS client'ı) put_nowait'te
        # QueueFull fırlatır; bu callback loop'ta koştuğu için _push'taki try/except
        # YAKALAMAZ → loop "exception in callback" log'u spam'lerdi. Burada yutarız:
        # en yeni kareyi düşürmek, akışı/log'u bozmaktan iyidir.
        try:
            q.put_nowait(data)
        except Exception:  # noqa: BLE001 - dolu/kapalı kuyruğu yok say
            pass

    def _push(self, queues: set, data: dict) -> None:
        loop = self.loop
        if not loop or not queues:
            return
        # `call_soon_threadsafe` yalnız loop kapalı/zamanlama hatalarını fırlatır;
        # gerçek put QueueFull'ı _safe_put içinde (loop thread'inde) yakalanır.
        for q in tuple(queues):
            try:
                loop.call_soon_threadsafe(self._safe_put, q, data)
            except Exception:  # noqa: BLE001 - loop kapalı/durmuş → yok say
                pass

    # --- yaşam döngüsü ----------------------------------------------------- #
    @property
    def running(self) -> bool:
        return self._running

    def start(self, source=None, device=None, bbox_overlay=True) -> None:
        with self._lifecycle:
            self._start(source, device, bbox_overlay)

    def _start(self, source, device, bbox_overlay) -> None:
        self.stop()
        self.source = source if source not in (None, "") else resolve_source(self.cfg)
        self.device = device or self.cfg.get("runtime.device")
        self.bbox_overlay = bbox_overlay
        if device:
            self.cfg.data.setdefault("runtime", {})["device"] = device
        if source not in (None, ""):
            # Kaynak config'e de yazılır: Pipeline kurulurken resolve_ai_mode gerçek
            # kaynağa bakar; aksi halde auto modu config'teki örnek videoya göre karar
            # verip gerçek kaynağı mock'ta işleyebiliyordu (CLI'daki D3'ün servis eşi).
            self.cfg.data.setdefault("runtime", {})["source"] = source
        stop_evt = threading.Event()
        with self._lock:
            self._stop_evt = stop_evt
            self._running = True
        self.started_at = time.time()
        # Pipeline (ağır model yüklemeleri: YOLO/EasyOCR ısınması) worker thread'inde
        # kurulur → sunucu başlangıcını ve /stream/start isteğini BLOKLAMAZ.
        self._thread = threading.Thread(target=self._worker, args=(stop_evt,), daemon=True)
        self._thread.start()
        log.info("Stream başlatılıyor: source=%s device=%s", self.source, self.device)

    def stop(self) -> None:
        with self._lifecycle:
            with self._lock:
                self._running = False
                if self._stop_evt is not None:
                    self._stop_evt.set()
                self.pipeline = None
            if self._thread:
                # Model yüklemesi 2 sn'den uzun sürebilir; join zaman aşımına uğrasa da
                # eski worker kendi bayrağını görüp hiçbir paylaşımlı alana yazmadan çıkar.
                self._thread.join(timeout=2.0)
                self._thread = None
            self.frame_count = 0

    def _finish(self, stop_evt: threading.Event) -> None:
        """Worker çıkışı: `running`'i yalnız hâlâ GÜNCEL worker ise düşür."""
        with self._lock:
            if self._stop_evt is stop_evt:
                self._running = False

    # --- kaynak açma / yeniden bağlanma (HW-001) --------------------------- #
    def _open_capture(self, src):
        """VideoCapture aç + canlı kamera için açık/okuma timeout uygula.

        Timeout property'leri (CAP_PROP_OPEN/READ_TIMEOUT_MSEC) tüm backend'lerde
        yoktur; set() sessizce yok sayılabilir → güvenli. Dosya kaynağında timeout
        anlamsız; yalnız non-file (canlı) kaynağa uygulanır. Hata/None'da None döner
        (çağıran isOpened() kontrolüyle ele alır)."""
        try:
            cap = cv2.VideoCapture(src)
        except Exception:  # noqa: BLE001 - backend init hatası → açılamadı say
            log.exception("VideoCapture açılırken hata: %s", src)
            return None
        if cap is None:
            return None
        if not isinstance(src, str):  # canlı kamera (indeks) → timeout sertleştir
            for prop, val in (
                (getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None), self._open_timeout_ms),
                (getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None), self._read_timeout_ms),
            ):
                if prop is not None and val and val > 0:
                    try:
                        cap.set(prop, float(val))
                    except Exception:  # noqa: BLE001 - backend desteklemez → yok say
                        pass
        return cap

    def _reconnect(self, cap, src, attempt: int, stop_evt: threading.Event | None = None):
        """Canlı kamera koptuğunda cap'i kapatıp yeniden açmayı dener.

        Üstel backoff (reconnect_backoff·2^(attempt-1), max ile sınırlı) bekler.
        Başarılıysa yeni (açık) cap döndürür; aksi halde None (çağıran sayaca göre
        ya yeniden dener ya durur). Backoff sırasında _running düşerse erken çıkar.
        """
        try:
            cap.release()
        except Exception:  # noqa: BLE001 - zaten bozuk cap → yok say
            pass
        wait = min(
            self._reconnect_backoff * (2 ** (attempt - 1)),
            self._reconnect_backoff_max,
        )
        log.warning(
            "Kamera okuma hatası (deneme %d/%d) — %.1fs sonra yeniden bağlanılıyor",
            attempt,
            self._max_reconnect,
            wait,
        )

        def alive() -> bool:
            return self._running and not (stop_evt is not None and stop_evt.is_set())

        # Backoff'u parça parça bekle ki stop() çağrısına hızlı tepki verelim.
        slept = 0.0
        while slept < wait and alive():
            step = min(0.1, wait - slept)
            time.sleep(step)
            slept += step
        if not alive():
            return None
        new_cap = self._open_capture(src)
        if new_cap is not None and new_cap.isOpened():
            log.info("Kamera yeniden bağlandı: %s", self.source)
            return new_cap
        if new_cap is not None:
            try:
                new_cap.release()
            except Exception:  # noqa: BLE001
                pass
        return None

    # --- arka plan worker -------------------------------------------------- #
    def _worker(self, stop_evt: threading.Event | None = None) -> None:
        if stop_evt is None:  # doğrudan çağrı (testler): bu worker'ı güncel say
            stop_evt = threading.Event()
            with self._lock:
                self._stop_evt = stop_evt
        source = self.source
        # Ağır model yüklemeleri burada (arka planda) yapılır → başlangıcı bloklamaz.
        try:
            pipe = Pipeline(self.cfg)
            # Hot path mikro-opt: abone YOKKEN (yaygın "dashboard yalnız MJPEG" durumu)
            # kare başına pydantic model_dump()/fan-out yapma. Abone varken davranış
            # birebir aynı. model_dump yalnızca gerçekten gönderilecekse hesaplanır.
            pipe.emitter.on_event(self._emit_event)
            pipe.emitter.on_annotation(self._emit_annotation)
        except Exception:  # noqa: BLE001 - model/ağırlık hatası → akışı temiz durdur
            log.exception("Pipeline kurulamadı — stream durduruluyor")
            self._finish(stop_evt)
            return
        with self._lock:
            if stop_evt.is_set():  # kurulum sürerken durduruldu / yeniden başlatıldı
                return
            self.pipeline = pipe

        # Goreli dosya yolu ROOT'a gore dogrulandi → ROOT'a gore ac (CWD'ye degil).
        src = int(source) if isinstance(source, str) and source.isdigit() else anchored_path(source)
        cap = self._open_capture(src)
        if cap is None or not cap.isOpened():
            log.error("Kaynak açılamadı: %s", source)
            self._finish(stop_evt)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pipe.fps = fps
        pipe.speed.fps = fps
        is_file = isinstance(src, str)
        delay = 1.0 / fps if fps > 0 else 0.033
        # HW-001: canlı kamera (dosya değil) kopabilir/timeout verebilir; ardışık
        # başarısız okumada cap'i kapatıp yeniden açarız (üstel backoff). Dosya
        # kaynağında (demo) DAVRANIŞ DEĞİŞMEZ: bitince başa sarılır, reconnect yok.
        read_fail = 0
        i, t0, errors = 0, time.time(), 0
        try:
            while not stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    if is_file:  # dosya bitti → başa sar (sürekli demo döngüsü)
                        # Kare indeksi SIFIRLANMAZ: pipeline zamanı (now=idx/fps; QoD
                        # saati, track prune, driver_lock/plate frame_idx) monoton kalmalı.
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    # Canlı kamera: kopma/timeout → yeniden bağlanmayı dene.
                    read_fail += 1
                    new_cap = self._reconnect(cap, src, read_fail, stop_evt)
                    if new_cap is not None:
                        cap = new_cap
                        read_fail = 0
                        continue
                    if read_fail >= self._max_reconnect:
                        log.error(
                            "Kamera %d denemede yeniden bağlanamadı — stream durduruluyor",
                            read_fail,
                        )
                        break
                    continue
                read_fail = 0
                # Ham kareyi HEMEN yayınla: video akışı, (yavaş olabilen) tespitten
                # bağımsız akıcı kalsın. Annotated kanal tespit bitince güncellenir.
                ok_raw, raw = cv2.imencode(".jpg", frame)
                if ok_raw:
                    with self._lock:
                        if stop_evt.is_set():
                            break
                        self._raw_jpeg = raw.tobytes()
                # Tek bir karenin hatası tüm akışı düşürmesin (robustluk).
                try:
                    anno, _events = pipe.process_frame(frame, i)
                    ok_an, annot = cv2.imencode(".jpg", self._draw(frame, anno))
                    if ok_an:
                        with self._lock:
                            if stop_evt.is_set():
                                break
                            self._annot_jpeg = annot.tobytes()
                    errors = 0
                except Exception:  # noqa: BLE001
                    errors += 1
                    log.exception("Kare işleme hatası (#%d, kare %d)", errors, i)
                    if errors >= 30:
                        log.error("Ardışık 30 kare işleme hatası — stream durduruluyor")
                        break
                with self._lock:
                    if stop_evt.is_set():
                        break
                    self.frame_count = i
                i += 1
                if i % 30 == 0:
                    dt = time.time() - t0
                    self.fps_actual = round(30.0 / dt, 1) if dt > 0 else 0.0
                    t0 = time.time()
                time.sleep(delay)
        finally:
            cap.release()
            self._finish(stop_evt)
            log.info("Stream worker durdu (%d kare)", i)

    @staticmethod
    def _draw(frame, anno):
        signs = getattr(anno, "signs", None) or []
        lim = (getattr(anno, "scene", None) or {}).get("active_speed_limit_kmh")
        # Çizilecek hiçbir şey yoksa frame.copy() (kare-başı tahsis) gereksiz; ham
        # kareyi olduğu gibi döndür. imencode kaynağı değiştirmez → davranış aynı.
        if not anno.tracks and not signs and lim is None:
            return frame
        img = frame.copy()
        for t in anno.tracks:
            x1, y1, x2, y2 = (int(v) for v in t["bbox"])
            color = (68, 68, 255) if t.get("risk_flags") else (136, 255, 0)  # BGR
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"ID{t['track_id']}"
            if t.get("plate"):
                label += f" {t['plate']}"
            cv2.putText(
                img,
                label,
                (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        # Trafik tabelaları (sahne-seviyesi) — BGR ~ açık mavi (#33ccff)
        sign_color = (255, 204, 51)
        for s in signs:
            sx1, sy1, sx2, sy2 = (int(v) for v in s["bbox"])
            cv2.rectangle(img, (sx1, sy1), (sx2, sy2), sign_color, 2)
            lbl = (
                f"{s['speed_limit_kmh']} km/h"
                if s.get("speed_limit_kmh") is not None
                else s.get("cls", "tabela")
            )
            cv2.putText(
                img,
                lbl,
                (sx1, max(12, sy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                sign_color,
                1,
                cv2.LINE_AA,
            )
        # Aktif hız limiti banner'ı (sol-üst)
        if lim is not None:
            cv2.putText(
                img,
                f"LIMIT {lim}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                sign_color,
                2,
                cv2.LINE_AA,
            )
        return img

    # --- okuma ------------------------------------------------------------- #
    def latest_jpeg(self, bbox: bool) -> bytes | None:
        with self._lock:
            return self._annot_jpeg if bbox else self._raw_jpeg

    def status(self) -> dict:
        # TOCTOU: pipeline'i bir kez yerel değişkene al — eş-zamanlı stop() onu None
        # yaparsa check-then-use arasında AttributeError (500) oluşmasın.
        p = self.pipeline
        return {
            "running": self._running,
            "source": str(self.source) if self.source is not None else None,
            "device": self.device,
            "bbox_overlay": self.bbox_overlay,
            "frame_count": self.frame_count,
            "fps": self.fps_actual,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "active_tracks": len(p.acc.active_tracks()) if p else 0,
            "qod_active_sessions": len(p.qod.active_sessions()) if p else 0,
        }
