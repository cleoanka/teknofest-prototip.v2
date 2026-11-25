"""Değerlendirme router'ı — /eval/run, /eval/results, /eval/results/export.

M7: endpoint iskeleti + son sonuçları sunma. M9: gerçek QoD A/B harness bağlanır
(roadguard.eval.harness). Dashboard QoD A/B paneli bu endpoint'leri tüketir.
"""

from __future__ import annotations

import json
import logging
import threading

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import PlainTextResponse

from roadguard.eval.harness import is_live_source
from services.inference_api.models import EvalRunRequest
from services.inference_api.security import (
    anchored_path,
    resolve_ground_truth,
    validate_source,
    verify_token,
)

router = APIRouter(tags=["eval"])
log = logging.getLogger("roadguard.api.eval")

# Varsayılan ground-truth yolu (istek başına literal kurmak yerine modül-sabiti).
_DEFAULT_GT = "data/samples/ornek_gt.json"

# Aynı anda tek eval: her iş iki tam pipeline koşusu (QoD ON/OFF) açar ve
# app.state.eval_results'a yazar → paralel işler hem kaynak tüketir hem yarışır.
_eval_lock = threading.Lock()


@router.get("/eval/results")
def eval_results(request: Request):
    res = getattr(request.app.state, "eval_results", None)
    if not res:
        return {
            "status": "no_results",
            "message": "Henüz eval çalıştırılmadı. POST /eval/run ile başlatın.",
        }
    return res


@router.post("/eval/run")
def eval_run(
    req: EvalRunRequest,
    request: Request,
    background: BackgroundTasks,
    _=Depends(verify_token),
):
    sm = request.app.state.stream
    # SEC-002/003: kullanici girdisini run_eval'e gecmeden once dogrula (istek
    # thread'inde → traversal/SSRF 400 ile caller'a doner, background'a sizmaz).
    validated_source = validate_source(req.source)
    source = validated_source or sm.cfg.get("runtime.source")
    gt = resolve_ground_truth(req.ground_truth) or _DEFAULT_GT
    # validate_source kamera/rtsp'yi canlı akış için kabul eder; eval ise sonlu dosya
    # ister (canlı kaynakta harness döngüsü hiç bitmez → iş süresiz koşar).
    if is_live_source(source):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Eval yalnız video dosyasıyla çalışır (kamera/akış değil).",
        )
    # Kilit istek thread'inde atomik alınır (locked() + sonradan acquire yarışlıdır);
    # _job'un finally'si bırakır. Starlette arka plan işini yanıt gönderildikten sonra
    # koşar; yanıt gönderimi istisna verirse iş koşmaz ve kilit tutulu kalabilir.
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Bir eval zaten çalışıyor; bitince tekrar deneyin.",
        )

    def _job():
        try:
            from roadguard.eval.harness import run_eval  # M9

            # Goreli yollar ROOT'a gore dogrulandi → ROOT'a gore ac (CWD'ye degil).
            request.app.state.eval_results = run_eval(
                sm.cfg, anchored_path(source), anchored_path(gt), qod_comparison=req.qod_comparison
            )
            log.info("Eval tamamlandı.")
        except Exception as e:  # noqa: BLE001
            # SEC: ham istisna metni (mutlak dosya yolları / iç yapı detayı) auth'suz
            # GET /eval/results ile sızabilirdi → jenerik mesaj sakla; kök-neden yalnız
            # sunucu log'unda kalır.
            log.warning("Eval harness henüz yok/başarısız: %s", e)
            request.app.state.eval_results = {
                "status": "error",
                "error": "eval çalıştırılamadı (ayrıntı sunucu log'unda)",
            }
        finally:
            _eval_lock.release()

    background.add_task(_job)
    return {
        "status": "queued",
        "source": source,
        "ground_truth": gt,
        "qod_comparison": req.qod_comparison,
    }


@router.get("/eval/results/export")
def eval_export(request: Request):
    res = getattr(request.app.state, "eval_results", None)
    if not res or res.get("status") in ("no_results", "error"):
        return PlainTextResponse("# Eval sonucu yok\n", media_type="text/markdown")
    md = (
        res.get("report_md")
        or "```json\n" + json.dumps(res, indent=2, ensure_ascii=False) + "\n```"
    )
    return PlainTextResponse(md, media_type="text/markdown")
