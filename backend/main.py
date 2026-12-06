"""FastAPI server for the Tiny-Kundenservice DE comparison app.

Run from the project root:
    .venv\\Scripts\\python -m uvicorn backend.main:app --port 8000

Endpoints (CLAUDE.md §3):
    GET  /                    -> frontend/index.html
    GET  /api/presets         -> 6 curated German customer-service sentences
    POST /api/tts/baseline    -> WAV from Piper (thorsten-medium / kerstin-low)
    POST /api/tts/tiny        -> WAV from Tiny-Kundenservice DE (upstream apptor model until trained)
    GET  /api/health          -> engine status
    GET  /api/normalize       -> debug: normalized text + phonemes

Every TTS response carries X-Inference-Ms, X-Audio-Duration-Ms,
X-Real-Time-Factor and X-Model-Size-Mb.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .phonemizer_worker import PhonemizerWorker, normalize_de, phonemes_to_string
from .tts_engine import PiperBaselineEngine, TinyKundenserviceEngine, configure_threads

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
_LOGGER = logging.getLogger("tiny_kundenservice")

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend" / "index.html"
NUM_THREADS = int(os.environ.get("TTS_NUM_THREADS", "4"))
TINY_VOCOS_DEFAULT = os.environ.get("TINY_VOCOS", "1") != "0"
MAX_TEXT_CHARS = 400  # CLAUDE.md §4

PRESETS = [
    "Guten Tag, hier ist der Kundenservice. Mein Name ist Lena, wie kann ich Ihnen heute helfen?",
    "Ihre Bestellung mit der Nummer 48213 wurde heute um 15:30 Uhr an den Versanddienstleister übergeben.",
    "Es tut mir wirklich leid, dass Ihr Paket noch nicht angekommen ist. Ich kümmere mich sofort persönlich darum.",
    "Die Rückerstattung über 14,90 € wird innerhalb von 3 bis 5 Werktagen auf Ihr Konto überwiesen.",
    "Ich habe für Sie das Support-Ticket #482 angelegt. Den Tracking-Link erhalten Sie gleich per E-Mail.",
    "Ihre Stornierung ist bestätigt. Möchten Sie die Retoure für Donnerstag, den 12.03.2026 einplanen?",
]
# The agent introduces itself with a name that matches the voice (PRESETS above use the female name).
AGENT_NAMES = {"female": "Lena", "male": "Jonas"}


def presets_for(voice: str) -> list[str]:
    name = AGENT_NAMES.get(voice, AGENT_NAMES["female"])
    return [p.replace(AGENT_NAMES["female"], name) for p in PRESETS]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm-load the phonemizer process and both engines once (CLAUDE.md §5A.1)."""
    t0 = time.perf_counter()
    configure_threads(NUM_THREADS)
    phonemizer = PhonemizerWorker()
    app.state.phonemizer = phonemizer
    app.state.engines = {
        "baseline": PiperBaselineEngine(phonemizer, num_threads=NUM_THREADS),
        "tiny": TinyKundenserviceEngine(num_threads=NUM_THREADS, vocos_default=TINY_VOCOS_DEFAULT),
    }
    _LOGGER.info("Engines ready in %.1f s (threads=%d)", time.perf_counter() - t0, NUM_THREADS)
    yield
    app.state.engines.clear()
    phonemizer.close()


app = FastAPI(title="Tiny-Kundenservice DE", version="0.1.0", lifespan=lifespan)

TELEMETRY_HEADERS = [
    "X-Inference-Ms", "X-Audio-Duration-Ms", "X-Real-Time-Factor", "X-Model-Size-Mb",
    "X-Frontend-Ms", "X-Engine-Mode", "X-Voice-Name", "X-Sample-Rate", "X-Vocos",
]
app.add_middleware(
    CORSMiddleware,  # lets n8n / other origins call the API and read telemetry
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=TELEMETRY_HEADERS,
)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    voice: Literal["male", "female"] = "male"
    vocos: Optional[bool] = Field(None, description="tiny only: Vocos filter on/off (default: server setting)")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND, media_type="text/html; charset=utf-8")


@app.get("/api/presets")
def presets() -> dict:
    return {"presets": PRESETS, "by_voice": {v: presets_for(v) for v in AGENT_NAMES}}


@app.get("/api/health")
def health(request: Request) -> dict:
    engines = request.app.state.engines
    return {
        "status": "ok",
        "threads": NUM_THREADS,
        "phonemizer": {
            "pid": request.app.state.phonemizer.pid,
            "alive": request.app.state.phonemizer.alive,
            "spawn_count": request.app.state.phonemizer.spawn_count,
            # GPL-3.0 boundary (CLAUDE.md §5A.2): eSpeak must never be loaded into this process.
            "espeak_in_server_process": "piper.espeakbridge" in sys.modules,
        },
        "engines": {
            name: {
                "display_name": e.display_name,
                "mode": e.mode,
                "voices": {v: {"name": e.voice_name(v), "size_mb": e.size_mb(v)} for v in ("male", "female")},
                **({"vocos_available": e.vocos_available, "vocos_default": e.vocos_default,
                    "size_mb_without_vocos": e.size_mb("male", vocos=False),
                    "size_mb_with_vocos": e.size_mb("male", vocos=True),
                    "frontend_size_mb": e.frontend_size_mb} if name == "tiny" else {}),
            }
            for name, e in engines.items()
        },
    }


@app.get("/api/normalize")
def normalize(request: Request, text: str) -> dict:
    normalized = normalize_de(text[:MAX_TEXT_CHARS])
    phonemes = request.app.state.phonemizer.phonemize(normalized)
    return {"text": text, "normalized": normalized, "phonemes": phonemes_to_string(phonemes)}


@app.post("/api/tts/{model}")
def tts(model: str, body: TTSRequest, request: Request) -> Response:
    # Sync handler: FastAPI runs it in its threadpool, so synthesis never blocks the event loop.
    engine = request.app.state.engines.get(model)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model}'. Use 'baseline' or 'tiny'.")
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text is empty.")

    if model == "tiny":
        result = engine.synthesize(text, body.voice, vocos=body.vocos)
        size_mb = engine.size_mb(body.voice, vocos=result.vocos)
    else:
        result = engine.synthesize(text, body.voice)
        size_mb = engine.size_mb(body.voice)
    headers = {
        "X-Inference-Ms": f"{result.inference_ms:.1f}",
        "X-Audio-Duration-Ms": f"{result.audio_duration_ms:.1f}",
        "X-Real-Time-Factor": f"{result.real_time_factor:.1f}",
        "X-Model-Size-Mb": f"{size_mb:.1f}",
        "X-Frontend-Ms": f"{result.frontend_ms:.1f}",
        "X-Engine-Mode": result.mode,
        "X-Voice-Name": engine.voice_name(body.voice),
        "X-Sample-Rate": str(result.sample_rate),
        "X-Vocos": "1" if result.vocos else "0",
        "Cache-Control": "no-store",
    }
    return Response(content=result.wav_bytes, media_type="audio/wav", headers=headers)
