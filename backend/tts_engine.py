"""TTS engine wrappers: Piper baseline and Tiny-Kundenservice DE.

Every engine is loaded once (FastAPI lifespan) and exposes::

    engine.synthesize(text, voice="male") -> SynthesisResult

``SynthesisResult.inference_ms`` measures pure model synthesis (ONNX runs only),
excluding text normalization and phonemization, which are reported separately in
``frontend_ms``.

Tiny-Kundenservice DE
---------------------
Runs a tiny-voca-architecture German model through ONNX Runtime:

* our customer-service normalizer (``normalize_de``) first,
* then the apptor letter-to-sound model (``apptor-g2p-de.onnx``, no eSpeak NG),
* then the TTS model (24 kHz, voices F2/M2),
* then, optionally, a Vocos filter: for the male voice our fine-tuned
  ``tiny_kundenservice_vocos_male.int8.onnx`` (Session 5: trained on our M2 voice, with a fixed
  output EQ built in), for the female voice apptor's ``apptor-vocos-de.int8.onnx``.

It loads our trained model ``models/tiny_kundenservice/tiny_kundenservice.onnx`` + ``.json``
(Session 3 export, mode ``model``). If that file is missing it falls back to the released
upstream German model ``apptor-tiny-tts-de.onnx`` (mode ``upstream``).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .phonemizer_worker import PhonemizerWorker, normalize_de

_LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
PIPER_DIR = ROOT / "models" / "piper"
TINY_DIR = ROOT / "models" / "tiny_kundenservice"
UPSTREAM_DIR = Path(os.environ.get("TINY_UPSTREAM_DIR", ROOT / "upstream" / "apptor-tiny-tts"))

PIPER_VOICES = {
    "male": "de_DE-thorsten-medium",
    "female": "de_DE-kerstin-low",
}

SENTENCE_PAUSE_S = 0.18


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def configure_threads(num_threads: int) -> None:
    """Pin math-library thread pools (CLAUDE.md §4A.2) before any session is created."""
    os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(num_threads))
    if "torch" in sys.modules:  # only if something already imported torch; never import it here
        sys.modules["torch"].set_num_threads(num_threads)


def make_session_options(num_threads: int):
    import onnxruntime

    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """float32 [-1, 1] or int16 mono -> 16-bit PCM WAV bytes."""
    if audio.dtype != np.int16:
        audio = np.clip(audio, -1.0, 1.0)
        audio = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(audio.tobytes())
    return buf.getvalue()


def file_size_mb(*paths: Path, ndigits: Optional[int] = 1) -> float:
    mb = sum(p.stat().st_size for p in paths if p.exists()) / 1e6  # decimal MB
    return round(mb, ndigits) if ndigits is not None else mb


def _peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio * (peak / m) if m > 1e-6 else audio


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    sample_rate: int
    inference_ms: float
    frontend_ms: float
    audio_duration_ms: float
    normalized_text: str
    engine: str
    mode: str
    vocos: bool = False

    @property
    def real_time_factor(self) -> float:
        return self.audio_duration_ms / max(self.inference_ms, 1e-3)


# ---------------------------------------------------------------------------
# Piper ONNX runner (also used for a Piper-compatible Tiny export)
# ---------------------------------------------------------------------------


@dataclass
class _OnnxVoice:
    name: str
    voice: object  # piper.PiperVoice
    sample_rate: int
    size_mb: float


def _load_piper_voice(onnx_path: Path, num_threads: int, espeak_data_dir: Path) -> _OnnxVoice:
    import onnxruntime
    from piper import PiperVoice
    from piper.config import PiperConfig

    config_path = Path(f"{onnx_path}.json")
    import json

    with open(config_path, "r", encoding="utf-8") as fh:
        config = PiperConfig.from_dict(json.load(fh))

    session = onnxruntime.InferenceSession(
        str(onnx_path),
        sess_options=make_session_options(num_threads),
        providers=["CPUExecutionProvider"],
    )
    voice = PiperVoice(config=config, session=session, espeak_data_dir=espeak_data_dir)
    return _OnnxVoice(
        name=onnx_path.stem,
        voice=voice,
        sample_rate=config.sample_rate,
        size_mb=file_size_mb(onnx_path, config_path),
    )


def _synthesize_onnx(
    ov: _OnnxVoice, phonemizer: PhonemizerWorker, text: str, engine: str, mode: str,
    length_scale: Optional[float] = None,
) -> SynthesisResult:
    from piper.config import SynthesisConfig

    voice = ov.voice
    t0 = time.perf_counter()
    normalized = normalize_de(text)
    sentences = phonemizer.phonemize(
        normalized, vowel_clusters=getattr(voice.config, "vowel_clusters", None),
        voice=voice.config.espeak_voice,
    )
    id_seqs = [voice.phonemes_to_ids(s) for s in sentences]
    frontend_ms = (time.perf_counter() - t0) * 1000

    syn_config = SynthesisConfig(length_scale=length_scale)
    pause = np.zeros(int(ov.sample_rate * SENTENCE_PAUSE_S), dtype=np.float32)
    chunks: list[np.ndarray] = []
    t1 = time.perf_counter()
    for ids in id_seqs:
        audio = np.asarray(voice.phoneme_ids_to_audio(ids, syn_config), dtype=np.float32)
        if chunks:
            chunks.append(pause)
        chunks.append(audio)
    inference_ms = (time.perf_counter() - t1) * 1000

    audio = _peak_normalize(np.concatenate(chunks)) if chunks else np.zeros(1, dtype=np.float32)
    return SynthesisResult(
        wav_bytes=to_wav_bytes(audio, ov.sample_rate),
        sample_rate=ov.sample_rate,
        inference_ms=inference_ms,
        frontend_ms=frontend_ms,
        audio_duration_ms=len(audio) / ov.sample_rate * 1000,
        normalized_text=normalized,
        engine=engine,
        mode=mode,
    )


class PiperBaselineEngine:
    """Piper baseline (de_DE-thorsten-medium; kerstin-low as optional female voice)."""

    name = "baseline"
    display_name = "Piper"
    mode = "model"

    def __init__(self, phonemizer: PhonemizerWorker, num_threads: int = 4):
        self.phonemizer = phonemizer
        self.voices: dict[str, _OnnxVoice] = {}
        for style, voice_name in PIPER_VOICES.items():
            path = PIPER_DIR / f"{voice_name}.onnx"
            if path.exists() and Path(f"{path}.json").exists():
                self.voices[style] = _load_piper_voice(path, num_threads, phonemizer.espeak_data_dir)
                _LOGGER.info("Loaded Piper voice %s (%s MB)", voice_name, self.voices[style].size_mb)
        if "male" not in self.voices:
            raise FileNotFoundError(
                f"Missing {PIPER_DIR / (PIPER_VOICES['male'] + '.onnx')}. "
                "Run: python scripts/00_download_piper_voices.py"
            )
        self.warmup()

    def _voice(self, style: str) -> _OnnxVoice:
        return self.voices.get(style) or self.voices["male"]

    def size_mb(self, style: str = "male") -> float:
        return self._voice(style).size_mb

    def voice_name(self, style: str = "male") -> str:
        return self._voice(style).name

    def warmup(self) -> None:
        for style in self.voices:
            self.synthesize("Hallo.", style)

    def synthesize(self, text: str, voice: str = "male") -> SynthesisResult:
        return _synthesize_onnx(self._voice(voice), self.phonemizer, text, self.name, self.mode)


# ---------------------------------------------------------------------------
# Tiny-Kundenservice DE (tiny-voca architecture, apptor German front end)
# ---------------------------------------------------------------------------

TINY_VOICES = {"male": "M2", "female": "F2"}
TINY_SENTENCE_GAP_S = 0.12
# Per-voice Vocos filter (Session 5). apptor's filter left our male voice buzzy, so the male voice
# uses the filter fine-tuned on it; the female voice keeps apptor's (judged fine in the listening test).
TINY_VOCOS_FILES = {"male": TINY_DIR / "tiny_kundenservice_vocos_male.int8.onnx"}


def _load_apptor_frontend(upstream_dir: Path):
    """Import the reviewed apptor German front end (G2P model, no eSpeak) and audio helpers."""
    g2p_path = upstream_dir / "apptor-g2p-de.onnx"
    if not g2p_path.exists():
        raise FileNotFoundError(
            f"Missing {g2p_path}. Download apptor/apptor-tiny-tts into {upstream_dir} "
            "(see docs/MILESTONE0_REPORT.md)."
        )
    os.environ["APPTOR_G2P_MODEL"] = str(g2p_path)
    if str(upstream_dir) not in sys.path:
        sys.path.insert(0, str(upstream_dir))
    import speak  # noqa: E402  (vocos_kernels, trim_tail)
    from tinyvoca import g2p_de  # noqa: E402

    return g2p_de, speak, g2p_path


class TinyKundenserviceEngine:
    """Tiny-Kundenservice DE: our trained model if present, else the released apptor German model."""

    name = "tiny"
    display_name = "Tiny-Kundenservice DE"

    def __init__(self, num_threads: int = 4, vocos_default: bool = True,
                 upstream_dir: Path = UPSTREAM_DIR):
        import onnxruntime

        self.g2p, speak, self.g2p_path = _load_apptor_frontend(upstream_dir)
        self._trim_tail = speak.trim_tail

        trained = TINY_DIR / "tiny_kundenservice.onnx"
        if trained.exists() and trained.with_suffix(".json").exists():
            self.model_path, self.mode = trained, "model"
        else:
            self.model_path, self.mode = upstream_dir / "apptor-tiny-tts-de.onnx", "upstream"
        self.meta = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.meta["sample_rate"])
        self.max_tokens = int(self.meta.get("max_tokens", 512))
        self.voice_ids = {v: i for i, v in enumerate(self.meta["voices"])}

        opts = make_session_options(num_threads)
        self.tts = onnxruntime.InferenceSession(str(self.model_path), sess_options=opts,
                                                providers=["CPUExecutionProvider"])
        # Vocos filter per voice: our fine-tuned file where it exists (only with our model, it was
        # trained on our model's output), otherwise apptor's.
        apptor_vocos = upstream_dir / "apptor-vocos-de.int8.onnx"
        self.vocos_paths: dict[str, Path] = {}
        for style in TINY_VOICES:
            own = TINY_VOCOS_FILES.get(style)
            path = own if (self.mode == "model" and own is not None and own.exists()) else apptor_vocos
            if path.exists():
                self.vocos_paths[style] = path
        sessions: dict[Path, object] = {}
        for path in set(self.vocos_paths.values()):
            sessions[path] = onnxruntime.InferenceSession(str(path), sess_options=opts,
                                                          providers=["CPUExecutionProvider"])
        self.vocos = {style: sessions[path] for style, path in self.vocos_paths.items()}
        if self.vocos:
            self.kernels = speak.vocos_kernels()
        self.vocos_default = vocos_default and bool(self.vocos)

        self._tts_mb = file_size_mb(self.model_path, ndigits=None)  # exact; rounded once in size_mb
        self._vocos_mb = {s: file_size_mb(p, ndigits=None) for s, p in self.vocos_paths.items()}
        self.frontend_size_mb = file_size_mb(self.g2p_path)
        _LOGGER.info("Loaded Tiny engine (%s): %s %.1f MB, Vocos %s, G2P %.1f MB",
                     self.mode, self.model_path.name, self._tts_mb,
                     {s: f"{p.name} {self._vocos_mb[s]:.1f} MB" for s, p in self.vocos_paths.items()},
                     self.frontend_size_mb)
        self.warmup()

    @property
    def vocos_available(self) -> bool:
        return bool(self.vocos)

    def _use_vocos(self, vocos: Optional[bool], style: str = "male") -> bool:
        if style not in self.vocos:
            return False
        return self.vocos_default if vocos is None else bool(vocos)

    def size_mb(self, style: str = "male", vocos: Optional[bool] = None) -> float:
        """Measured size of the synthesis weights used (TTS model, plus that voice's Vocos when on)."""
        return round(self._tts_mb + (self._vocos_mb[style] if self._use_vocos(vocos, style) else 0.0), 1)

    def voice_name(self, style: str = "male") -> str:
        return f"{self.model_path.stem} {TINY_VOICES.get(style, 'M2')}"

    def warmup(self) -> None:
        for style in TINY_VOICES:
            self.synthesize("Hallo, guten Tag.", style, vocos=False)
            if style in self.vocos:
                self.synthesize("Hallo, guten Tag.", style, vocos=True)

    def _pieces(self, text: str):
        """Sentences, then clauses or halves, so no piece exceeds the model's token limit."""
        for sentence in re.split(r"(?<=[.!?…])\s+", text.strip()):
            if not sentence.strip():
                continue
            try:
                p = self.g2p.phonemize(sentence)
            except ValueError:  # nothing to pronounce
                continue
            if len(p.ids) <= self.max_tokens:
                yield p
                continue
            parts = re.split(r"(?<=[,;:—])\s+", sentence)
            if len(parts) == 1:
                words = sentence.split()
                parts = [" ".join(words[: len(words) // 2]), " ".join(words[len(words) // 2:])]
            for part in parts:
                yield from self._pieces(part)

    def synthesize(self, text: str, voice: str = "male", vocos: Optional[bool] = None) -> SynthesisResult:
        style = voice if voice in TINY_VOICES else "male"
        use_vocos = self._use_vocos(vocos, style)
        sr = self.sample_rate
        t0 = time.perf_counter()
        normalized = normalize_de(text)
        pieces = list(self._pieces(normalized))
        frontend_ms = (time.perf_counter() - t0) * 1000

        voice_id = self.voice_ids[TINY_VOICES.get(voice, "M2")]
        out: list[np.ndarray] = []
        inference_ms = 0.0
        for p in pieces:
            feeds = {
                "tokens": np.array([p.ids], np.int64), "stress": np.array([p.stress], np.int64),
                "voice": np.array([voice_id], np.int64), "speed": np.array([1.0], np.float32),
                "pitch_shift": np.array([0.0], np.float32), "pitch_range": np.array([1.0], np.float32),
            }
            t1 = time.perf_counter()
            audio = self.tts.run(["audio"], feeds)[0][0].astype(np.float32)
            if use_vocos:
                y = self.vocos[style].run(None, {"audio": audio[None], **self.kernels})[0][0]
                audio = y[: len(audio)]
            inference_ms += (time.perf_counter() - t1) * 1000
            audio = self._trim_tail(audio, sr)
            peak = float(np.abs(audio).max()) if len(audio) else 0.0
            if peak > 0.95:
                audio = audio * (0.95 / peak)
            if out:
                out.append(np.zeros(int(TINY_SENTENCE_GAP_S * sr), np.float32))
            out.append(audio)

        audio = np.concatenate(out) if out else np.zeros(int(0.2 * sr), np.float32)
        return SynthesisResult(
            wav_bytes=to_wav_bytes(audio, sr),
            sample_rate=sr,
            inference_ms=inference_ms,
            frontend_ms=frontend_ms,
            audio_duration_ms=len(audio) / sr * 1000,
            normalized_text=normalized,
            engine=self.name,
            mode=self.mode,
            vocos=use_vocos,
        )
