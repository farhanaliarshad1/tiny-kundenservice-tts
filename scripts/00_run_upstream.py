"""Milestone 0: run the released German upstream model (apptor-tiny-tts) on customer-service text.

For each of 30 test sentences and both voices (M2, F2) this script
  * records how the upstream front end normalizes the text (the main source of failures),
  * synthesizes audio with and without the Vocos filter, timing the TTS model and Vocos separately,
  * measures speed on 1 and 4 ONNX Runtime threads,
  * optionally transcribes every clip with faster-whisper and scores WER (--whisper).

Outputs (data/upstream_eval/):
  wav/<id>_<voice>[_novocos].wav, results.csv, normalization.csv, summary.json

Usage:
  .venv\\Scripts\\python scripts\\00_run_upstream.py [--whisper] [--whisper-model small]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "apptor-tiny-tts"
OUT = ROOT / "data" / "upstream_eval"

# category, sentence
SENTENCES = [
    ("greeting", "Guten Tag, hier ist der Kundenservice. Mein Name ist Lena, wie kann ich Ihnen heute helfen?"),
    ("greeting", "Vielen Dank für Ihren Anruf. Bitte nennen Sie mir zuerst Ihre Kundennummer."),
    ("formal", "Darf ich Ihnen dazu noch eine kurze Frage stellen, bevor ich den Vorgang abschließe?"),
    ("formal", "Selbstverständlich kümmere ich mich darum und melde mich bis morgen Mittag bei Ihnen."),
    ("empathy", "Es tut mir wirklich leid, dass Ihr Paket noch nicht angekommen ist."),
    ("empathy", "Ich verstehe Ihren Ärger vollkommen und entschuldige mich für die Unannehmlichkeiten."),
    ("hold", "Einen kleinen Moment bitte, ich verbinde Sie mit der zuständigen Fachabteilung."),
    ("goodbye", "Gibt es sonst noch etwas, das ich für Sie tun kann? Dann wünsche ich Ihnen einen schönen Tag."),
    ("ticket", "Ich habe für Sie das Support-Ticket #482 angelegt."),
    ("ticket", "Ihre Ticketnummer lautet 7 3 9 1 5, bitte notieren Sie sich diese."),
    ("order", "Ihre Bestellung mit der Nummer 48213 wurde heute versandt."),
    ("order", "Die Bestellnummer lautet 4821-337."),
    ("customer", "Ihre Kundennummer ist KD-2024-118."),
    ("price", "Die Rückerstattung über 14,90 € wird in 3 bis 5 Werktagen überwiesen."),
    ("price", "Die Versandkosten betragen 4,95 Euro, ab 50 € Bestellwert ist der Versand kostenlos."),
    ("price", "Sie erhalten 20 % Rabatt, also ca. 3,50 € weniger auf die Rechnung von 129,99 €."),
    ("date", "Ihre Retoure ist für Donnerstag, den 12.03.2026 eingeplant."),
    ("date", "Die Lieferung erfolgt voraussichtlich am 3. Mai zwischen 8 und 12 Uhr."),
    ("time", "Ihr Rückruftermin ist heute um 15:30 Uhr."),
    ("time", "Unsere Hotline ist Mo.-Fr. von 8:00 bis 18:00 Uhr erreichbar."),
    ("phone", "Sie erreichen uns unter 0800 123 4567."),
    ("phone", "Bitte rufen Sie die Nummer +49 30 1234567 an."),
    ("email", "Schreiben Sie uns gerne an service@beispiel-shop.de."),
    ("url", "Den Status finden Sie unter www.beispiel-shop.de/tracking."),
    ("terms", "Ihre Stornierung ist bestätigt, die Rückerstattung wurde bereits veranlasst."),
    ("terms", "Den Tracking-Link für Ihre Retoure erhalten Sie gleich per E-Mail."),
    ("terms", "Bitte loggen Sie sich in Ihren Account ein und laden Sie das Retourenlabel als PDF herunter."),
    ("abbrev", "Bitte senden Sie uns z. B. ein Foto des Schadens inkl. Lieferschein."),
    ("mixed", "Ihre Sendung DE123456789 ist im Paketzentrum Nr. 3 angekommen."),
    ("mixed", "Die IBAN endet auf 4711, der Betrag von 1.249,00 € wird am 1. Juni abgebucht."),
]


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def load_upstream():
    """Import the reviewed upstream front end and Speaker class from upstream/apptor-tiny-tts."""
    if not (UPSTREAM / "speak.py").exists():
        sys.exit(f"Missing {UPSTREAM}. Download apptor/apptor-tiny-tts there first.")
    sys.path.insert(0, str(UPSTREAM))
    import speak  # noqa: E402
    from tinyvoca import normalize_de, text as tv_text  # noqa: E402
    return speak, normalize_de, tv_text


def upstream_normalized(normalize_de, tv_text, sentence: str) -> str:
    """Exactly the normalization chain of tinyvoca.g2p_de.phonemize (without the G2P step)."""
    t = tv_text.normalize_text(sentence)
    t = normalize_de.prepare(t)
    t = tv_text.normalize_text(t)
    t = normalize_de.normalize(t)
    return tv_text.normalize_text(t)


class TimedSpeaker:
    """Same steps as upstream Speaker.speak, but times the TTS model and Vocos separately."""

    def __init__(self, speak, threads: int, pre=None):
        self.s_vocos = speak.Speaker(vocos=True, threads=threads)
        self.speak = speak
        self.pre = pre  # optional text normalizer applied before the upstream front end

    def run(self, text: str, voice: str, vocos: bool):
        s = self.s_vocos
        sr = s.meta["sample_rate"]
        out, tts_ms, voc_ms, unknown, n_tokens = [], 0.0, 0.0, [], 0
        if self.pre is not None:
            text = self.pre(text)
        for p in s._pieces(text, austrian=False):
            unknown.extend(p.unknown)
            n_tokens += len(p.ids)
            feeds = {"tokens": np.array([p.ids], np.int64), "stress": np.array([p.stress], np.int64),
                     "voice": np.array([s.meta["voices"].index(voice)], np.int64),
                     "speed": np.array([1.0], np.float32), "pitch_shift": np.array([0.0], np.float32),
                     "pitch_range": np.array([1.0], np.float32)}
            t0 = time.perf_counter()
            audio = s.tts.run(["audio"], feeds)[0][0].astype(np.float32)
            tts_ms += (time.perf_counter() - t0) * 1000
            if vocos:
                t0 = time.perf_counter()
                y = s.vocos.run(None, {"audio": audio[None], **s.kernels})[0][0]
                voc_ms += (time.perf_counter() - t0) * 1000
                audio = y[:len(audio)]
            audio = self.speak.trim_tail(audio, sr)
            peak = float(np.abs(audio).max()) if len(audio) else 0.0
            if peak > 0.95:
                audio = audio * (0.95 / peak)
            if out:
                out.append(np.zeros(int(0.12 * sr), np.float32))
            out.append(audio)
        audio = np.concatenate(out) if out else np.zeros(0, np.float32)
        return audio, tts_ms, voc_ms, unknown, n_tokens


# ---------------------------------------------------------------------------
# WER helpers: both sides go through OUR normalizer so "14,90 €" == "vierzehn Euro neunzig"
# ---------------------------------------------------------------------------

def _words(text: str, normalize) -> list[str]:
    t = normalize(text).lower()
    t = unicodedata.normalize("NFC", t).replace("-", " ")
    t = re.sub(r"[^\wäöüß ]+", " ", t)
    return t.split()


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)] / max(len(ref), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", action="store_true", help="transcribe clips with faster-whisper and score WER")
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--speed-repeats", type=int, default=3, help="timed repeats per sentence for the speed table")
    ap.add_argument("--normalizer", choices=["upstream", "ours"], default="upstream",
                    help="'ours' runs backend.phonemizer_worker.normalize_de before the upstream front end")
    ap.add_argument("--skip-speed", action="store_true")
    args = ap.parse_args()

    speak, normalize_de, tv_text = load_upstream()
    sys.path.insert(0, str(ROOT))
    from backend.phonemizer_worker import normalize_de as our_normalize  # noqa: E402

    global OUT
    if args.normalizer == "ours":
        OUT = OUT.with_name(OUT.name + "_ours")
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    pre = our_normalize if args.normalizer == "ours" else None
    sr = 24000

    # 1) Normalization comparison (deterministic, no audio needed)
    norm_rows = []
    for i, (cat, s) in enumerate(SENTENCES, 1):
        norm_rows.append({"id": f"s{i:02d}", "category": cat, "input": s,
                          "upstream_normalized": upstream_normalized(normalize_de, tv_text, s),
                          "ours_normalized": our_normalize(s)})
    with open(OUT / "normalization.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(norm_rows[0]))
        w.writeheader()
        w.writerows(norm_rows)

    # 2) Audio + timing at 4 threads (the default), both voices, with and without Vocos
    speaker4 = TimedSpeaker(speak, threads=4, pre=pre)
    speaker4.run("Hallo.", "M2", True)  # warm-up
    rows = []
    for i, (cat, s) in enumerate(SENTENCES, 1):
        sid = f"s{i:02d}"
        for voice in ("M2", "F2"):
            for vocos in (True, False):
                audio, tts_ms, voc_ms, unknown, n_tok = speaker4.run(s, voice, vocos)
                name = f"{sid}_{voice}{'' if vocos else '_novocos'}.wav"
                write_wav(OUT / "wav" / name, audio, sr)
                dur_ms = len(audio) / sr * 1000
                rows.append({"id": sid, "category": cat, "voice": voice, "vocos": vocos, "file": name,
                             "tokens": n_tok, "audio_ms": round(dur_ms, 1), "tts_ms": round(tts_ms, 1),
                             "vocos_ms": round(voc_ms, 1),
                             "rtf_x": round(dur_ms / max(tts_ms + voc_ms, 1e-3), 1),
                             "unknown_phones": " ".join(sorted(set(unknown))), "text": s})
        print(f"{sid} done", flush=True)

    # 3) Speed on 1 thread vs 4 threads (median over repeats, M2 only)
    speed = {}
    for threads in (() if args.skip_speed else (1, 4)):
        sp = speaker4 if threads == 4 else TimedSpeaker(speak, threads=1, pre=pre)
        sp.run("Hallo.", "M2", True)
        for vocos in (False, True):
            total_audio, total_tts, total_voc = 0.0, 0.0, 0.0
            for _, s in SENTENCES:
                runs = [sp.run(s, "M2", vocos) for _ in range(args.speed_repeats)]
                med = sorted(runs, key=lambda r: r[1] + r[2])[len(runs) // 2]
                total_audio += len(med[0]) / sr * 1000
                total_tts += med[1]
                total_voc += med[2]
            speed[f"threads{threads}_{'vocos' if vocos else 'novocos'}"] = {
                "audio_s": round(total_audio / 1000, 1), "tts_ms": round(total_tts, 1),
                "vocos_ms": round(total_voc, 1),
                "rtf_x": round(total_audio / (total_tts + total_voc), 1),
            }
            print(f"speed threads={threads} vocos={vocos}: {speed[list(speed)[-1]]}", flush=True)

    # 4) Optional Whisper scoring
    if args.whisper:
        from faster_whisper import WhisperModel
        model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8", cpu_threads=4)
        for r in rows:
            segs, _ = model.transcribe(str(OUT / "wav" / r["file"]), language="de", beam_size=5,
                                       condition_on_previous_text=False)
            hyp = " ".join(s.text.strip() for s in segs)
            r["whisper"] = hyp
            r["wer"] = round(wer(_words(r["text"], our_normalize), _words(hyp, our_normalize)), 3)
            print(f"{r['file']}: WER {r['wer']:.2f}  {hyp}", flush=True)

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(UPSTREAM.glob("*.onnx"))}
    summary = {"normalizer": args.normalizer, "model_files_mb": sizes, "speed": speed, "threads_default": 4,
               "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""), "n_sentences": len(SENTENCES)}
    if args.whisper:
        for vocos in (True, False):
            sub = [r for r in rows if r["vocos"] == vocos]
            summary[f"wer_mean_{'vocos' if vocos else 'novocos'}"] = round(statistics.mean(r["wer"] for r in sub), 3)
        summary["whisper_model"] = args.whisper_model
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
