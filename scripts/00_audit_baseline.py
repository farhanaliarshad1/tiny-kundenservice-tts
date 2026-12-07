"""Session 0: build and audit the 30-sentence failure baseline in data/baseline_30/.

Takes one clip per test sentence from the released upstream run
(`scripts/00_run_upstream.py`, upstream normalizer, voice M2, Vocos on; output in
data/upstream_eval/), copies it to data/baseline_30/, and checks every file:
format (24 kHz, mono, 16-bit), duration, peak and RMS level, leading and trailing
silence below -45 dBFS, and clipping. The Whisper transcript and WER come from
data/upstream_eval/results.csv.

Writes data/baseline_30/audit.csv and prints a summary. Exits 1 if a check fails.

Usage:
  .venv\\Scripts\\python scripts\\00_audit_baseline.py [--voice M2|F2]
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "upstream_eval"
DST = ROOT / "data" / "baseline_30"
EXPECTED_SR = 24000  # upstream apptor-tiny-tts-de.json: sample_rate
SILENCE_DB = -45.0
WER_FAIL = 0.10  # a clip above 10 % WER counts as failed


def read_wav(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0, sr, ch, width


def edge_silence_ms(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Leading and trailing time (ms) where 10 ms frames stay below SILENCE_DB."""
    hop = sr // 100
    n = len(x) // hop
    if n == 0:
        return 0.0, 0.0
    frames = x[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = np.flatnonzero(db > SILENCE_DB)
    if loud.size == 0:
        return n * 10.0, n * 10.0
    return loud[0] * 10.0, (n - 1 - loud[-1]) * 10.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="M2", choices=["M2", "F2"])
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(SRC / "results.csv", encoding="utf-8"))
            if r["voice"] == args.voice and r["vocos"] == "True"]
    if len(rows) != 30:
        print(f"expected 30 rows for {args.voice} with Vocos, found {len(rows)}; run 00_run_upstream.py --whisper first")
        return 1

    DST.mkdir(parents=True, exist_ok=True)
    out, problems = [], []
    for r in sorted(rows, key=lambda r: r["id"]):
        name = f"{r['id']}_{r['category']}.wav"
        shutil.copyfile(SRC / "wav" / r["file"], DST / name)
        x, sr, ch, width = read_wav(DST / name)
        lead, trail = edge_silence_ms(x, sr)
        peak = float(np.abs(x).max()) if x.size else 0.0
        rms_db = float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)) if x.size else -180.0
        clipped = int((np.abs(x) >= 0.999).sum())
        wer = float(r["wer"]) if r.get("wer") else float("nan")
        row = {
            "file": name, "id": r["id"], "category": r["category"],
            "sr": sr, "channels": ch, "bits": width * 8,
            "duration_s": round(len(x) / sr, 2), "peak": round(peak, 3), "rms_db": round(rms_db, 1),
            "lead_silence_ms": lead, "trail_silence_ms": trail, "clipped_samples": clipped,
            "wer": round(wer, 3), "wer_over_10pct": wer > WER_FAIL,
            "text": r["text"], "whisper": r.get("whisper", ""),
        }
        out.append(row)
        if (sr, ch, width) != (EXPECTED_SR, 1, 2):
            problems.append(f"{name}: format {sr} Hz / {ch} ch / {width * 8} bit")
        if row["duration_s"] < 0.5 or rms_db < -40:
            problems.append(f"{name}: empty or near-silent ({row['duration_s']} s, {rms_db:.1f} dBFS)")
        if clipped:
            problems.append(f"{name}: {clipped} clipped samples")

    with open(DST / "audit.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)

    wers = np.array([r["wer"] for r in out])
    print(f"{len(out)} WAVs in {DST.relative_to(ROOT)} (voice {args.voice}, Vocos on, upstream normalizer)")
    print(f"total audio {sum(r['duration_s'] for r in out):.1f} s, "
          f"mean WER {np.nanmean(wers) * 100:.1f}%, clips over 10% WER: {int((wers > WER_FAIL).sum())} of {len(out)}")
    print("max lead/trail silence: "
          f"{max(r['lead_silence_ms'] for r in out):.0f} / {max(r['trail_silence_ms'] for r in out):.0f} ms")
    for p in problems:
        print("PROBLEM:", p)
    print("audit:", "FAIL" if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
