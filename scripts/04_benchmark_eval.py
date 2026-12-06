"""Session 4 / Milestone 4: CPU speed, model size and Whisper WER for Piper vs Tiny-Kundenservice DE.

Runs on native Windows in the project .venv, with the same engine classes the FastAPI backend uses
(backend/tts_engine.py), so the numbers describe what /api/tts/* actually does.

  heldout  data/raw/heldout_cs.csv: 100 new customer-service sentences from the Session 2 frames
           (01_generate_text.build_cs) with their own seed; every train/val/hard sentence is excluded
           and the closest training sentence (word-set Jaccard) is reported.
  speed    synthesis speed with ONNX Runtime intra_op_num_threads=1 (process pinned to one logical
           core) and =4, over the 100 held-out + 100 hard-case sentences (raw text, so the normalizer
           runs as in production). Speed = total audio / total pure inference time (X-Real-Time-Factor).
  wer      faster-whisper (small, int8, CPU) WER per configuration on the same 200 sentences,
           cached per sentence in data/benchmarks/wer_<config>.jsonl (resumable: rerun to continue).
  verify   hard cases of the shipped model, synthesized once and scored with --model (DoD >= 90 % check).
  report   data/benchmarks/RESULTS.md (Markdown tables) + results.json.
  all      heldout, speed, wer, report.

Configurations: piper-thorsten (male, de_DE-thorsten-medium), piper-kerstin (female, de_DE-kerstin-low),
tiny-M2 / tiny-F2 (our trained model), each Tiny voice with and without the optional Vocos filter.

Usage:
  .venv\\Scripts\\python scripts\\04_benchmark_eval.py all
  .venv\\Scripts\\python scripts\\04_benchmark_eval.py wer --configs tiny-M2 tiny-F2
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import random
import statistics
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "benchmarks"
HELDOUT = RAW / "heldout_cs.csv"
HARD = RAW / "hard_cases.csv"
HELDOUT_SEED = 2026 + 424_242  # differs from the train (2026) and hard-case (2026 + 999_983) seeds

# name -> (engine, voice, vocos)
CONFIGS = {
    "piper-thorsten": ("baseline", "male", None),
    "piper-kerstin": ("baseline", "female", None),
    "tiny-M2": ("tiny", "male", False),
    "tiny-F2": ("tiny", "female", False),
    "tiny-M2+vocos": ("tiny", "male", True),
    "tiny-F2+vocos": ("tiny", "female", True),
}


def _load_script(name: str, filename: str):
    spec = spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Held-out customer-service set
# ---------------------------------------------------------------------------
def cmd_heldout(args) -> int:
    if HELDOUT.exists() and not args.force:
        print(f"{HELDOUT.name} exists ({sum(1 for _ in open(HELDOUT, encoding='utf-8')) - 1} rows); --force to rebuild")
        return 0
    gen = _load_script("gen", "01_generate_text.py")
    used = [r["text"] for r in csv.DictReader(open(RAW / "train_sentences.csv", encoding="utf-8"))]
    used += [r["text"] for r in csv.DictReader(open(HARD, encoding="utf-8"))]
    seen = {t.lower() for t in used}
    rows = gen.build_cs(random.Random(HELDOUT_SEED), args.n, gen.CS_FRAMES, seen)
    if len(rows) < args.n:
        raise SystemExit(f"only {len(rows)} new sentences could be built")
    train_words = [gen.words(t) for t in used]
    worst = []
    for r in rows:
        hw = gen.words(r["text"])
        worst.append(max(len(hw & tw) / max(1, len(hw | tw)) for tw in train_words))
    with open(HELDOUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "category", "text_raw", "text", "max_jaccard_train"])
        w.writeheader()
        for i, (r, j) in enumerate(zip(rows, worst)):
            w.writerow({"id": f"held{i:03d}", **r, "max_jaccard_train": round(j, 3)})
    print(f"wrote {HELDOUT} ({len(rows)} rows); closest training sentence Jaccard: "
          f"median {statistics.median(worst):.2f}, max {max(worst):.2f}; exact duplicates: 0 by construction")
    return 0


def load_items() -> list[dict]:
    if not HELDOUT.exists():
        raise SystemExit("run `heldout` first")
    held = [{"set": "heldout", **r} for r in csv.DictReader(open(HELDOUT, encoding="utf-8"))]
    hard = [{"set": "hard", **r} for r in csv.DictReader(open(HARD, encoding="utf-8"))]
    return held + hard


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------
class Engines:
    """Backend engines at one thread count (sessions are created with intra_op_num_threads=threads)."""

    def __init__(self, threads: int, need: set[str]):
        from backend.phonemizer_worker import PhonemizerWorker
        from backend.tts_engine import PiperBaselineEngine, TinyKundenserviceEngine, configure_threads
        configure_threads(threads)
        self.phonemizer = PhonemizerWorker() if "baseline" in need else None
        self.baseline = PiperBaselineEngine(self.phonemizer, num_threads=threads) if "baseline" in need else None
        self.tiny = TinyKundenserviceEngine(num_threads=threads) if "tiny" in need else None
        if self.tiny is not None and self.tiny.mode != "model":
            raise SystemExit("Tiny engine is not in 'model' mode: models/tiny_kundenservice/tiny_kundenservice.onnx missing")

    def synth(self, config: str, text: str):
        engine, voice, vocos = CONFIGS[config]
        if engine == "baseline":
            return self.baseline.synthesize(text, voice)
        return self.tiny.synthesize(text, voice, vocos=vocos)

    def size(self, config: str) -> tuple[str, float]:
        engine, voice, vocos = CONFIGS[config]
        if engine == "baseline":
            return self.baseline.voice_name(voice), self.baseline.size_mb(voice)
        return self.tiny.voice_name(voice), self.tiny.size_mb(voice, vocos)

    def close(self):
        if self.phonemizer is not None:
            self.phonemizer.close()


def _set_affinity(mask: int | None) -> int | None:
    """Pin this process to the logical cores in `mask` (Windows API); returns the previous mask."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    h = k32.GetCurrentProcess()
    proc, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not k32.GetProcessAffinityMask(h, ctypes.byref(proc), ctypes.byref(system)):
        raise OSError(ctypes.get_last_error())
    if mask is not None and not k32.SetProcessAffinityMask(h, ctypes.c_size_t(mask)):
        raise OSError(ctypes.get_last_error())
    return proc.value


def _pin_one_core(enable: bool):
    # one logical core (core 2, not core 0, which takes most interrupts)
    return _set_affinity(1 << 2) if enable else None


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def cmd_speed(args) -> int:
    items = load_items()
    configs = args.configs or list(CONFIGS)
    need = {CONFIGS[c][0] for c in configs}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "speed.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for threads in args.threads:
        eng = Engines(threads, need)
        before = _pin_one_core(threads == 1)
        try:
            for c in configs:
                for it in items[:5]:  # warm-up (sessions are already warm-loaded; this settles caches)
                    eng.synth(c, it["text_raw"])
                inf, aud, fe, per = 0.0, 0.0, 0.0, []
                t0 = time.perf_counter()
                for it in items:
                    r = eng.synth(c, it["text_raw"])
                    inf += r.inference_ms
                    aud += r.audio_duration_ms
                    fe += r.frontend_ms
                    per.append(r.inference_ms)
                wall = time.perf_counter() - t0
                name, mb = eng.size(c)
                res = {"config": c, "threads": threads, "pinned_one_core": threads == 1, "sentences": len(items),
                       "audio_s": round(aud / 1000, 1), "inference_s": round(inf / 1000, 2),
                       "speed_x": round(aud / inf, 1), "median_ms": round(statistics.median(per), 1),
                       "p95_ms": round(sorted(per)[math.ceil(0.95 * len(per)) - 1], 1),
                       "frontend_ms_mean": round(fe / len(items), 1), "wall_s": round(wall, 1),
                       "model": name, "size_mb": mb}
                results[f"{c}@{threads}"] = res
                path.write_text(json.dumps(results, indent=1), encoding="utf-8")
                print(f"{c:15s} threads={threads}: {res['speed_x']:7.1f}x real time  "
                      f"(median {res['median_ms']} ms, p95 {res['p95_ms']} ms, {res['audio_s']} s audio)", flush=True)
        finally:
            if before is not None:
                _set_affinity(before)
            eng.close()
    return 0


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------
def _transcribe(asr, wav_bytes: bytes) -> str:
    """faster-whisper decodes and resamples the WAV itself (PyAV), so any engine sample rate works."""
    segs, _ = asr.transcribe(io.BytesIO(wav_bytes), language="de", beam_size=3,
                             condition_on_previous_text=False, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def cmd_wer(args) -> int:
    synth_mod = _load_script("synth", "02_synthesize_data.py")  # the normalizer-aware WER used in Session 2/3
    items = load_items()
    configs = args.configs or list(CONFIGS)
    OUT.mkdir(parents=True, exist_ok=True)
    eng = Engines(4, {CONFIGS[c][0] for c in configs})
    asr = synth_mod.load_whisper(args.whisper_threads)
    fail_dir = OUT / "hard_failures"
    try:
        for c in configs:
            path = OUT / f"wer_{c}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
            todo = [it for it in items if it["id"] not in done]
            t0 = time.perf_counter()
            with open(path, "a", encoding="utf-8") as f:
                for k, it in enumerate(todo, 1):
                    r = eng.synth(c, it["text_raw"])
                    hyp = _transcribe(asr, r.wav_bytes)
                    w = synth_mod.wer(it["text"], hyp)
                    if it["set"] == "hard" and w > 0.10 and c.startswith("tiny"):
                        (fail_dir / c).mkdir(parents=True, exist_ok=True)
                        (fail_dir / c / f"{it['id']}.wav").write_bytes(r.wav_bytes)
                    f.write(json.dumps({"id": it["id"], "set": it["set"], "category": it["category"], "wer": round(w, 4),
                                        "ref": it["text"], "hyp": hyp}, ensure_ascii=False) + "\n")
                    f.flush()
                    if k % 50 == 0:
                        print(f"  {c}: {k}/{len(todo)} ({time.perf_counter() - t0:.0f} s)", flush=True)
            print(f"{c}: {len(todo)} new, {len(done)} cached", flush=True)
            if args.max_minutes and (time.perf_counter() - t0) / 60 > args.max_minutes:
                print("time budget reached; rerun to continue", flush=True)
                break
    finally:
        eng.close()
    return 0


def _wer_summary(c: str) -> dict | None:
    path = OUT / f"wer_{c}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {}
    for s in ("heldout", "hard"):
        ws = [r["wer"] for r in rows if r["set"] == s]
        if ws:
            out[s] = {"n": len(ws), "wer": round(100 * sum(ws) / len(ws), 2),
                      "ok": sum(w <= 0.10 for w in ws), "exact": sum(w == 0 for w in ws)}
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def cmd_report(args) -> int:
    import onnxruntime
    speed = json.loads((OUT / "speed.json").read_text()) if (OUT / "speed.json").exists() else {}
    wers = {c: _wer_summary(c) for c in CONFIGS}
    cpu = _cpu_name()
    lines = ["# Benchmark results (measured by `scripts/04_benchmark_eval.py`)", "",
             f"- Machine: {cpu}, {_os_name()}, Python {platform.python_version()}, "
             f"onnxruntime {onnxruntime.__version__}",
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M')}",
             "- Sentences: 100 held-out customer-service sentences (`data/raw/heldout_cs.csv`) + 100 hard cases "
             "(`data/raw/hard_cases.csv`), raw text through the production normalizer.",
             "- Speed = total audio duration / total pure ONNX inference time (the `X-Real-Time-Factor` header); "
             "text normalization and phonemization are excluded and listed separately.",
             "- 1 thread: `intra_op_num_threads=1`, process pinned to one logical core. 4 threads: `intra_op_num_threads=4`.",
             "- WER: faster-whisper `small` (int8, CPU), normalizer-aware scoring from Session 2; "
             "\"OK\" = sentence WER <= 10 %.", "",
             "| Configuration | Model | Size (MB) | 1 thread | 4 threads | Median ms (4 thr.) | Held-out WER | Hard WER | Hard OK |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CONFIGS:
        s1, s4, w = speed.get(f"{c}@1"), speed.get(f"{c}@4"), wers.get(c)
        if not (s1 or s4 or w):
            continue
        ref = s4 or s1
        held = f"{w['heldout']['wer']:.2f} %" if w and "heldout" in w else "–"
        hard = f"{w['hard']['wer']:.2f} %" if w and "hard" in w else "–"
        ok = f"{w['hard']['ok']}/{w['hard']['n']}" if w and "hard" in w else "–"
        lines.append(f"| {c} | {ref['model'] if ref else '–'} | {ref['size_mb'] if ref else '–'} | "
                     f"{str(s1['speed_x']) + 'x' if s1 else '–'} | {str(s4['speed_x']) + 'x' if s4 else '–'} | "
                     f"{s4['median_ms'] if s4 else '–'} | {held} | {hard} | {ok} |")
    fe = [v["frontend_ms_mean"] for k, v in speed.items() if k.endswith("@4")]
    if fe:
        lines += ["", "Front end (normalizer + phonemizer/G2P), mean per sentence at 4 threads: "
                  + ", ".join(f"{k.split('@')[0]} {v['frontend_ms_mean']} ms" for k, v in speed.items() if k.endswith("@4")) + "."]
    # Hard-case failures of the shipped default (Tiny, Vocos on is the server default)
    for c in ("tiny-M2+vocos", "tiny-F2+vocos", "tiny-M2", "tiny-F2"):
        path = OUT / f"wer_{c}.jsonl"
        if path.exists():
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            bad = [r for r in rows if r["set"] == "hard" and r["wer"] > 0.10]
            cats: dict[str, int] = {}
            for r in bad:
                cats[r["category"]] = cats.get(r["category"], 0) + 1
            lines += ["", f"<details><summary>{c}: {len(bad)} hard cases over 10 % WER "
                      f"({', '.join(f'{k} {v}' for k, v in sorted(cats.items(), key=lambda kv: -kv[1]))})</summary>", "",
                      "| id | WER | reference | Whisper heard |", "|---|---:|---|---|"]
            lines += [f"| {r['id']} | {100 * r['wer']:.0f} % | {r['ref']} | {r['hyp']} |" for r in bad]
            lines += ["", "</details>"]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps({"speed": speed, "wer": wers, "cpu": cpu}, indent=1), encoding="utf-8")
    print("\n".join(lines[:9 + len(CONFIGS) + 4]))
    return 0


# ---------------------------------------------------------------------------
# Hard-case verification (Definition of Done: >= 90 % correct)
# ---------------------------------------------------------------------------
VERIFY_CONFIGS = ("tiny-M2", "tiny-F2")  # the shipped model (Vocos is optional and outside the budget)


def cmd_verify(args) -> int:
    """Synthesize every hard case once (saved), then score the same audio with one Whisper model.

    A clip counts as correct when its WER is <= 10 % under the better of two readings of the
    transcript: as written (Session 2 scoring), and after our own normalizer (so "089-2677912" and
    "null acht neun, ..." compare equal when the digits match). Run once per Whisper model.
    """
    from faster_whisper import WhisperModel
    from backend.phonemizer_worker import normalize_de
    synth_mod = _load_script("synth", "02_synthesize_data.py")
    hard = [{"set": "hard", **r} for r in csv.DictReader(open(HARD, encoding="utf-8"))]
    audio_dir = OUT / "hard_audio"
    missing = [(c, h) for c in VERIFY_CONFIGS for h in hard if not (audio_dir / c / f"{h['id']}.wav").exists()]
    if missing:
        eng = Engines(4, {"tiny"})
        try:
            for c, h in missing:
                (audio_dir / c).mkdir(parents=True, exist_ok=True)
                (audio_dir / c / f"{h['id']}.wav").write_bytes(eng.synth(c, h["text_raw"]).wav_bytes)
        finally:
            eng.close()
        print(f"synthesized {len(missing)} clips into {audio_dir}", flush=True)
    asr = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.whisper_threads)
    tag = args.model.replace("/", "_")
    configs = args.configs or list(VERIFY_CONFIGS)
    rows = []
    t0 = time.perf_counter()
    for c in configs:
        for h in hard:
            wav = (audio_dir / c / f"{h['id']}.wav").read_bytes()
            hyp = _transcribe(asr, wav)
            w_raw = synth_mod.wer(h["text"], hyp)
            w_norm = synth_mod.wer(h["text"], normalize_de(hyp)) if hyp else 1.0
            rows.append({"config": c, "id": h["id"], "category": h["category"], "wer_raw": round(w_raw, 4),
                         "wer_norm": round(w_norm, 4), "wer": round(min(w_raw, w_norm), 4),
                         "ref": h["text"], "hyp": hyp})
        print(f"  {c} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        (OUT / f"verify_{tag}_{c}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        ok = sum(r["wer"] <= 0.10 for r in rs)
        print(f"{args.model} {c}: {ok}/{len(rs)} correct (<= 10 % WER), mean WER {100 * sum(r['wer'] for r in rs) / len(rs):.2f} %")
    return 0


def _os_name() -> str:
    if sys.platform == "win32":
        build = sys.getwindowsversion().build
        return f"Windows {'11' if build >= 22000 else '10'} (build {build})"
    return f"{platform.system()} {platform.release()}"


def _cpu_name() -> str:
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("heldout")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("speed")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS))
    p = sub.add_parser("wer")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS))
    p.add_argument("--whisper-threads", type=int, default=8)
    p.add_argument("--max-minutes", type=float, default=0)
    sub.add_parser("report")
    p = sub.add_parser("verify")
    p.add_argument("--model", default="small", help="faster-whisper model, e.g. small or large-v3-turbo")
    p.add_argument("--configs", nargs="+", choices=list(VERIFY_CONFIGS))
    p.add_argument("--whisper-threads", type=int, default=8)
    p = sub.add_parser("all")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "all":
        a = argparse.Namespace(n=args.n, force=args.force, threads=[1, 4], configs=None, whisper_threads=8, max_minutes=0)
        return cmd_heldout(a) or cmd_speed(a) or cmd_wer(a) or cmd_report(a)
    return {"heldout": cmd_heldout, "speed": cmd_speed, "wer": cmd_wer, "report": cmd_report, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
