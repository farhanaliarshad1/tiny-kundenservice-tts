"""Session 2 / Milestone 2: teacher audio for the German customer-service dataset.

Adapted from upstream tiny-voca `scripts/generate_audio.py` (Apache-2.0):
Qwen3-TTS 1.7B VoiceDesign creates two reference voices from text descriptions,
Qwen3-TTS-12Hz-1.7B-Base clones them for every sentence (batches of 8, OOM halving),
faster-whisper screens every clip, failures get one retry. Changes for this project:
German text and Whisper (multilingual `small`), our normalizer-aware WER, a 10 % WER
limit (upstream 15 %), -45 dBFS silence trimming, 24 kHz 16-bit mono WAV, clips over
10 s dropped (CLAUDE.md §5B.6), drop statistics per category.

Runs in the separate teacher environment (CUDA PyTorch + qwen-tts):
  .venv-teacher\\Scripts\\python scripts\\02_synthesize_data.py design
  .venv-teacher\\Scripts\\python scripts\\02_synthesize_data.py synth --limit 20 --root data/processed_dryrun
  .venv-teacher\\Scripts\\python scripts\\02_synthesize_data.py synth
  .venv-teacher\\Scripts\\python scripts\\02_synthesize_data.py report

RAM-safe: every clip is written to disk as soon as it is screened; nothing is kept in
memory between batches. Resumable: per-clip state lives in <root>/state.sqlite, so
re-running the same command continues where it stopped. Create <root>/STOP to stop
cleanly after the current batch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import sqlite3
import sys
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.phonemizer_worker import digits_to_words, normalize_de  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
TARGET_SR = 24000          # upstream apptor-tiny-tts-de.json sample_rate
SILENCE_DB = -45.0         # CLAUDE.md §5C.11
TRIM_MARGIN_S = 0.02       # keep 20 ms around speech so onsets are not clipped
MAX_SECONDS = 10.0         # CLAUDE.md §5B.6
MAX_WER = 0.10             # CLAUDE.md §5C.12
PEAK = 0.95                # upstream
REF_DIR = ROOT / "data" / "teacher" / "references"
SENTENCES = ROOT / "data" / "raw" / "train_sentences.csv"
HARD = ROOT / "data" / "raw" / "hard_cases.csv"

# Voice descriptions for Qwen3-TTS VoiceDesign (CLAUDE.md §5C.10: warm, patient, professional).
VOICES = {
    "female": {
        "instruct": ("A warm, calm and patient female customer-service agent in her mid thirties, native German "
                     "speaker with clear standard High German pronunciation, friendly and professional, "
                     "moderate speaking pace, relaxed and reassuring tone, studio-quality recording."),
    },
    "male": {
        "instruct": ("A warm, calm and patient male customer-service agent around forty, native German speaker "
                     "with clear standard High German pronunciation, friendly and professional, moderate "
                     "speaking pace, relaxed and reassuring baritone voice, studio-quality recording."),
    },
}
REF_TEXT = ("Guten Tag, hier ist der Kundenservice. Ich habe mir Ihre Bestellung gerade angesehen, "
            "und ich kümmere mich gerne persönlich darum, dass alles schnell geklärt wird.")


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def to_24k(w: np.ndarray, sr: int) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32).reshape(-1)
    if sr == TARGET_SR:
        return w
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr, TARGET_SR)
    return resample_poly(w, TARGET_SR // g, sr // g).astype(np.float32)


def trim_silence(w: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Cut leading/trailing audio whose 10 ms frame RMS is below SILENCE_DB (relative to full scale)."""
    hop = sr // 100
    n = len(w) // hop
    if n == 0:
        return w
    rms = np.sqrt((w[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    loud = np.flatnonzero(20 * np.log10(rms + 1e-9) > SILENCE_DB)
    if loud.size == 0:
        return w[:0]
    margin = int(TRIM_MARGIN_S * sr)
    return w[max(0, loud[0] * hop - margin): min(len(w), (loud[-1] + 1) * hop + margin)]


def write_wav(path: Path, w: np.ndarray, sr: int = TARGET_SR) -> None:
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(w, -1, 1) * 32767).astype("<i2").tobytes())
    os.replace(tmp, path)


def process(w: np.ndarray, sr: int) -> np.ndarray:
    """Teacher output -> 24 kHz, peak-normalized, silence-trimmed float32."""
    w = to_24k(w, sr)
    peak = float(np.max(np.abs(w))) if len(w) else 0.0
    if peak > 0:
        w = w * (PEAK / peak)
    return trim_silence(w)


# ---------------------------------------------------------------------------
# German WER that tolerates how Whisper writes numbers and codes
# ---------------------------------------------------------------------------
_SAME_WORD = {"at": "ät"}  # Whisper writes the spoken '@' as 'at'


def _canon(text: str) -> list[str]:
    t = text.lower().replace("-", "")
    t = re.sub(r"bindes+trich", "bindestrich", t)  # Whisper: 'Bindesstrich'
    t = re.sub(r"(bindestrich|schrägstrich)", r" \1 ", t)  # Whisper glues spelled URLs together
    t = re.sub(r"[^\wäöüß\s]", " ", t)
    return [_SAME_WORD.get(w, w) for w in t.split()]


def _split_glued(hyp: list[str], ref: list[str]) -> list[str]:
    """Whisper glues spelled addresses into one token ('supportatbeispiel', 'ekonto').
    Split a token that is not a reference word when it is exactly a sequence of reference
    words (or 'at' for the spoken '@'); otherwise keep it, so real errors still count."""
    vocab = set(ref) | {"at"}
    out = []
    for tok in hyp:
        if tok in vocab or len(tok) < 4:
            out.append(tok)
            continue
        best: list = [None] * (len(tok) + 1)  # best[i]: fewest-parts split of tok[:i]
        best[0] = []
        for i in range(1, len(tok) + 1):
            for j in range(i):
                if best[j] is not None and tok[j:i] in vocab and (best[i] is None or len(best[j]) + 1 < len(best[i])):
                    best[i] = best[j] + [tok[j:i]]
        if best[-1]:
            out.extend(_SAME_WORD.get(w, w) for w in best[-1])
        else:
            out.append(tok)
    return out


def _hyp_readings(ref: str, hyp: str) -> list[list[str]]:
    """Whisper's tokens as written, and with glued address tokens split. Scoring takes
    the better of the two, so splitting can only fix a tokenization miss, never add one."""
    r = _canon(ref)
    h = _canon(normalize_de(_expand_hyp(hyp, Counter(r))))
    return [h, _split_glued(h, r)]


def _expand_hyp(hyp: str, ref_words: Counter) -> str:
    """Whisper writes '4821 337', '73915' or 'KD-20245911'. Read such runs character by
    character when the reference spells them that way; otherwise leave them to normalize_de."""
    def repl(m: re.Match) -> str:
        run = m.group(0)
        spelled = digits_to_words(re.sub(r"[^\dA-Za-z]", "", run))
        hits = sum(1 for wd in spelled.split() if ref_words.get(wd))
        return spelled if hits >= max(1, len(spelled.split()) * 0.6) else run
    if not re.search(r"\d", hyp):
        return hyp
    # bare digit runs and letter-prefixed codes (not prices/times/dates, which normalize_de handles)
    hyp = re.sub(r"(?<![\d,.:])\b(?:[A-Z]{1,4}[- ]?)?\d{4,}(?:[ -]\d{2,})*\b(?![,.:]\d)", repl, hyp)
    # phone numbers in short groups ('0 800 262 9779'): at least 5 digits over 2+ groups
    return re.sub(r"(?<![\d,.:])\b\d{1,3}(?:[ /-]\d{2,}){1,4}\b(?![,.:]\d)",
                  lambda m: repl(m) if len(re.sub(r"\D", "", m.group(0))) >= 5 else m.group(0), hyp)


def _similar(a: str, b: str) -> bool:
    """Spelling variants of the same spoken word (Willy/Willi, essenzielle/essentielle)."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio() >= 0.8


_DIGIT_WORDS = {"null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"}


def digits_match(ref: str, hyp: str) -> bool:
    """Codes, phone and order numbers must be read exactly: one wrong digit fails the clip,
    even when the overall WER is under 10 %."""
    r = [w for w in _canon(ref) if w in _DIGIT_WORDS]
    if len(r) < 3:  # no code in this sentence
        return True
    return any(r == [w for w in h if w in _DIGIT_WORDS] for h in _hyp_readings(ref, hyp))


def wer(ref: str, hyp: str) -> float:
    """Word error rate after normalizing both sides; spelling variants count as matches."""
    r = _canon(ref)
    return min(_wer_words(r, h) for h in _hyp_readings(ref, hyp))


def _wer_words(r: list[str], h: list[str]) -> float:
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (not _similar(r[i - 1], h[j - 1])))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def load_whisper(threads: int):
    from faster_whisper import WhisperModel
    return WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=threads)


def transcribe(asr, w: np.ndarray) -> str:
    from scipy.signal import resample_poly
    segs, _ = asr.transcribe(resample_poly(w, 2, 3).astype(np.float32), language="de", beam_size=3,
                             condition_on_previous_text=False, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def load_model(name: str):
    import torch
    from qwen_tts import Qwen3TTSModel
    return Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16,
                                         attn_implementation="sdpa")


def mem_report() -> dict:
    import psutil
    import torch
    out = {"rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
           "sys_free_gb": round(psutil.virtual_memory().available / 1e9, 2)}
    if torch.cuda.is_available():
        out["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


# ---------------------------------------------------------------------------
# Stage 1: design the two reference voices
# ---------------------------------------------------------------------------
def cmd_design(args) -> int:
    import torch
    REF_DIR.mkdir(parents=True, exist_ok=True)
    cand_dir = REF_DIR / "candidates"
    cand_dir.mkdir(exist_ok=True)
    model = load_model(DESIGN_MODEL)
    print("supported languages:", model.get_supported_languages())
    asr = load_whisper(args.threads)
    voices = {}
    for voice, spec in VOICES.items():
        best = None
        for k in range(args.candidates):
            seed = args.seed + 1000 * (voice == "male") + k
            torch.manual_seed(seed)
            t0 = time.time()
            wavs, sr = model.generate_voice_design(text=REF_TEXT, instruct=spec["instruct"], language="German")
            w = process(wavs[0], sr)
            dur = len(w) / TARGET_SR
            hyp = transcribe(asr, w)
            e = wer(normalize_de(REF_TEXT), hyp)
            path = cand_dir / f"{voice}_{k}.wav"
            write_wav(path, w)
            print(f"{voice} cand {k} seed {seed}: {dur:.1f} s, WER {e:.3f}, {time.time() - t0:.1f} s | {hyp}")
            score = (e > 0.0, e, abs(dur - 9.0))
            if 4.0 <= dur <= 15.0 and (best is None or score < best[0]):
                best = (score, k, seed, e, dur)
        if best is None:
            print(f"no usable candidate for {voice}")
            return 1
        _, k, seed, e, dur = best
        (REF_DIR / f"{voice}.wav").write_bytes((cand_dir / f"{voice}_{k}.wav").read_bytes())
        voices[voice] = {"instruct": spec["instruct"], "text": REF_TEXT, "seed": seed, "candidate": k,
                         "wer": round(e, 4), "duration_s": round(dur, 2), "model": DESIGN_MODEL}
    (REF_DIR / "voices.json").write_text(json.dumps(voices, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(voices, indent=2, ensure_ascii=False))
    print("memory:", mem_report())
    print(f"Listen to {REF_DIR}\\female.wav and male.wav before the full run; "
          "other candidates are in candidates/.")
    return 0


# ---------------------------------------------------------------------------
# Stage 2: synthesize every sentence with the cloned voices
# ---------------------------------------------------------------------------
def load_jobs(limit: int | None, voice_mode: str) -> list[dict]:
    rows = list(csv.DictReader(open(SENTENCES, encoding="utf-8")))
    hard = {r["text"].lower() for r in csv.DictReader(open(HARD, encoding="utf-8"))}
    leaked = [r["id"] for r in rows if r["text"].lower() in hard]
    if leaked:
        raise SystemExit(f"hard-case leakage in train_sentences.csv: {leaked[:5]}")
    if limit:  # dry run: a spread of categories
        step = max(1, len(rows) // limit)
        rows = rows[::step][: (limit + 1) // 2 if voice_mode == "both" else limit]
    jobs = []
    for i, row in enumerate(rows):
        voices = ("female", "male") if voice_mode == "both" else (("female", "male")[i % 2],)
        for v in voices:
            jobs.append({"id": f"{row['id']}_{v}", "voice": v, "row": row})
    return jobs[:limit] if limit else jobs


def make_batches(jobs: list[dict], budget: int, max_batch: int) -> list[list[dict]]:
    """Group length-sorted jobs so that batch_size x longest text <= budget (upstream batches
    by padded frames the same way). Short sentences go in big batches, long ones in small ones;
    memory per batch stays at or below the measured batch-4 worst case."""
    batches, cur, longest = [], [], 0
    for j in jobs:
        n = len(j["row"]["text"])
        if cur and (len(cur) >= max_batch or (len(cur) + 1) * max(longest, n) > budget):
            batches.append(cur)
            cur, longest = [], 0
        cur.append(j)
        longest = max(longest, n)
    if cur:
        batches.append(cur)
    return batches


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no settings are changed;
    the request ends with the process). Lid close and critical battery still sleep."""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def cmd_synth(args) -> int:
    import torch
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    keep_awake()
    root = Path(args.root)
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    voices_meta = json.loads((REF_DIR / "voices.json").read_text(encoding="utf-8"))

    db = sqlite3.connect(root / "state.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER, payload TEXT)")
    db.commit()
    jobs = load_jobs(args.limit, args.voice_mode)
    jobs.sort(key=lambda j: (len(j["row"]["text"]), j["id"]))  # similar lengths batch well

    torch.set_num_threads(args.threads)
    model = load_model(BASE_MODEL)
    prompts = {v: model.create_voice_clone_prompt(ref_audio=str(REF_DIR / f"{v}.wav"), ref_text=m["text"],
                                                  x_vector_only_mode=False)[0]
               for v, m in voices_meta.items()}
    asr = load_whisper(args.threads)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_futures: list = []
    started = time.time()
    gen_seconds = 0.0
    audio_seconds = 0.0

    def analyze(batch, waves, sr, attempt, seed, secs):
        records = []
        for job, raw in zip(batch, waves):
            row = job["row"]
            w = process(np.asarray(raw), sr)
            dur = len(w) / TARGET_SR
            reasons, hyp, e = [], "", 1.0
            if not len(w) or not np.isfinite(w).all():
                reasons.append("invalid_or_silent")
            elif dur > MAX_SECONDS:
                reasons.append("over_10s")
            elif dur < 0.5 or not 0.8 <= len(row["text"].split()) / dur <= 6.0:
                reasons.append("speaking_rate")
            if not reasons:
                hyp = transcribe(asr, w)
                e = wer(row["text"], hyp)
                if e > MAX_WER:
                    reasons.append("wer")
                elif not digits_match(row["text"], hyp):
                    reasons.append("digits")
            if len(w) and np.isfinite(w).all():
                write_wav(wav_dir / f"{job['id']}.wav", w)
            payload = {"id": job["id"], "text_id": row["id"], "voice": job["voice"], "split": row["split"],
                       "category": row["category"], "source": row["source"], "license": row["license"],
                       "text": row["text"], "text_raw": row["text_raw"], "audio": f"wavs/{job['id']}.wav",
                       "duration_s": round(dur, 3), "wer": round(float(e), 4), "asr": hyp,
                       "teacher_model": BASE_MODEL, "seed": seed, "attempt": attempt,
                       "gen_seconds_batch": secs, "reasons": reasons}
            records.append((job["id"], "rejected" if reasons else "accepted", attempt, json.dumps(payload, ensure_ascii=False)))
        return records

    def collect(fut):
        nonlocal audio_seconds
        recs = fut.result()
        db.executemany("INSERT INTO clips(id,status,attempts,payload) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE "
                       "SET status=excluded.status, attempts=excluded.attempts, payload=excluded.payload", recs)
        db.commit()
        audio_seconds += sum(json.loads(p)["duration_s"] for *_, p in recs)

    def generate(batch, attempt, batch_id):
        nonlocal gen_seconds
        seed = args.seed + batch_id + attempt * 100_000
        torch.manual_seed(seed)
        t0 = time.time()
        try:
            waves, sr = model.generate_voice_clone(
                text=[j["row"]["text"] for j in batch], language=["German"] * len(batch),
                voice_clone_prompt=[prompts[j["voice"]] for j in batch], max_new_tokens=args.max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            mid = len(batch) // 2
            print(f"OOM at batch size {len(batch)}, splitting", flush=True)
            generate(batch[:mid], attempt, batch_id)
            generate(batch[mid:], attempt, batch_id + 50_000)
            return
        secs = round(time.time() - t0, 3)
        gen_seconds += secs
        pending_futures.append(pool.submit(analyze, batch, [np.asarray(w, dtype=np.float32) for w in waves],
                                           sr, attempt, seed, secs))
        del waves
        if len(pending_futures) >= 2:
            collect(pending_futures.pop(0))

    def progress(stage):
        counts = dict(db.execute("SELECT status, count(*) FROM clips GROUP BY status").fetchall())
        done = sum(counts.values())
        el = time.time() - started
        info = {"stage": stage, "target": len(jobs), "counts": counts, "elapsed_min": round(el / 60, 1),
                "gen_rtf": round(audio_seconds / gen_seconds, 2) if gen_seconds else None, **mem_report()}
        (root / "progress.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)
        return done

    stopped = False
    for attempt in (1, 2):
        state = {i: (s, n) for i, s, n in db.execute("SELECT id, status, attempts FROM clips")}
        todo = [j for j in jobs if (attempt == 1 and j["id"] not in state)
                or (attempt == 2 and state.get(j["id"], ("", 9))[0] == "rejected" and state[j["id"]][1] < 2
                    and "over_10s" not in state[j["id"]][0])]
        batches = make_batches(todo, args.batch_chars if attempt == 1 else args.batch_chars // 2, args.batch)
        print(f"attempt {attempt}: {len(todo)} clips in {len(batches)} batches "
              f"(budget {args.batch_chars} padded chars, max {args.batch})", flush=True)
        for k, batch in enumerate(batches):
            if (root / "STOP").exists():
                stopped = True
                break
            generate(batch, attempt, k + (0 if attempt == 1 else 20_000))
            if k % 10 == 9:
                progress("generating")
        while pending_futures:
            collect(pending_futures.pop(0))
        if stopped:
            break
    pool.shutdown(wait=True)
    progress("paused" if stopped else "complete")
    write_outputs(root)
    return 0


# ---------------------------------------------------------------------------
# Outputs: metadata.csv (accepted clips), rejected.jsonl, drop report
# ---------------------------------------------------------------------------
def write_outputs(root: Path) -> dict:
    db = sqlite3.connect(root / "state.sqlite")
    rows = [(s, json.loads(p)) for s, p in db.execute("SELECT status, payload FROM clips ORDER BY id")]
    acc = [p for s, p in rows if s == "accepted"]
    rej = [p for s, p in rows if s != "accepted"]
    fields = ["id", "audio", "text", "voice", "split", "category", "source", "license", "duration_s",
              "wer", "text_id", "text_raw", "teacher_model", "seed", "attempt"]
    with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(acc)
    with open(root / "rejected.jsonl", "w", encoding="utf-8") as fh:
        for p in rej:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    rej_dir = root / "rejected_wavs"  # kept for listening audits, not part of the dataset
    rej_dir.mkdir(exist_ok=True)
    for p in rej:
        f = root / p["audio"]
        if f.exists():
            os.replace(f, rej_dir / f.name)

    by_cat: dict = defaultdict(lambda: {"accepted": 0, "dropped": 0, "reasons": Counter()})
    for s, p in rows:
        c = by_cat[p["category"]]
        c["accepted" if s == "accepted" else "dropped"] += 1
        if s != "accepted":
            c["reasons"].update(p["reasons"])
    hard = {r["text"].lower() for r in csv.DictReader(open(HARD, encoding="utf-8"))}
    report = {
        "clips_total": len(rows), "accepted": len(acc), "dropped": len(rej),
        "drop_rate": round(len(rej) / max(1, len(rows)), 4),
        "hours_accepted": round(sum(p["duration_s"] for p in acc) / 3600, 3),
        "by_voice": dict(Counter(p["voice"] for p in acc)),
        "by_split": dict(Counter(p["split"] for p in acc)),
        "mean_wer_accepted": round(float(np.mean([p["wer"] for p in acc])), 4) if acc else None,
        "max_duration_s": max((p["duration_s"] for p in acc), default=0),
        "hard_case_leakage": sum(1 for p in acc if p["text"].lower() in hard),
        "by_category": {k: {"accepted": v["accepted"], "dropped": v["dropped"],
                            "drop_rate": round(v["dropped"] / max(1, v["accepted"] + v["dropped"]), 3),
                            "reasons": dict(v["reasons"])} for k, v in sorted(by_cat.items())},
    }
    (root / "drop_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "by_category"}, indent=2))
    return report


def cmd_report(args) -> int:
    write_outputs(Path(args.root))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design")
    d.add_argument("--candidates", type=int, default=4)
    s = sub.add_parser("synth")
    s.add_argument("--root", default=str(ROOT / "data" / "processed"))
    s.add_argument("--limit", type=int, help="first N clips only (dry run)")
    s.add_argument("--batch", type=int, default=6,
                   help="max clips per batch. VRAM is dominated by the per-clip voice prompt: measured peak "
                        "b4 6.24 GB, b6 7.25 GB, b8 7.86 GB, b12 8.66 GB (spills into system RAM on 8 GB)")
    s.add_argument("--batch-chars", type=int, default=846,
                   help="budget: clips x longest text per batch (846 = the benchmarked batch-6 worst case, "
                        "7.25 GB); limits long batches below --batch")
    s.add_argument("--voice-mode", choices=["both", "alternate"], default="alternate",
                   help="alternate (default, CLAUDE.md §5C.9 ~4,500 clips): one voice per sentence, alternating; both: every sentence in both voices (upstream recipe)")
    s.add_argument("--max-new-tokens", type=int, default=400)  # 12 Hz codec: 400 tokens = 33 s
    r = sub.add_parser("report")
    r.add_argument("--root", default=str(ROOT / "data" / "processed"))
    for p in (d, s):
        p.add_argument("--seed", type=int, default=20261202)
        p.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    return {"design": cmd_design, "synth": cmd_synth, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
