"""Session 3 / Milestone 3: train Tiny-Kundenservice DE (runs in WSL2 Ubuntu, ~/.venv-wsl).

Adapts the upstream tiny-voca recipe (vendored and patched in third_party/tiny_voca, see its NOTICE):
fine-tunes the released apptor German model (rebuilt from ONNX by 03a_rebuild_apptor_checkpoint.py)
on our teacher data. Every heavy step is upstream code run as a subprocess; this script only
wires paths and flags, supervises, monitors and evaluates.

  prepare      tiny_voca.prepare per split -> ~/tks/features (features on the Linux file system)
  aligner      download facebook/wav2vec2-lv-60-espeak-cv-ft and check it covers every German phone
  annotate     tiny_voca.annotate (forced alignment, --refine 0) -> ~/tks/annotations, then subsets + stats
  bench        100 steps per --batch-frames candidate (GAN phase on = worst case); VRAM / RAM / s per step
  overfit      100 sentences, memorisation check from the apptor weights
  stage1       broad German set (train_broad.jsonl) from the apptor weights
  stage2       customer-service set (train_cs.jsonl), continuing from stage 1
  eval         render samples + faster-whisper WER on test and hard cases for every kept checkpoint
  status       last metrics and monitor lines of a run

Training runs under a supervisor: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, a restart
loop that resumes from <run>/last.pt after any crash (train.py auto-resumes, see NOTICE), a
monitor thread logging nvidia-smi memory/temperature and system RAM every 30 s, and a STOP file
(<run>/STOP) for a clean stop. Each save's inference.pt is kept as ckpt/inference-<step>.pt.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("TKS_WORK", Path.home() / "tks"))
FEATURES = WORK / "features"
ANNOTATIONS = WORK / "annotations"
RUNS = WORK / "runs"
PROCESSED = ROOT / "data" / "processed"
INIT = ROOT / "models" / "tiny_kundenservice" / "apptor_de_init.pt"
ALIGNER = "facebook/wav2vec2-lv-60-espeak-cv-ft"
SPLITS = ("train", "validation", "test")
VRAM_LIMIT_GB = 7.2          # SESSIONS.md exit gate
EFFECTIVE_FRAMES = 9000      # upstream default batch (frames per optimizer step)

# Fine-tuning recipe (CLAUDE.md §5B.7, Session 3 plan). Steps for stage1/stage2 come from the benchmark.
COMMON = ["--precision", "bf16", "--stream", "--max-seconds", "1e9", "--save-every", "500",
          "--log-every", "10", "--validation-size", "32", "--teacher-hold", "0", "--teacher-ramp", "1",
          "--lr-half-life", "1000000", "--warmup", "200"]
STAGES = {
    "overfit": {"train": "train.jsonl", "steps": 1500, "lr": "1e-4", "gan_start": 100000, "extra": ["--subset", "100"],
                "init": "apptor", "keep_every": 500},
    "stage1": {"train": "train_broad.jsonl", "steps": 8000, "lr": "1e-4", "gan_start": 1500, "gan_ramp": 2000,
               "init": "apptor", "keep_every": 2000},
    "stage2": {"train": "train_cs.jsonl", "steps": 4000, "lr": "5e-5", "gan_start": 0, "gan_ramp": 1,
               "init": "stage1", "keep_every": 1000},
}


def env() -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT / "third_party") + os.pathsep + e.get("PYTHONPATH", "")
    e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # CLAUDE.md §5B.6
    e.setdefault("HF_HUB_OFFLINE", "0")
    return e


def run(cmd: list[str], log: Path | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    if log is None:
        return subprocess.call(cmd, env=env())
    with open(log, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            if not line.startswith('{"step"') or '"validation_' in line:
                sys.stdout.write(line)
                sys.stdout.flush()
        return p.wait()


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------
def _gpu() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,utilization.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        used, temp, util, power = [x.strip() for x in out.strip().split(",")]
        return {"gpu_mem_gb": round(float(used) / 1024, 2), "gpu_temp_c": int(float(temp)),
                "gpu_util": int(float(util)), "gpu_power_w": float(power) if power not in ("[N/A]", "") else None}
    except Exception as error:  # noqa: BLE001 - monitoring must never stop training
        return {"gpu_error": str(error)[:80]}


def _ram() -> dict:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":")
        info[key] = int(value.split()[0]) / 1024 / 1024
    return {"ram_used_gb": round(info["MemTotal"] - info["MemAvailable"], 2), "ram_total_gb": round(info["MemTotal"], 2)}


class Monitor(threading.Thread):
    def __init__(self, run_dir: Path, interval: float = 30.0):
        super().__init__(daemon=True)
        self.run_dir, self.interval, self.stop = run_dir, interval, threading.Event()
        self.peak = {"gpu_mem_gb": 0.0, "gpu_temp_c": 0, "ram_used_gb": 0.0}
        self.kept: set[int] = set()

    def keep_checkpoints(self):
        """Copy every saved inference.pt so the best one (by WER) can be picked later."""
        metrics = self.run_dir / "metrics.jsonl"
        inference = self.run_dir / "inference.pt"
        if not metrics.exists() or not inference.exists():
            return
        try:
            import torch
            step = int(torch.load(inference, map_location="cpu", weights_only=True)["step"])
        except Exception:  # noqa: BLE001 - file may be mid-write (atomic replace makes this rare)
            return
        if step not in self.kept:
            (self.run_dir / "ckpt").mkdir(exist_ok=True)
            shutil.copy2(inference, self.run_dir / "ckpt" / f"inference-{step:08d}.pt")
            self.kept.add(step)

    def run(self):
        while not self.stop.is_set():
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **_gpu(), **_ram()}
            for k in self.peak:
                if isinstance(rec.get(k), (int, float)):
                    self.peak[k] = max(self.peak[k], rec[k])
            with open(self.run_dir / "monitor.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if rec.get("gpu_temp_c", 0) >= 87:
                print(f"WARNING: GPU at {rec['gpu_temp_c']} C - check cooling / power mode", flush=True)
            self.keep_checkpoints()
            self.stop.wait(self.interval)


def last_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return {}
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else {}


# ---------------------------------------------------------------------------
# Data stages
# ---------------------------------------------------------------------------
def cmd_prepare(args) -> int:
    FEATURES.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        src = PROCESSED / f"{split}.jsonl"
        if args.limit:
            rows = src.read_text(encoding="utf-8").splitlines()[: args.limit]
            src = WORK / f"bench-{split}.jsonl"
            # audio paths are relative to the JSONL folder: make them absolute for the copy
            fixed = []
            for r in rows:
                row = json.loads(r)
                row["audio"] = str(PROCESSED / row["audio"])
                fixed.append(json.dumps(row, ensure_ascii=False))
            src.write_text("\n".join(fixed) + "\n", encoding="utf-8")
        out = FEATURES if not args.limit else WORK / "features-bench"
        cmd = [sys.executable, "-m", "tiny_voca.prepare", "--inputs", str(src), "--output", str(out), "--split", split]
        if (out / f"{split}.jsonl").exists() or (out / f"{split}.preparation.json").exists():
            cmd.append("--resume")
        t0 = time.time()
        if run(cmd):
            return 1
        print(f"prepare {split}: {time.time() - t0:.1f} s", flush=True)
        if args.limit:
            break
    return 0


def cmd_aligner(args) -> int:
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(ALIGNER))
    vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "third_party"))
    from tiny_voca.align import ALIGNER_LABEL_FALLBACK
    from tiny_voca.text import PHONE_SET
    missing = sorted(p for p in PHONE_SET if p not in vocab and p not in ALIGNER_LABEL_FALLBACK)
    print(f"aligner {ALIGNER}: {len(vocab)} labels at {path}")
    print(f"German phones covered: {len(PHONE_SET) - len(missing)}/{len(PHONE_SET)}; missing: {missing}")
    for phone, label in ALIGNER_LABEL_FALLBACK.items():
        print(f"  fallback {phone!r} -> {label!r}: {'in vocab' if label in vocab else 'NOT in vocab'}")
    return 1 if missing else 0


def cmd_annotate(args) -> int:
    cmd = [sys.executable, "-m", "tiny_voca.annotate", "--features", str(FEATURES), "--output", str(ANNOTATIONS),
           "--dataset-revision", "session2-2026-12-03", "--refine", "0"]
    if ANNOTATIONS.exists() and any(ANNOTATIONS.iterdir()):
        cmd.append("--resume")
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if run(cmd):
        return 1
    if not args.limit:
        for sub in ("subsets", "stats"):
            if run([sys.executable, str(ROOT / "scripts" / "03_prepare_data.py"), sub, "--annotation", str(ANNOTATIONS)]):
                return 1
    return 0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_cmd(stage: str, out: Path, steps: int, batch_frames: int, accum: int, max_batch: int,
              init: Path | None, extra: list[str] | None = None) -> list[str]:
    s = STAGES.get(stage, STAGES["stage1"])
    cmd = [sys.executable, "-m", "tiny_voca.train", "--train", str(ANNOTATIONS / s["train"]),
           "--validation", str(ANNOTATIONS / "validation.jsonl"), "--output", str(out),
           "--steps", str(steps), "--batch-frames", str(batch_frames), "--max-batch", str(max_batch),
           "--accum", str(accum), "--learning-rate", s["lr"], "--gan-start", str(s["gan_start"]),
           "--gan-ramp", str(s.get("gan_ramp", 2000)), "--keep-every", str(s["keep_every"]),
           "--stop-file", str(out / "STOP"), *COMMON, *s.get("extra", []), *(extra or [])]
    if init is not None:
        cmd += ["--init-from", str(init)]
        if init == INIT:
            cmd.append("--new-data")
    return cmd


def supervise(run_dir: Path, cmd: list[str], steps: int, max_restarts: int = 20) -> int:
    """Run training, restart from last.pt after a crash (CLAUDE.md §5B.6)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.json").write_text(json.dumps(cmd, indent=1), encoding="utf-8")
    monitor = Monitor(run_dir)
    monitor.start()
    restarts, code = 0, 1
    try:
        while True:
            code = run(cmd, run_dir / "train.log")
            done = last_metrics(run_dir).get("step", 0) >= steps
            if done or (run_dir / "STOP").exists():
                break
            if code == 0:   # clean exit before the end (time cap) - continue
                continue
            restarts += 1
            if restarts > max_restarts:
                print(f"giving up after {max_restarts} restarts", flush=True)
                break
            wait = min(300, 15 * restarts)
            print(f"training exited with {code}; restart {restarts}/{max_restarts} from last.pt in {wait} s", flush=True)
            time.sleep(wait)
    finally:
        monitor.stop.set()
        monitor.keep_checkpoints()
        summary = {"exit_code": code, "restarts": restarts, "peak": monitor.peak, "last": last_metrics(run_dir)}
        (run_dir / "supervisor.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"supervisor": summary["peak"], "restarts": restarts, "exit_code": code}), flush=True)
    return code


def cmd_bench(args) -> int:
    results = []
    for bf in args.batch_frames:
        out = RUNS / f"bench-bf{bf}"
        if out.exists():
            shutil.rmtree(out)
        # GAN on from step 0: the adversarial phase is the memory worst case.
        cmd = train_cmd("stage1", out, args.steps, bf, 1, args.max_batch, INIT,
                        extra=["--save-every", str(args.steps)])
        cmd[cmd.index("--gan-start") + 1] = "0"
        t0 = time.time()
        code = supervise(out, cmd, args.steps, max_restarts=0)
        wall = time.time() - t0
        recs = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()] if (out / "metrics.jsonl").exists() else []
        timed = [r for r in recs if r["step"] > 10 and "validation_predicted_mel" not in r]  # skip warm-up and save steps
        sup = json.loads((out / "supervisor.json").read_text())
        res = {"batch_frames": bf, "max_batch": args.max_batch, "exit_code": code, "wall_s": round(wall, 1),
               "s_per_step": round(sum(1 / r["steps_per_second"] for r in timed) / len(timed), 3) if timed else None,
               "frames_per_step": round(sum(r["frames"] for r in timed) / max(1, sum(10 for _ in timed)), 0) if timed else None,
               "cuda_peak_gb": round(max((r.get("cuda_peak_gb", 0) for r in recs), default=0), 2),
               "cuda_reserved_gb": round(max((r.get("cuda_reserved_gb", 0) for r in recs), default=0), 2),
               "nvidia_smi_peak_gb": sup["peak"]["gpu_mem_gb"], "rss_peak_gb": round(max((r.get("rss_peak_gb", 0) for r in recs), default=0), 2),
               "ram_used_peak_gb": sup["peak"]["ram_used_gb"], "gpu_temp_peak_c": sup["peak"]["gpu_temp_c"]}
        results.append(res)
        print(json.dumps(res), flush=True)
    ok = [r for r in results if r["exit_code"] == 0 and r["s_per_step"] and r["nvidia_smi_peak_gb"] <= VRAM_LIMIT_GB]
    choice = max(ok, key=lambda r: r["batch_frames"]) if ok else None
    if choice:
        accum = max(1, round(EFFECTIVE_FRAMES / choice["batch_frames"]))
        choice = {**choice, "accum": accum, "s_per_optimizer_step": round(choice["s_per_step"] * accum, 3)}
        for stage in ("stage1", "stage2"):
            choice[f"{stage}_hours"] = round(STAGES[stage]["steps"] * choice["s_per_optimizer_step"] / 3600, 2)
    (RUNS / "bench.json").write_text(json.dumps({"results": results, "choice": choice}, indent=2), encoding="utf-8")
    print(json.dumps({"choice": choice}, indent=2))
    return 0 if choice else 1


def _bench_choice() -> dict:
    data = json.loads((RUNS / "bench.json").read_text())
    if not data.get("choice"):
        raise SystemExit("no benchmark choice; run `bench` first")
    return data["choice"]


def cmd_train(args) -> int:
    stage = args.cmd
    s = STAGES[stage]
    choice = _bench_choice()
    steps = args.steps or s["steps"]
    out = RUNS / stage
    init = INIT if s["init"] == "apptor" else RUNS / "stage1" / "last.pt"
    if s["init"] == "stage1" and not init.exists():
        raise SystemExit("stage2 needs runs/stage1/last.pt")
    # Upstream --steps is the absolute total and a branch keeps the parent's step counter,
    # so stage2 trains from the stage1 step up to stage1 step + its own steps.
    if s["init"] != "apptor":
        import torch
        steps += int(torch.load(init, map_location="cpu", weights_only=True)["step"])
    max_batch = args.max_batch or choice.get("max_batch", 16)
    cmd = train_cmd(stage, out, steps, choice["batch_frames"], choice["accum"], max_batch, init)
    return supervise(out, cmd, steps)


# ---------------------------------------------------------------------------
# Evaluation: samples to listen to + faster-whisper WER (test split and hard cases)
# ---------------------------------------------------------------------------
def _presets() -> list[str]:
    tree = ast.parse((ROOT / "backend" / "main.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PRESETS":
            return ast.literal_eval(node.value)
    return []


def cmd_eval(args) -> int:
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, str(ROOT / "third_party"))
    sys.path.insert(0, str(ROOT))
    from backend.phonemizer_worker import normalize_de
    from tiny_voca.infer import load_model, speak_text
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("synth", ROOT / "scripts" / "02_synthesize_data.py")
    synth = module_from_spec(spec)
    spec.loader.exec_module(synth)   # reuse the Session 2 WER (normalizer-aware) and Whisper settings
    asr = synth.load_whisper(args.threads)

    test = [json.loads(l) for l in (PROCESSED / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hard = list(csv.DictReader(open(ROOT / "data" / "raw" / "hard_cases.csv", encoding="utf-8")))[: args.hard]
    items = ([("test", r["id"], r["text"], r["voice_id"]) for r in test]
             + [("hard", h["id"], h["text"], ("F2", "M2")[i % 2]) for i, h in enumerate(hard)])
    presets = [normalize_de(p) for p in _presets()]

    run_dir = RUNS / args.run if args.run != "apptor" else RUNS / "apptor-baseline"
    ckpts = sorted((run_dir / "ckpt").glob("inference-*.pt")) if args.run != "apptor" else [INIT.with_name("apptor_de_rebuilt_infer.pt")]
    if args.run == "apptor":
        _write_apptor_inference(ckpts[0])
    if args.last:
        ckpts = ckpts[-args.last:]
    results_path = run_dir / "eval.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for ck in ckpts:
        if ck.name in results and not args.force:
            continue
        model = load_model(ck, device="cpu")
        torch.set_num_threads(args.threads)
        sample_dir = run_dir / "samples" / ck.stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(presets):
            for voice in ("F2", "M2"):   # the male voice introduces itself as Jonas (backend AGENT_NAMES)
                wave, _ = speak_text(model, text.replace("Lena", "Jonas") if voice == "M2" else text, voice)
                sf.write(sample_dir / f"preset{i + 1}_{voice}.wav", wave.numpy(), 24000, subtype="PCM_16")
        scores = {"test": [], "hard": []}
        for group, rid, text, voice in items:
            wave, _ = speak_text(model, text, voice)
            w = wave.numpy().astype(np.float32)
            hyp = synth.transcribe(asr, w)
            scores[group].append(synth.wer(text, hyp))
            if group == "hard" and len(scores[group]) <= 4:
                sf.write(sample_dir / f"{rid}_{voice}.wav", w, 24000, subtype="PCM_16")
        res = {k: round(float(np.mean(v)) * 100, 2) for k, v in scores.items()}
        res["hard_over_10"] = int(sum(x > 0.10 for x in scores["hard"]))
        res["step"] = int(torch.load(ck, map_location="cpu", weights_only=True)["step"])
        results[ck.name] = res
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{ck.name}: test WER {res['test']}%, hard WER {res['hard']}% ({res['hard_over_10']} over 10%)", flush=True)
    if results:
        best = min(results.items(), key=lambda kv: (kv[1]["test"] + kv[1]["hard"], -kv[1]["step"]))
        print(json.dumps({"best": best[0], **best[1]}))
    return 0


def _write_apptor_inference(path: Path) -> None:
    """The released apptor weights in tiny-voca's inference.pt format (baseline for eval)."""
    if path.exists():
        return
    import torch
    sys.path.insert(0, str(ROOT / "third_party"))
    from tiny_voca.config import CHECKPOINT_FORMAT
    from tiny_voca.text import frontend_fingerprint, frontend_identity
    init = torch.load(INIT, map_location="cpu", weights_only=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": CHECKPOINT_FORMAT, "config": init["config"], "step": 0,
                "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()}, "annotation": None,
                "model": {k[len("model."):]: v for k, v in init["system"].items()}}, path)


def cmd_status(args) -> int:
    run_dir = RUNS / args.run
    print(json.dumps(last_metrics(run_dir), indent=1))
    mon = run_dir / "monitor.jsonl"
    if mon.exists():
        print(mon.read_text().splitlines()[-1])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--limit", type=int, help="time prepare on the first N train rows only")
    sub.add_parser("aligner")
    p = sub.add_parser("annotate")
    p.add_argument("--limit", type=int)
    p = sub.add_parser("bench")
    p.add_argument("--batch-frames", type=int, nargs="+", default=[2000, 3000, 4000])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--max-batch", type=int, default=16)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument("--steps", type=int)
        p.add_argument("--max-batch", type=int, help="default: the benchmark's choice")
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True, help="overfit | stage1 | stage2 | apptor")
    p.add_argument("--hard", type=int, default=100, help="number of hard cases")
    p.add_argument("--last", type=int, help="only the last N checkpoints")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--run", required=True)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    handlers = {"prepare": cmd_prepare, "aligner": cmd_aligner, "annotate": cmd_annotate, "bench": cmd_bench,
                "eval": cmd_eval, "status": cmd_status, **{s: cmd_train for s in STAGES}}
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
