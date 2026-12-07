"""Session 5: fine-tune the Vocos post-filter on our two voices (runs in WSL2 Ubuntu, ~/.venv-wsl).

Why: apptor's Vocos (apptor-tiny-tts-vocos-de.pt, MIT) was fine-tuned on apptor's own voices
(README: "input is tiny-voca's own teacher-forced waveform, target the recording"). Our male
voice (M2 slot, our Qwen3-TTS teacher) stays buzzy through it. This repeats apptor's recipe on
our data, starting from apptor's filter.

Reused, not re-implemented:
  * generator, discriminators and losses from the official Vocos repo (gemelo-ai/vocos, MIT,
    cloned to upstream/vocos): MelSpectrogramFeatures + VocosBackbone + ISTFTHead
    (charactr/vocos-mel-24khz layout, padding "center", verified against apptor's ONNX),
    MultiPeriodDiscriminator, MultiResolutionDiscriminator, Generator/Discriminator/
    FeatureMatching losses and MelSpecReconstructionLoss, with the loss weights and AdamW
    betas of vocos/experiment.py and configs/vocos.yaml (mel 45, MRD 0.1, betas 0.8/0.9);
  * the teacher-forced waveform from tiny-voca's training objective (recorded durations,
    pitch, voicing and energy; zero phase as in its validation);
  * the Session 3 supervisor (auto-restart from last.pt, GPU/RAM monitor, STOP file).

  pairs    stage-2 model teacher-forced waveform (input) + recording (target) for every train and
           validation clip -> ~/tks/vocos_pairs/<split>/<id>.npy (int16, shape [2, samples])
  bench    a short run per batch size: VRAM, RAM and seconds per step (GAN on)
  train    supervised fine-tune with checkpoints every 500 steps and automatic resume
  sample   render the A-E listening clips with a checkpoint (WAVs for the Windows page)
  eq       static per-voice output EQ: the filter's tonal balance matched back to the raw voice
  export   ONNX with the interface of apptor-vocos-de.int8.onnx (audio + STFT kernels), int8,
           optionally with the `eq` curve built into the graph

Usage (WSL):  ~/.venv-wsl/bin/python scripts/05_vocos_finetune.py pairs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("TKS_WORK", Path.home() / "tks"))
PAIRS = WORK / "vocos_pairs"
RUNS = WORK / "runs"
ANNOTATIONS = WORK / "annotations"
APPTOR = ROOT / "upstream" / "apptor-tiny-tts"
VOCOS_INIT = APPTOR / "apptor-tiny-tts-vocos-de.pt"
STAGE2 = RUNS / "stage2" / "ckpt" / "inference-00012000.pt"
SR, HOP, N_FFT = 24000, 256, 1024

sys.path.insert(0, str(ROOT / "upstream" / "vocos"))
sys.path.insert(0, str(ROOT / "third_party"))


def _s03():
    spec = spec_from_file_location("s03", ROOT / "scripts" / "03_train_student.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_generator():
    import torch
    from vocos.feature_extractors import MelSpectrogramFeatures
    from vocos.heads import ISTFTHead
    from vocos.models import VocosBackbone

    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_extractor = MelSpectrogramFeatures(SR, N_FFT, HOP, 100, padding="center")
            self.backbone = VocosBackbone(input_channels=100, dim=512, intermediate_dim=1536, num_layers=8)
            self.head = ISTFTHead(dim=512, n_fft=N_FFT, hop_length=HOP, padding="center")

        def forward(self, audio):
            return self.head(self.backbone(self.feature_extractor(audio)))

    return Generator()


# ---------------------------------------------------------------------------
# Training pairs
# ---------------------------------------------------------------------------
def cmd_pairs(args) -> int:
    import numpy as np
    import torch
    from tiny_voca.data import AnnotatedDataset, collate
    from tiny_voca.infer import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(STAGE2, device=device)
    c = model.config
    stats = {}
    for split, manifest in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        out = PAIRS / split
        out.mkdir(parents=True, exist_ok=True)
        # voiced_vowels=True is train.py's default (--recorded-voicing off), i.e. the
        # prosody the model was trained to be conditioned on.
        ds = AnnotatedDataset(ANNOTATIONS / manifest, c, cache=False, voiced_vowels=True)
        done = made = 0
        corr = []
        t0 = time.perf_counter()
        for i in range(len(ds)):
            row = ds.rows[i]
            path = out / f"{row['id']}.npy"
            if path.exists():
                done += 1
                continue
            b = collate([ds[i]], device)
            with torch.no_grad():
                hidden, token_mask = model.encode(b["tokens"], b["stress"], b["token_lengths"], b["speakers"])
                frames, frame_mask, lengths = model.expand(hidden, b["durations"], token_mask, b["speakers"])
                prosody_hidden, _ = model.predict_prosody(frames, frame_mask)
                target = b["prosody"]
                acoustic = model.decode(prosody_hidden, target.to(prosody_hidden.dtype), frame_mask)
                wave = model.vocoder(acoustic, model.frequency(target[..., 0]), lengths, phase=None)
            x = wave[0].float().cpu().numpy()
            y = b["wave"][0].float().cpu().numpy()
            n = min(len(x), len(y))
            if made < 50:
                corr.append(float(np.corrcoef(np.abs(x[:n]), np.abs(y[:n]))[0, 1]))
            pair = np.stack([x[:n], y[:n]])
            np.save(path, (np.clip(pair, -1, 1) * 32767).astype(np.int16))
            made += 1
            if made % 500 == 0:
                print(f"  {split}: {made + done}/{len(ds)} ({time.perf_counter() - t0:.0f} s)", flush=True)
        stats[split] = {"clips": len(ds), "new": made, "cached": done,
                        "envelope_corr_first50": round(float(np.mean(corr)), 3) if corr else None}
        print(f"{split}: {stats[split]}", flush=True)
    (PAIRS / "pairs.json").write_text(json.dumps({"checkpoint": str(STAGE2), **stats}, indent=1))
    return 0


class PairCrops:
    """Random aligned crops (input, target) streamed from the .npy pairs (memory-mapped)."""

    def __init__(self, split: str, samples: int, seed: int):
        import numpy as np
        self.np = np
        self.files = sorted((PAIRS / split).glob("*.npy"))
        if not self.files:
            raise SystemExit(f"no pairs in {PAIRS / split}; run `pairs` first")
        self.samples = samples
        self.rng = random.Random(seed)

    def batch(self, size: int):
        import torch
        np = self.np
        xs, ys = [], []
        for _ in range(size):
            a = np.load(self.rng.choice(self.files), mmap_mode="r")
            n = a.shape[1]
            if n > self.samples:
                s = self.rng.randrange(0, n - self.samples)
                a = a[:, s:s + self.samples]
            else:
                a = np.pad(a, ((0, 0), (0, self.samples - n)))
            a = np.asarray(a, dtype=np.float32) / 32768.0
            xs.append(a[0])
            ys.append(a[1])
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


# ---------------------------------------------------------------------------
# Training (worker process; run by the supervisor)
# ---------------------------------------------------------------------------
def cmd_worker(args) -> int:
    import numpy as np
    import torch
    from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
    from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    gen = build_generator().to(dev)
    mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
    d_loss_fn, g_loss_fn, fm_loss_fn = DiscriminatorLoss(), GeneratorLoss(), FeatureMatchingLoss()
    mel_loss_fn = MelSpecReconstructionLoss(sample_rate=SR).to(dev)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.9))
    data = PairCrops("train", args.samples, args.seed)

    step = 0
    last = out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=dev, weights_only=False)
        gen.load_state_dict(st["gen"]); mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        step = st["step"]
        data.rng.setstate(st["data_rng"])
        torch.set_rng_state(st["torch_rng"].cpu())   # map_location moved it to the GPU
        print(f"resumed from step {step}", flush=True)
    else:
        gen.load_state_dict(torch.load(VOCOS_INIT, map_location=dev, weights_only=True), strict=True)
        print(f"initialized from {VOCOS_INIT.name}", flush=True)

    # Fixed validation clips (full length): mel L1 against the recording, and the raw input's L1 as reference.
    val_files = sorted((PAIRS / "validation").glob("*.npy"))[:: max(1, len(sorted((PAIRS / "validation").glob("*.npy"))) // 32)][:32]

    def lr_at(s):  # warmup, then cosine to 10 % (configs/vocos.yaml uses a cosine schedule)
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def validate():
        gen.eval()
        tot, tot_in = 0.0, 0.0
        with torch.no_grad():
            for f in val_files:
                a = torch.from_numpy(np.load(f).astype(np.float32) / 32768.0).to(dev)
                x, y = a[0:1], a[1:2]
                yh = gen(x)[..., : y.shape[-1]]
                n = min(yh.shape[-1], y.shape[-1])
                tot += float(mel_loss_fn(yh[..., :n], y[..., :n]))
                tot_in += float(mel_loss_fn(x[..., :n], y[..., :n]))
        gen.train()
        return tot / len(val_files), tot_in / len(val_files)

    def save(final=False):
        st = {"gen": gen.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "opt_g": opt_g.state_dict(),
              "opt_d": opt_d.state_dict(), "step": step, "data_rng": data.rng.getstate(), "torch_rng": torch.get_rng_state()}
        tmp = out / "last.pt.tmp"
        torch.save(st, tmp)
        os.replace(tmp, last)
        (out / "ckpt").mkdir(exist_ok=True)
        torch.save(gen.state_dict(), out / "ckpt" / f"vocos-{step:06d}.pt")

    if step == 0:
        v, v_in = validate()
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": 0, "val_mel": v, "val_mel_input": v_in}) + "\n")
        print(f"step 0: val mel L1 {v:.4f} (raw input {v_in:.4f})", flush=True)

    t0, t_log = time.perf_counter(), time.perf_counter()
    acc: dict[str, float] = {}
    torch.cuda.reset_peak_memory_stats()
    while step < args.steps:
        if (out / "STOP").exists():
            print("STOP file found", flush=True)
            save()
            return 0
        for g in opt_g.param_groups + opt_d.param_groups:
            g["lr"] = lr_at(step)
        x, y = (t.to(dev, non_blocking=True) for t in data.batch(args.batch))
        adv = step >= args.disc_warmup  # discriminators learn first; generator gets mel loss only meanwhile
        # discriminator step (vocos/experiment.py, optimizer_idx 0)
        with torch.no_grad():
            yh = gen(x)[..., : y.shape[-1]]
        r_mp, g_mp, _, _ = mpd(y=y, y_hat=yh)
        r_mr, g_mr, _, _ = mrd(y=y, y_hat=yh)
        l_mp, l_mp_r, _ = d_loss_fn(disc_real_outputs=r_mp, disc_generated_outputs=g_mp)
        l_mr, l_mr_r, _ = d_loss_fn(disc_real_outputs=r_mr, disc_generated_outputs=g_mr)
        loss_d = l_mp / len(l_mp_r) + args.mrd_coeff * l_mr / len(l_mr_r)
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        # generator step (optimizer_idx 1)
        yh = gen(x)[..., : y.shape[-1]]
        mel = mel_loss_fn(yh, y)
        loss_g = args.mel_coeff * mel
        if adv:
            _, g_mp, f_r_mp, f_g_mp = mpd(y=y, y_hat=yh)
            _, g_mr, f_r_mr, f_g_mr = mrd(y=y, y_hat=yh)
            lg_mp, ll_mp = g_loss_fn(disc_outputs=g_mp)
            lg_mr, ll_mr = g_loss_fn(disc_outputs=g_mr)
            fm_mp = fm_loss_fn(fmap_r=f_r_mp, fmap_g=f_g_mp) / len(f_r_mp)
            fm_mr = fm_loss_fn(fmap_r=f_r_mr, fmap_g=f_g_mr) / len(f_r_mr)
            loss_g = loss_g + lg_mp / len(ll_mp) + args.mrd_coeff * lg_mr / len(ll_mr) + fm_mp + args.mrd_coeff * fm_mr
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(gen.parameters(), 1000.0))
        opt_g.step()
        step += 1
        for k, v in (("loss_d", loss_d), ("loss_g", loss_g), ("mel", mel)):
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["grad_norm"] = acc.get("grad_norm", 0.0) + gn
        acc["n"] = acc.get("n", 0) + 1
        if step % args.log_every == 0 or step == args.steps:
            n = acc.pop("n")
            dt = time.perf_counter() - t_log
            t_log = time.perf_counter()
            rec = {"step": step, **{k: v / n for k, v in acc.items()}, "adv": adv, "lr": lr_at(step),
                   "s_per_step": dt / n, "cuda_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "rss_gb": _rss_gb()}
            acc = {}
            if step % args.save_every == 0 or step == args.steps:
                v, v_in = validate()
                rec.update(val_mel=v, val_mel_input=v_in)
                save()
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    return 0


def _rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def worker_cmd(out: Path, a) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), "worker", "--output", str(out), "--steps", str(a.steps),
            "--batch", str(a.batch), "--samples", str(a.samples), "--lr", str(a.lr), "--warmup", str(a.warmup),
            "--disc-warmup", str(a.disc_warmup), "--save-every", str(a.save_every), "--log-every", str(a.log_every)]


def cmd_bench(args) -> int:
    s03 = _s03()
    res = {}
    for b in args.batches:
        out = RUNS / f"vocos-bench-b{b}"
        if out.exists():
            import shutil
            shutil.rmtree(out)
        a = argparse.Namespace(steps=args.steps, batch=b, samples=args.samples, lr=1e-4, warmup=10, disc_warmup=0,
                               save_every=args.steps, log_every=10)
        code = s03.supervise(out, worker_cmd(out, a), args.steps, max_restarts=0)
        lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()] if (out / "metrics.jsonl").exists() else []
        tail = [l for l in lines if "s_per_step" in l][-3:]
        sup = json.loads((out / "supervisor.json").read_text()) if (out / "supervisor.json").exists() else {}
        res[b] = {"exit": code, "s_per_step": round(sum(l["s_per_step"] for l in tail) / len(tail), 3) if tail else None,
                  "cuda_peak_gb": max((l["cuda_peak_gb"] for l in lines if "cuda_peak_gb" in l), default=None),
                  "nvidia_smi_peak_gb": sup.get("peak", {}).get("gpu_mem_gb"), "rss_gb": max((l.get("rss_gb", 0) for l in lines), default=None)}
        print(f"batch {b}: {res[b]}", flush=True)
    (RUNS / "vocos-bench.json").write_text(json.dumps(res, indent=1))
    return 0


def cmd_train(args) -> int:
    s03 = _s03()
    out = RUNS / args.run
    return s03.supervise(out, worker_cmd(out, args), args.steps)


# ---------------------------------------------------------------------------
# Listening clips and export
# ---------------------------------------------------------------------------
def _load_gen(path: Path | None):
    import torch
    g = build_generator()
    g.load_state_dict(torch.load(path or VOCOS_INIT, map_location="cpu", weights_only=True), strict=True)
    return g.eval()


def cmd_sample(args) -> int:
    """Apply a checkpoint to the raw (Vocos-off) clips of the A-E page; writes <voice>_ours_newvocos.wav."""
    import numpy as np
    import soundfile as sf
    import torch
    g = _load_gen(Path(args.checkpoint))
    d = ROOT / "data" / "eval_samples" / "vocos_check"
    for v in ("male", "female"):
        x, sr = sf.read(d / f"{v}_ours_raw.wav", dtype="float32")
        with torch.no_grad():
            y = g(torch.from_numpy(x)[None])[0, : len(x)].numpy()
        y = y * (0.95 / max(1e-6, float(np.abs(y).max()))) if np.abs(y).max() > 0.95 else y
        sf.write(d / f"{v}_ours_newvocos.wav", y, sr, subtype="PCM_16")
        print("wrote", d / f"{v}_ours_newvocos.wav")
    return 0


def cmd_eq(args) -> int:
    """Static output EQ for one voice: the filter's long-term spectrum matched back to the raw model output.

    Listening test (2026-12-07): the fine-tuned filter sounded louder and harsher than the raw male voice;
    the clip-level match "M" (filtered, tonal balance and level of the raw input) was preferred. This makes
    that match voice-wide: gain[f] = LTAS(raw input) / LTAS(filtered) over the voice's validation clips,
    smoothed over 1/3 octave and limited to +-12 dB. Applied to the magnitude in the ONNX graph (`export --eq`).
    """
    import numpy as np
    import torch
    g = _load_gen(Path(args.checkpoint))
    files = sorted((PAIRS / "validation").glob(f"*_{args.voice}.npy"))[: args.clips]
    if not files:
        raise SystemExit(f"no validation pairs for voice {args.voice}")
    win = np.hanning(N_FFT + 1)[:-1]

    def ltas(x):
        fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, N_FFT // 2), N_FFT)[::HOP] * win
        p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        e = p.sum(1)
        return p[e > e.max() * 1e-3].sum(0)

    raw = filt = 0.0
    for f in files:
        x = np.load(f)[0].astype(np.float32) / 32768.0
        with torch.no_grad():
            y = g(torch.from_numpy(x)[None])[0, : len(x)].numpy()
        raw = raw + ltas(x)
        filt = filt + ltas(y)
    ratio = 10 * np.log10(raw / filt)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    smooth = np.array([ratio[(freqs >= fr / 2 ** (1 / 6)) & (freqs <= fr * 2 ** (1 / 6))].mean() if fr > 0 else ratio[0]
                       for fr in freqs])
    gain_db = np.clip(smooth, -12, 12)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, (10 ** (gain_db / 20)).astype(np.float32))
    bands = [(0, 500), (500, 2000), (2000, 4000), (4000, 8000), (8000, 12000)]
    summary = {f"{a}-{b} Hz": round(float(gain_db[(freqs >= a) & (freqs < b)].mean()), 2) for a, b in bands}
    print(json.dumps({"voice": args.voice, "clips": len(files), "checkpoint": args.checkpoint,
                      "gain_db_by_band": summary}, indent=1))
    return 0


def cmd_export(args) -> int:
    """ONNX with apptor's interface: audio [1, samples] + STFT kernels (a_real, a_imag, synth) -> output.

    Same math as the PyTorch generator: center-padded magnitude STFT -> mel filterbank -> log
    (safe_log clip 1e-7) -> backbone -> head (exp magnitude clipped at 1e2, phase) -> inverse STFT by
    overlap-add of the synthesis kernel, divided by the squared-window envelope, center-cropped.
    """
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    sys.path.insert(0, str(APPTOR))
    import speak  # vocos_kernels(): the fixed kernels apptor passes in

    g = _load_gen(Path(args.checkpoint) if args.checkpoint else None)
    fb = g.feature_extractor.mel_spec.mel_scale.fb.detach()          # [513, 100]
    window = torch.hann_window(N_FFT, periodic=True)
    win_sq = window.square()[None, None, :]                           # [1, 1, n_fft] overlap-add kernel
    eq = (torch.from_numpy(np.load(args.eq)).float() if args.eq
          else torch.ones(N_FFT // 2 + 1))[None, :, None]               # [1, 513, 1] static output EQ

    class OnnxVocos(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.out = g.backbone, g.head.out
            self.register_buffer("fb", fb)
            self.register_buffer("win_sq", win_sq)
            self.register_buffer("eq", eq)

        def forward(self, audio, a_real, a_imag, synth):
            pad = N_FFT // 2
            x = torch.nn.functional.pad(audio[:, None], (pad, pad), mode="reflect")
            re = torch.nn.functional.conv1d(x, a_real, stride=HOP)
            im = torch.nn.functional.conv1d(x, a_imag, stride=HOP)
            mag = torch.sqrt(re * re + im * im)                         # [1, 513, frames]
            mel = torch.matmul(mag.transpose(1, 2), self.fb).transpose(1, 2)
            feats = torch.log(torch.clamp(mel, min=1e-7))
            h = self.out(self.backbone(feats)).transpose(1, 2)          # [1, 1026, frames]
            m, p = h[:, : N_FFT // 2 + 1], h[:, N_FFT // 2 + 1:]
            m = torch.clamp(torch.exp(m), max=1e2) * self.eq
            spec = torch.cat((m * torch.cos(p), m * torch.sin(p)), dim=1)
            y = torch.nn.functional.conv_transpose1d(spec, synth, stride=HOP)[:, 0]   # overlap-added frames
            ones = torch.ones_like(spec[:, :1])                          # [1, 1, frames]
            env = torch.nn.functional.conv_transpose1d(ones, self.win_sq, stride=HOP)[:, 0]
            y = y / torch.clamp(env, min=1e-11)
            return y[:, pad: -pad]

    w = OnnxVocos().eval()
    k = {n: torch.from_numpy(v) for n, v in speak.vocos_kernels().items()}
    ex = torch.randn(1, 24000) * 0.1
    fp32 = Path(args.output).with_suffix(".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(w, (ex, k["a_real"], k["a_imag"], k["synth"]), str(fp32),
                          input_names=["audio", "a_real", "a_imag", "synth"], output_names=["output"],
                          dynamic_axes={"audio": {1: "samples"}, "output": {1: "out_samples"}}, opset_version=17,
                          do_constant_folding=True, dynamo=False)
    # Like apptor-vocos-de.int8.onnx: int8 only for the 16 ConvNeXt MatMuls (pwconv1/pwconv2); the mel
    # matrix and the magnitude/phase head stay fp32 (quantizing the head scrambles the phase).
    import onnx
    names = [n.name for n in onnx.load(str(fp32)).graph.node if n.op_type == "MatMul" and "/convnext." in n.name]
    if len(names) != 16:
        raise SystemExit(f"expected 16 ConvNeXt MatMuls, found {len(names)}")
    quantize_dynamic(str(fp32), args.output, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     nodes_to_quantize=names)
    # Parity: PyTorch generator vs ONNX fp32 vs ONNX int8 on a real raw clip
    import soundfile as sf
    x, _ = sf.read(ROOT / "data" / "eval_samples" / "vocos_check" / "male_ours_raw.wav", dtype="float32")
    with torch.no_grad():
        ref = g(torch.from_numpy(x)[None])[0].numpy()
    feeds = {"audio": x[None], **speak.vocos_kernels()}
    for name, p in (("fp32", fp32), ("int8", Path(args.output))):
        o = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, feeds)[0][0]
        n = min(len(o), len(ref))
        print(f"{name}: {p.stat().st_size / 1e6:.1f} MB, len onnx={len(o)} torch={len(ref)}, "
              f"corr={np.corrcoef(o[:n], ref[:n])[0, 1]:.5f}, max abs diff={np.abs(o[:n] - ref[:n]).max():.4f}")
    fp32.unlink()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pairs")

    def train_args(p, steps):
        p.add_argument("--steps", type=int, default=steps)
        p.add_argument("--batch", type=int, default=16)
        p.add_argument("--samples", type=int, default=16384)   # configs/vocos.yaml num_samples
        p.add_argument("--lr", type=float, default=1e-4)       # fine-tune: 1/5 of the from-scratch 5e-4
        p.add_argument("--warmup", type=int, default=200)
        p.add_argument("--disc-warmup", type=int, default=1000)
        p.add_argument("--save-every", type=int, default=500)
        p.add_argument("--log-every", type=int, default=50)
        p.add_argument("--mel-coeff", type=float, default=45.0)
        p.add_argument("--mrd-coeff", type=float, default=0.1)
        p.add_argument("--seed", type=int, default=4444)

    p = sub.add_parser("worker")
    p.add_argument("--output", required=True)
    train_args(p, 10000)
    p = sub.add_parser("bench")
    p.add_argument("--batches", type=int, nargs="+", default=[8, 16])
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--samples", type=int, default=16384)
    p = sub.add_parser("train")
    p.add_argument("--run", default="vocos")
    train_args(p, 10000)
    p = sub.add_parser("sample")
    p.add_argument("--checkpoint", required=True)
    p = sub.add_parser("export")
    p.add_argument("--checkpoint", help="generator state dict (default: apptor's, for the parity check)")
    p.add_argument("--output", required=True)
    p.add_argument("--eq", help="static output EQ (.npy, 513 linear gains) from `eq`; omitted = flat")
    p = sub.add_parser("eq")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--voice", default="male")
    p.add_argument("--clips", type=int, default=96)
    p.add_argument("--output", required=True)
    args = ap.parse_args()
    return {"pairs": cmd_pairs, "worker": cmd_worker, "bench": cmd_bench, "train": cmd_train,
            "sample": cmd_sample, "export": cmd_export, "eq": cmd_eq}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
