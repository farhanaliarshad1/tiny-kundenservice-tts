"""Session 3: rebuild a tiny-voca PyTorch checkpoint from the released apptor German ONNX model.

apptor/apptor-tiny-tts publishes only ONNX weights (Apache-2.0), so tiny-voca's `--init-from`
has no checkpoint to start from. The ONNX graph was exported from tiny-voca's `Exportable`
wrapper, and its 184 initializers map one-to-one onto `TinyVoca.state_dict()` (4,535,563
parameters with the German 67-symbol inventory):
  * `model.<key>` initializers -> `<key>`
  * anonymous `onnx::MatMul_*` initializers -> `<module>.weight`, transposed; the module path
    comes from the consuming node's name (`/model/encoder/blocks.0/attention/qkv/MatMul`,
    `/harmonic/MatMul` -> `vocoder.harmonic`).

Check (`--verify`): the rebuilt model must give identical `durations` and sample counts to ONNX
Runtime, and its audio must differ from ONNX no more than ONNX differs from itself between two
runs. The model draws random noise for the excitation, so audio is never bit-identical.

Run in an environment with torch + onnx + onnxruntime (e.g. .venv-teacher or the WSL venv):
  python scripts/03a_rebuild_apptor_checkpoint.py --verify
Outputs (git-ignored; Apache-2.0 weights by apptor):
  models/tiny_kundenservice/apptor_de_rebuilt.pt       plain state_dict + metadata
  models/tiny_kundenservice/apptor_de_init.pt          tiny-voca format-4 snapshot for `train --init-from ... --new-data`
    step 0 (fresh LR/teacher/GAN schedules), no critics (they are created fresh), system = {"model.*"}

Uses the vendored, German-patched tiny-voca in third_party/ (67-symbol inventory built in).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"
ONNX_PATH = UPSTREAM / "apptor-tiny-tts" / "apptor-tiny-tts-de.onnx"
CONFIG_PATH = ONNX_PATH.with_suffix(".json")
OUT = ROOT / "models" / "tiny_kundenservice" / "apptor_de_rebuilt.pt"
TINY_VOCA_SRC = ROOT / "third_party"
INIT_OUT = OUT.with_name("apptor_de_init.pt")


def german_tiny_voca(symbols: list[str]):
    """The vendored tiny-voca with apptor's German front end; refuses a different inventory."""
    sys.path.insert(0, str(TINY_VOCA_SRC))
    import tiny_voca.text as text
    from tiny_voca.config import Config
    from tiny_voca.model import TinyVoca
    if tuple(symbols) != tuple(text.SYMBOLS):
        raise SystemExit("apptor-tiny-tts-de.json symbols differ from third_party/tiny_voca/text.py")
    return Config, TinyVoca


def rebuild():
    import onnx
    import torch
    from onnx import numpy_helper

    meta = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    Config, TinyVoca = german_tiny_voca(meta["symbols"])
    cfg = Config(vocab_size=len(meta["symbols"]), speakers=tuple(meta["voices"]),
                 sample_rate=meta["sample_rate"], hop=meta["hop"],
                 max_tokens=meta["max_tokens"], max_frames=meta["max_frames"])
    model = TinyVoca(cfg).eval()
    target = model.state_dict()

    graph = onnx.load(str(ONNX_PATH)).graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    weights = {k[6:]: v for k, v in inits.items() if k.startswith("model.") and k[6:] in target}
    for node in graph.node:
        for name in node.input:
            if name not in inits or name.startswith("model."):
                continue
            path = node.name.strip("/").split("/")[:-1]
            if path and path[0] == "model":
                path = path[1:]
            key = ".".join(path) + ".weight"
            if key not in target:
                key = "vocoder." + key  # the wrapper calls the vocoder's layers directly
            if key in target and key not in weights:
                a = inits[name]
                want = tuple(target[key].shape)
                if node.op_type == "MatMul" and a.T.shape == want:
                    weights[key] = a.T
                elif a.shape == want:
                    weights[key] = a
    missing = [k for k in target if k not in weights]
    if missing:
        raise SystemExit(f"unmapped parameters: {missing}")
    state = {k: torch.from_numpy(np.array(v)).to(target[k].dtype) for k, v in weights.items()}
    model.load_state_dict(state, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"rebuilt {len(state)} tensors, {n_params:,} parameters (strict load OK)")
    return model, cfg, meta


def verify(model, meta) -> bool:
    import onnxruntime as ort
    import torch
    sys.path.insert(0, str(ROOT))
    from tiny_voca import g2p_de
    from backend.phonemizer_worker import normalize_de
    from tiny_voca.export import Exportable

    def logspec(a):
        x = torch.from_numpy(np.asarray(a)).float()
        s = torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
        return torch.log(s[:200] + 1e-4).flatten().numpy()

    wrapper = Exportable(model, optimized=False).eval()
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    texts = ["Guten Tag, hier ist der Kundenservice, wie kann ich Ihnen helfen?",
             "Ihre Bestellnummer lautet 4821-337, die Rückerstattung über 14,90 € ist veranlasst.",
             "Es tut mir wirklich leid, dass die Lieferung so lange gedauert hat."]
    ok = True
    for text in texts:
        p = g2p_de.phonemize(normalize_de(text))
        for v in range(len(meta["voices"])):
            feeds = {"tokens": np.array([p.ids], np.int64), "stress": np.array([p.stress], np.int64),
                     "voice": np.array([v], np.int64), "speed": np.array([1.0], np.float32),
                     "pitch_shift": np.array([0.0], np.float32), "pitch_range": np.array([1.0], np.float32)}
            with torch.no_grad():
                a_t, d_t = wrapper(*(torch.from_numpy(feeds[k]) for k in
                                     ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")))
            a_o, d_o = sess.run(None, feeds)
            a_o2 = sess.run(None, feeds)[0]
            same_dur = bool((d_t.numpy() == d_o).all()) and a_t.shape[1] == a_o.shape[1]
            c_rebuilt = float(np.corrcoef(logspec(a_t[0]), logspec(a_o[0]))[0, 1])
            c_onnx = float(np.corrcoef(logspec(a_o2[0]), logspec(a_o[0]))[0, 1])
            good = same_dur and c_rebuilt >= c_onnx - 0.02
            ok &= good
            print(f"{meta['voices'][v]} {len(p.ids):3d} tokens: durations equal {same_dur}, "
                  f"log-spec corr rebuilt-vs-onnx {c_rebuilt:.4f} | onnx-vs-onnx {c_onnx:.4f} "
                  f"-> {'OK' if good else 'FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="compare against ONNX Runtime before saving")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--init-out", default=str(INIT_OUT), help="tiny-voca --init-from snapshot (step 0)")
    args = ap.parse_args()
    import torch
    model, cfg, meta = rebuild()
    if args.verify and not verify(model, meta):
        print("verification FAILED; checkpoint not written")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "symbols": meta["symbols"],
                "voices": meta["voices"], "step": meta.get("step"),
                "frontend_fingerprint": meta.get("frontend_fingerprint"),
                "source": f"rebuilt from {ONNX_PATH.name} (apptor, Apache-2.0)"}, out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    # tiny-voca train --init-from snapshot (train.py compatible() with --new-data, load_compatible()).
    from tiny_voca.config import CHECKPOINT_FORMAT
    from tiny_voca.text import frontend_fingerprint
    from tiny_voca.train import TrainingSystem
    fingerprint = frontend_fingerprint()
    if fingerprint != meta.get("frontend_fingerprint"):
        raise SystemExit(f"front-end fingerprint {fingerprint} differs from apptor's {meta.get('frontend_fingerprint')}")
    system = TrainingSystem(cfg)
    report = system.load_state_dict({f"model.{k}": v for k, v in model.state_dict().items()}, strict=False)
    if report.unexpected_keys or any(not k.startswith("mel_head.") for k in report.missing_keys):
        raise SystemExit(f"TrainingSystem mismatch: {report}")
    init = {"format_version": CHECKPOINT_FORMAT, "config": cfg.to_dict(), "frontend": fingerprint, "annotation": None,
            "step": 0, "datasets": [], "recipe": {"gan_start": 1, "source": "apptor-tiny-tts-de.onnx",
                                                  "source_step": meta.get("step")},
            "system": {f"model.{k}": v for k, v in model.state_dict().items()}}
    init_out = Path(args.init_out)
    torch.save(init, init_out)
    print(f"wrote {init_out} ({init_out.stat().st_size / 1e6:.1f} MB): format {CHECKPOINT_FORMAT}, step 0, "
          f"{len(init['system'])} model tensors; mel_head and critics start fresh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
