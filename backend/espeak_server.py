"""Long-lived eSpeak NG phonemizer process (GPL-3.0 boundary, CLAUDE.md §5A.2).

This is the only module that loads eSpeak NG (through Piper's ``espeakbridge``
extension). The FastAPI server never imports it; ``PhonemizerWorker`` in
``phonemizer_worker.py`` starts this script once as a child process and talks to
it over stdin/stdout, one JSON object per line:

    request:  {"id": 1, "text": "...", "voice": "de", "vowel_clusters": [["a", "ɪ"]] | null}
    reply:    {"id": 1, "ok": true, "sentences": [["ɡ", "ˈuː", ...], ...]}
              {"id": 1, "ok": false, "error": "..."}

All JSON is ASCII-escaped, so console code pages on Windows do not matter.
The process exits when stdin closes.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="espeak-ng-data directory")
    args = ap.parse_args()

    # Keep the real stdout for protocol replies only; anything else printed goes to stderr.
    reply_out = sys.stdout
    sys.stdout = sys.stderr

    # Register `piper` as a bare namespace so its __init__ (which imports ONNX Runtime and
    # every voice module, about 13 s on this machine) does not run; only the eSpeak bridge loads.
    import importlib.util
    import types

    spec = importlib.util.find_spec("piper")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("piper-tts is not installed")
    pkg = types.ModuleType("piper")
    pkg.__path__ = list(spec.submodule_search_locations)
    sys.modules["piper"] = pkg

    from piper.phonemize_espeak import EspeakPhonemizer

    espeak = EspeakPhonemizer(args.data_dir)
    reply_out.write(json.dumps({"id": 0, "ok": True, "ready": True}) + "\n")
    reply_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            clusters = req.get("vowel_clusters")
            sentences = espeak.phonemize(
                req.get("voice") or "de",
                req["text"],
                vowel_clusters={tuple(c) for c in clusters} if clusters else None,
            )
            reply = {"id": req_id, "ok": True, "sentences": sentences}
        except Exception as exc:  # noqa: BLE001  (report, keep serving)
            reply = {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        reply_out.write(json.dumps(reply, ensure_ascii=True) + "\n")
        reply_out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
