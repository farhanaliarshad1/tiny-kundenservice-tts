"""Download the baseline Piper German voices into models/piper/.

Usage:
    python scripts/00_download_piper_voices.py

Voices:
    male   -> de_DE-thorsten-medium  (baseline, ~63 MB)
    female -> de_DE-kerstin-low      (optional female baseline)
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "models" / "piper"
BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE"

VOICES = {
    "de_DE-thorsten-medium": f"{BASE}/thorsten/medium",
    "de_DE-kerstin-low": f"{BASE}/kerstin/low",
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ok (exists)  {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading  {dest.name} ...", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"  done         {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, base_url in VOICES.items():
        print(name)
        for suffix in (".onnx", ".onnx.json"):
            download(f"{base_url}/{name}{suffix}?download=true", OUT_DIR / f"{name}{suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
