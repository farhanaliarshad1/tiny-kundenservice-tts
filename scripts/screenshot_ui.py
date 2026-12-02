"""Visual check of the comparison UI (CLAUDE.md §4): desktop + mobile, idle + speaking.

Requires the server on http://localhost:8000 and `pip install playwright && playwright install chromium`.

Usage:
    .venv\\Scripts\\python scripts\\screenshot_ui.py [--url http://localhost:8000] [--out <dir>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORTS = {
    "desktop": {"width": 1440, "height": 900, "scale": 1, "mobile": False},
    "mobile": {"width": 390, "height": 844, "scale": 2, "mobile": True},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "screenshots"))
    ap.add_argument("--model", default="baseline", help="card to play for the speaking-state shot")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    problems: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        for name, vp in VIEWPORTS.items():
            page = browser.new_page(
                viewport={"width": vp["width"], "height": vp["height"]},
                device_scale_factor=vp["scale"], is_mobile=vp["mobile"], has_touch=vp["mobile"],
            )
            console = []
            page.on("console", lambda m: console.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") and "cdn.tailwindcss.com should not be used" not in m.text else None)
            page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
            page.goto(args.url, wait_until="networkidle")
            page.wait_for_function("document.querySelector('#quote').textContent.length > 5")
            page.wait_for_timeout(600)  # fonts + normalization preview

            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            if overflow > 0:
                problems.append(f"{name}: horizontal overflow of {overflow}px")

            page.screenshot(path=str(out / f"{name}_idle.png"), full_page=True)

            # Speaking state: play one card and capture while audio runs.
            page.click(f'.card[data-model="{args.model}"] [data-play]')
            try:
                page.wait_for_selector(f'.card[data-model="{args.model}"][data-speaking="true"]', timeout=20000)
                # Shoot while the RMS-driven mouth is visibly open (closed rx/ry is 15/2.5).
                page.wait_for_function(
                    f"parseFloat(document.querySelector('.card[data-model=\"{args.model}\"] .mouth')"
                    ".getAttribute('ry')) > 7", timeout=10000, polling=50)
                page.screenshot(path=str(out / f"{name}_speaking.png"), full_page=True)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{name}: speaking state not reached ({exc.__class__.__name__})")
            for line in console:
                problems.append(f"{name} console {line}")
            page.close()
        browser.close()

    print(f"screenshots in {out}")
    for pr in problems:
        print("PROBLEM:", pr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
