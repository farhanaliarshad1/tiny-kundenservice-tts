"""Record a short demo video of the comparison UI, with sound, for the README.

Playwright can record the screen but not the audio, so this script does both halves itself:
  1. drives the real app on http://localhost:8000 in headless Chromium and records the screen,
  2. hooks AudioBufferSourceNode.start in the page, so every clip the page plays is sent back
     here together with the moment it started,
  3. lays those clips onto one audio track at the same moments and muxes it with the screen
     recording into an H.264/AAC MP4 (PyAV, no ffmpeg binary needed),
  4. writes a short silent GIF preview, because GitHub shows GIFs inline in a README but only
     links to an MP4 that lives in the repo.

Needs the server running (uvicorn backend.main:app) and `playwright install chromium`.

Usage:
    .venv\\Scripts\\python scripts\\record_demo_video.py [--out docs]
"""

from __future__ import annotations

import argparse
import base64
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from playwright.sync_api import sync_playwright

W, H = 1280, 720
AUDIO_SR = 48000

# Runs in the page before its own scripts. Two calls per clip on purpose: the tiny "started"
# call arrives right away and gives the timestamp, the big one with the samples follows.
HOOK_JS = """
(() => {
  const orig = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (...args) {
    window.__clipStarted();
    const buf = this.buffer;
    const f = buf.getChannelData(0);
    const pcm = new Int16Array(f.length);
    for (let i = 0; i < f.length; i++) pcm[i] = Math.max(-1, Math.min(1, f[i])) * 32767;
    const bytes = new Uint8Array(pcm.buffer);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    window.__clipData(buf.sampleRate, btoa(bin));
    return orig.apply(this, args);
  };
})();
"""

# What the video shows: (voice, sentence index 1-6 or custom text, what to play).
SCRIPT = [
    ("male", 2, "both"),       # order number + time
    ("female", 4, "both"),     # price + range of days
    ("male", "Ihre Bestellung #51562 ist unterwegs. Die Rückerstattung über 14,90 € folgt.", "tiny"),
]


def wait_idle(page, timeout_s: float = 60) -> None:
    """Wait until nothing is synthesizing or speaking any more."""
    page.wait_for_function(
        """() => !document.querySelector('[data-speaking="true"]')
              && !document.querySelector('[data-play]:disabled')
              && !document.querySelector('#playBoth:disabled')""",
        timeout=timeout_s * 1000,
    )


def record(url: str, workdir: Path) -> tuple[Path, list[tuple[float, int, np.ndarray]]]:
    starts: list[float] = []
    clips: list[tuple[float, int, np.ndarray]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        ctx = browser.new_context(viewport={"width": W, "height": H},
                                  record_video_dir=str(workdir), record_video_size={"width": W, "height": H})
        ctx.add_init_script(HOOK_JS)
        ctx.expose_function("__clipStarted", lambda: starts.append(time.monotonic()))

        def on_data(sr, b64):
            pcm = np.frombuffer(base64.b64decode(b64), dtype=np.int16)
            clips.append((starts[len(clips)], int(sr), pcm))

        ctx.expose_function("__clipData", on_data)
        page = ctx.new_page()
        t0 = time.monotonic()  # the screen recording starts with the page
        page.goto(url)
        page.wait_for_selector("[data-play]")
        wait_idle(page)
        page.wait_for_timeout(1200)
        mouths = page.eval_on_selector_all(
            ".mouth", "els => els.map(e => { const r = e.getBoundingClientRect(); "
                      "return [r.x + r.width / 2, r.y + r.height / 2]; })")

        for voice, sentence, what in SCRIPT:
            page.click(f'[data-voice="{voice}"]')
            if isinstance(sentence, int):
                while not page.inner_text("#counter").startswith(f"{sentence} "):
                    page.click("#next")
                page.wait_for_timeout(700)
            else:
                page.click("#custom")
                page.keyboard.type(sentence, delay=35)
                page.wait_for_timeout(500)
            if what == "both":
                page.click("#playBoth")
            else:
                page.click('[aria-label="Tiny-Kundenservice DE abspielen"]')
            page.wait_for_timeout(300)
            wait_idle(page)
            page.wait_for_timeout(900)

        page.wait_for_timeout(600)
        video_path = Path(page.video.path())
        ctx.close()  # finalizes the .webm
        browser.close()

    return video_path, [(t - t0, sr, pcm) for t, sr, pcm in clips], mouths


def build_audio(clips, duration_s: float, delay_s: float) -> np.ndarray:
    track = np.zeros(int(duration_s * AUDIO_SR) + AUDIO_SR, dtype=np.float32)
    for start_s, sr, pcm in clips:
        x = pcm.astype(np.float32) / 32767
        if sr != AUDIO_SR:  # the page usually already decoded at 48 kHz; resample just in case
            x = np.interp(np.arange(0, len(x), sr / AUDIO_SR), np.arange(len(x)), x).astype(np.float32)
        i = int((start_s + delay_s) * AUDIO_SR)
        track[i:i + len(x)] += x[: max(0, len(track) - i)]
    return np.clip(track, -1, 1)


# The page smooths the mouth a little, so on screen it trails the sound by about this much.
MOUTH_LAG_S = 0.04


def find_audio_delay(frames, times, clips, mouths) -> float:
    """How far to shift the audio so it lines up with the picture.

    Our t0 is taken a moment after Playwright starts recording, and that moment jitters from
    run to run (we saw the sound 0.2 s early on one run and 0.3 s late on the next), so a fixed
    correction does not work. Instead: the page opens each avatar's mouth with the loudness of the
    sound it plays, so we measure how open the mouths are in every frame and slide the audio
    loudness curve until the two match best.
    """
    t = np.array(times)
    opening = np.zeros(len(frames))
    for cx, cy in mouths:
        x, y = int(cx), int(cy)
        for i, f in enumerate(frames):
            opening[i] += (f[y - 20:y + 22, x - 25:x + 25].sum(axis=2) < 120).sum()

    raw = build_audio(clips, t[-1] + 2, 0.0)
    win = int(0.04 * AUDIO_SR)
    loud = np.sqrt(np.convolve(raw ** 2, np.ones(win) / win, "same"))

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)

    best_d, best_c = 0.0, -np.inf
    for d in np.arange(-1.5, 1.5, 0.01):
        idx = np.clip(((t - d) * AUDIO_SR).astype(int), 0, len(loud) - 1)
        c = float(np.dot(z(opening), z(loud[idx])))
        if c > best_c:
            best_d, best_c = float(d), c
    return best_d - MOUTH_LAG_S


def mux(webm: Path, clips, mouths, out_mp4: Path, delay_s: float | None):
    frames, times = [], []
    with av.open(str(webm)) as src:
        for f in src.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
            times.append(float(f.time))
    duration = times[-1] if times else 0.0
    if delay_s is None:
        delay_s = find_audio_delay(frames, times, clips, mouths)
    print(f"audio shifted by {delay_s:+.2f} s")
    audio = build_audio(clips, duration, delay_s)

    out = av.open(str(out_mp4), "w")
    vs = out.add_stream("libx264", rate=25)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    vs.options = {"crf": "26", "preset": "slow", "tune": "stillimage"}
    as_ = out.add_stream("aac", rate=AUDIO_SR)
    as_.layout = "mono"

    # Resample the variable-rate screen recording to a steady 25 fps.
    n_out = int(duration * 25) + 1
    j = 0
    for k in range(n_out):
        t = k / 25
        while j + 1 < len(times) and times[j + 1] <= t:
            j += 1
        vf = av.VideoFrame.from_ndarray(frames[j], format="rgb24")
        vf.pts = k
        vf.time_base = Fraction(1, 25)
        for pkt in vs.encode(vf):
            out.mux(pkt)
    for pkt in vs.encode():
        out.mux(pkt)

    n = int(duration * AUDIO_SR)
    pcm = (audio[:n] * 32767).astype(np.int16)
    step = 1024
    for i in range(0, n, step):
        af = av.AudioFrame.from_ndarray(pcm[None, i:i + step], format="s16", layout="mono")
        af.sample_rate = AUDIO_SR
        af.pts = i
        af.time_base = Fraction(1, AUDIO_SR)
        for pkt in as_.encode(af):
            out.mux(pkt)
    for pkt in as_.encode():
        out.mux(pkt)
    out.close()
    return duration, frames, times


def write_gif(frames, times, out_gif: Path, start: float, seconds: float, width: int = 560, fps: int = 8) -> None:
    """Silent preview of `seconds` from `start`, scaled down so it stays small."""
    h = int(H * width / W) // 2 * 2
    out = av.open(str(out_gif), "w")
    gs = out.add_stream("gif", rate=fps)
    gs.width, gs.height, gs.pix_fmt = width, h, "rgb8"
    j = 0
    for k in range(int(seconds * fps)):
        t = start + k / fps
        while j + 1 < len(times) and times[j + 1] <= t:
            j += 1
        vf = av.VideoFrame.from_ndarray(frames[j], format="rgb24").reformat(width, h, "rgb8")
        vf.pts = k
        vf.time_base = Fraction(1, fps)
        for pkt in gs.encode(vf):
            out.mux(pkt)
    for pkt in gs.encode():
        out.mux(pkt)
    out.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs"))
    ap.add_argument("--gif-seconds", type=float, default=9,
                    help="length of the GIF preview, starting just before the first clip")
    ap.add_argument("--audio-delay", type=float, default=None,
                    help="shift the audio by this many seconds instead of aligning it automatically")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        webm, clips, mouths = record(args.url, Path(tmp))
        duration, frames, times = mux(webm, clips, mouths, out / "demo.mp4", args.audio_delay)
        gif_start = max(0.0, clips[0][0] - 0.5) if clips else 0.0
        write_gif(frames, times, out / "demo.gif", gif_start, min(args.gif_seconds, duration - gif_start))

    for f in ("demo.mp4", "demo.gif"):
        print(f"{out / f}: {(out / f).stat().st_size / 1e6:.1f} MB")
    print(f"{duration:.1f} s, {len(clips)} clips: " + ", ".join(f"{s:.1f}s" for s, _, _ in clips))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
