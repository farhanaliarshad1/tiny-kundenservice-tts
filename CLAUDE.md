# CLAUDE.md — Tiny-Kundenservice DE

## 0. Rules for Claude Code (read first)
- Do **not** invent upstream APIs. Before writing any model or training code, clone and read the upstream `tiny-voca` repo (by n4ze3m) and the German retrain `apptor-tiny-tts` (Hugging Face, Apache-2.0). Reuse their architecture, config format and training recipe; adapt, do not re-implement from scratch.
- Where this file and the upstream config disagree on a technical value (sample rate, phoneme inventory, tensor shapes), **the upstream config wins**. Report the difference.
- Work one milestone at a time. After each milestone, state what runs, what is still a stub, and what you could not verify.
- Never claim a speed, size or accuracy number that you did not measure on this machine.

## 1. Project Vision & Goal
**Tiny-Kundenservice DE** is a small (**< 25 MB**), CPU-only **German customer-service text-to-speech model** plus a side-by-side comparison web app, inspired by `tiny-voca-de` (a German retrain of `tiny-voca`, about 4.5M parameters, about 21 MB ONNX).

### Problem
General German TTS voices (for example Piper `de_DE-thorsten-medium`, about 63 MB) sound like audiobook narrators. Customer service needs:
- Calm, polite *Sie*-form speech with natural conversational pacing and empathetic apologies
- Numbers read naturally: ticket, order and customer numbers, prices, dates, times, phone numbers
- Service vocabulary: *Retoure, Stornierung, Tracking-Link, Support-Ticket, Rückerstattung*

### Lesson from the upstream author (drives the data strategy)
The first upstream model, trained on audiobooks, was clear but sounded like an audiobook. Quality improved right away after switching to about 4,500 synthetic sentences from two voices (created with Qwen3-TTS from text descriptions), of which about 1,700 were hand-written conversational sentences, and continuing training on them. **Data style matters more than data volume.**

### Targets (aspirational, verify by measuring)
1. Model file under 25 MB, two voices (male and female).
2. Faster than 50x real time on one CPU core and faster than 100x on 4 threads (TTS model without Vocos). *Revised 2026-12-06 to the measured numbers (decision of 2026-12-03: keep the architecture): 64x on one pinned core and 107x on 4 threads on a Ryzen 7 7435HS, see `README.md`. The original target was 100x on one core; the upstream post claims about 270x overall, which stays a reference, not a promise.*
3. Whisper word error rate on held-out customer-service sentences of 10% or lower (upstream claims about 95% words correct).
4. Zero GPU dependency at inference time.
5. A FastAPI endpoint that plugs into n8n voice agents or phone-support workflows.

## 2. Hardware & Environment (this developer's machine)
- Lenovo laptop, 16 GB RAM (16 logical CPUs), NVIDIA **RTX 4060 Laptop GPU, 8 GB VRAM** (confirmed with `nvidia-smi`, driver 581.04). Make batch size configurable and tune it from a short benchmark.
- **Milestones 0–2 (CPU inference, UI, data tooling) run on native Windows** in the project's Python 3.11 `.venv`. **Training (Milestone 3) runs in WSL2 (Ubuntu)** with CUDA-enabled PyTorch and `apt install espeak-ng`; Ubuntu is not installed yet and must be set up before Milestone 3.
- `.wslconfig` stays at `memory=10GB` (`processors=8`, `swap=8GB`); the file is shared with Docker Desktop and other projects, so do not change it. Free RAM is often low (about 2.5–3 GB free was observed), so stream audio from disk and never load the whole dataset into memory.
- Laptop thermals: keep plugged in, use the performance power mode, check temperatures in the first hour of any long run.
- Run pipeline stages one at a time (generate, filter, train, export) so they never compete for VRAM or RAM.
- Fallback for the heavy one-time teacher generation: a free Colab or Kaggle GPU session. Training and inference stay local.

## 3. Repository Structure
```text
tiny-kundenservice-de/
├── CLAUDE.md
├── README.md                     # Benchmarks (WER, CPU speed, size) & quickstart
├── requirements.txt              # Pinned dependencies
├── backend/
│   ├── __init__.py
│   ├── main.py                   # FastAPI, lifespan warm-loaded engines
│   ├── tts_engine.py             # Piper baseline + Tiny-Kundenservice (ONNX Runtime)
│   └── phonemizer_worker.py      # Persistent espeak-ng worker + DE text normalizer
├── frontend/
│   └── index.html                # Dark-mode comparison UI + Web Audio visualizer
├── data/
│   ├── raw/                      # Generated text (CSV): broad set + customer-service set
│   └── processed/                # 24 kHz mono WAVs + metadata.csv
├── models/
│   ├── piper/                    # de_DE-thorsten-medium ONNX + json
│   └── tiny_kundenservice/       # ONNX, config json, optional vocoder
└── scripts/
    ├── 00_run_upstream.py        # Run released German model, log failures on service text
    ├── 01_generate_text.py       # Broad + customer-service sentences
    ├── 02_synthesize_data.py     # Teacher audio, trimming, Whisper filter
    ├── 03_train_student.py       # Stage 1 and stage 2 training, auto-resume
    └── 04_benchmark_eval.py      # Speed (1-core / multi-core), size, Whisper WER
```

## 4. System Architecture & UI

### Backend API (`backend/main.py`)
- `GET /` serves `frontend/index.html`
- `GET /api/presets` returns 6 curated German customer-service test sentences
- `POST /api/tts/baseline` synthesizes with Piper (`thorsten-medium`)
- `POST /api/tts/tiny` synthesizes with Tiny-Kundenservice DE
- JSON body: `{ "text": str, "voice": "male" | "female" }`. Reject empty text and text over 400 characters.
- Return `audio/wav` with these headers on **every** TTS response (expose them via CORS `Access-Control-Expose-Headers`):
  - `X-Inference-Ms`: pure synthesis time in milliseconds
  - `X-Audio-Duration-Ms`: length of generated audio in milliseconds
  - `X-Real-Time-Factor`: **`audio_duration_ms / inference_ms`** (a speed multiple, higher is faster, for example `245.4`). The frontend shows this value directly as `x Echtzeit`. Do not invert it.
  - `X-Model-Size-Mb`: measured size of the loaded model file. The UI must show this value instead of a hard-coded size.

### Frontend (`frontend/index.html`, Tailwind + vanilla JS)
- Dark mode: `#0f1115` background, `#181b20` card surface, off-white text.
- Top bar: status text (`Männlich · Satz 1 von 6`), voice selector (Männlich / Weiblich), and ← / → sentence navigation.
- Center: large quote text in German typographic quotes, and a custom text input ("Eigenen Kundenservice-Text eingeben...").
- Two side-by-side rounded-square SVG face avatars:
  - Left, Piper: slate-blue `#89a8c9`, subtitle `thorsten-medium · 63 MB`
  - Right, Tiny-Kundenservice DE: terracotta `#b55933`, subtitle `DE-Support · <measured size> MB`
- Playback runs through the Web Audio API `AnalyserNode`: the SVG mouth opens and closes with voice volume (RMS), animated equalizer bars appear underneath, and the measured `ms` and `x Echtzeit` show below each avatar.
- Responsive, keyboard-focusable, respects `prefers-reduced-motion`.
- **Visual verification (required for every frontend change).** Open the page in a real browser with Playwright (the Playwright MCP tool if connected, otherwise `scripts/screenshot_ui.py`, which uses Playwright for Python with headless Chromium) against the running server on `http://localhost:8000`. Take screenshots at a desktop viewport (1440×900) and a mobile viewport (390×844), in both idle and speaking states. Inspect the dark-mode layout, avatar alignment, typography, spacing and overflow, and refine the HTML/CSS until it looks crisp in both. Never call a UI change done without having looked at the screenshots.

## 5. Critical Engineering Precautions

### A. Inference and CPU speed
1. **Zero cold start.** Load the phonemizer and both models once in FastAPI's `lifespan`. Upstream measured that keeping the pronunciation software loaded took the model from about 55x to about 270x.
2. **Phonemizer process.** eSpeak NG is GPL-3.0. Keep calling it as a **separate, long-lived process** (started once, reused over a pipe or similar) and never spawn one per request. Do not link it into the model code. Note this in the README.
3. **Thread pinning.** Inference uses ONNX Runtime: set `intra_op_num_threads` explicitly (1 for single-core benchmarks, 4 for the default). Use `torch.set_num_threads` only for any PyTorch-side code.
4. **Latency tricks.** Split long replies into sentences and play the first while the rest synthesize. Cache pre-rendered fixed phrases (greeting, hold message, goodbye).
5. **Vocoder decision.** Upstream offers an optional Vocos vocoder (separate `.pt`). Check the upstream repo to see which path is the fast one, benchmark both with and without it, and keep the total under the size budget.

### B. Training on a laptop GPU
6. **Avoid VRAM out-of-memory crashes** (the upstream author hit these repeatedly):
   - Mixed precision with `torch.autocast` (bf16 or fp16, whichever the GPU supports)
   - Small physical batch plus gradient accumulation, values set from a 100-step benchmark on the real VRAM
   - Drop clips longer than 10 seconds before batching
   - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
   - Checkpoint (model + optimizer + step) every 500 steps, and wrap training in a loop that restarts and resumes from the latest checkpoint automatically
7. **Staged training.** Stage 1: broad German text for intelligibility. Stage 2: continue on the customer-service set for style. Before stage 1, overfit on about 100 sentences as a sanity check. Listen to checkpoints along the way.

### C. German text and audio data
8. **Strict German text normalization** before phonemizing: numbers, currencies, times, dates, ordinals, phone numbers (digit by digit), ticket and order codes, abbreviations (*z. B., Nr., ca.*), email and URL spelling, brand and English words. Examples: `14,90 €` → `vierzehn Euro neunzig`, `15:30 Uhr` → `fünfzehn Uhr dreißig`, `Ticket #482` → `Ticket Nummer vier acht zwei`. Build a dedicated **hard-case test set** for these.
9. **Data volume and mix.** Aim for about 4,500 clips: at least 1,700 hand-written or LLM-drafted-and-reviewed conversational customer-service sentences (greetings, order tracking, returns and refunds, appointment changes, empathetic apologies, holds, escalations, goodbyes), plus a broad set (for example Mozilla Common Voice German texts, CC0).
10. **Teacher voices.** Two voices (male and female) created with Qwen3-TTS from text descriptions such as "warm, patient, professional". Check the teacher model's license for the intended use and check that it fits in VRAM (otherwise use a smaller or quantized variant, or generate once on Colab).
11. **Audio hygiene.** Resample to the sample rate in the upstream config (the German model uses **24 kHz**), 16-bit PCM, mono. Trim leading and trailing silence below -45 dB.
12. **Whisper filter.** Transcribe every teacher clip with `faster-whisper` and drop any clip with WER above 10% against its input text. Log how many were dropped per category.

### D. Licensing and provenance
13. Keep a `DATA_SOURCES.md` listing every dataset, teacher model and license. Target Apache-2.0 for code and weights as upstream does, and keep the vocoder's MIT license noted.

## 6. Milestone Prompts for Claude Code

### Milestone 0 — Run upstream and find the gaps
> "Read `CLAUDE.md`. Clone `tiny-voca` and `apptor-tiny-tts`. Run the released German model on 30 customer-service sentences (numbers, dates, prices, formal phrasing, service terms). Save the audio and a short failure report. Summarize the upstream architecture, config format, training script entry points and data layout. Do not write new model code yet."

### Milestone 1 — Backend and comparison UI
> "Read `CLAUDE.md`. Implement Milestone 1: `backend/phonemizer_worker.py` (German normalization plus a persistent espeak-ng process), `backend/tts_engine.py`, `backend/main.py` (lifespan loading and all four telemetry headers) and `frontend/index.html` per Section 4. Piper `de_DE-thorsten-medium` is the baseline. Wire the released upstream German model into `/api/tts/tiny` so the whole UI works on `http://localhost:8000` right away. Show measured sizes and speeds, never hard-coded ones."

### Milestone 2 — Customer-service dataset
> "Read `CLAUDE.md` Sections 5C and 5D. Implement `scripts/01_generate_text.py` and `scripts/02_synthesize_data.py`: template-based and hand-reviewed customer-service sentences (including the hard-case set), German normalization, teacher synthesis for two voices, silence trimming, and the `faster-whisper` filter. Run in small batches and report drop rates."

### Milestone 3 — Train the student model
> "Read `CLAUDE.md` Section 5B and the upstream training code. Implement `scripts/03_train_student.py` by adapting the upstream recipe: stage 1 and stage 2 training, mixed precision, gradient accumulation, max-length filtering, 500-step checkpoints with automatic resume. First run a 100-step benchmark and tell me the batch size, step time and estimated total time before starting a long run. Export to ONNX into `models/tiny_kundenservice/` and connect it to `backend/tts_engine.py`."

### Milestone 4 — Benchmark and document
> "Read `CLAUDE.md`. Implement `scripts/04_benchmark_eval.py`: on 100 held-out customer-service sentences plus the hard-case set, measure single-core and multi-core speed, model file size and `faster-whisper` WER for both Piper and Tiny-Kundenservice DE. Output a Markdown table and update `README.md` with setup steps, the eSpeak NG licensing note and an example `curl` and n8n HTTP Request snippet."

## 7. Definition of Done
- `uvicorn backend.main:app` serves the UI and both endpoints, with measured telemetry in every response
- Trained model under 25 MB runs on CPU only, with measured speed and WER recorded in `README.md`
- Hard-case sentences (numbers, dates, prices, ticket codes) are pronounced correctly in at least 90% of cases, judged by Whisper plus a manual listen
- Training resumes automatically after a crash
- `DATA_SOURCES.md` is complete
