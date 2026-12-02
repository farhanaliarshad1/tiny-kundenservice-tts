# SESSIONS.md — Execution Tracker for Claude Code

> **Mandatory Protocol for Claude Code:**
> 1. Read `CLAUDE.md` and `SESSIONS.md` first before taking any action.
> 2. Work strictly on the **first `[ ]` session** marked `READY` (never skip ahead).
> 3. Respect the **Environment** tag (`WINDOWS` vs `WSL2_UBUNTU`).
> 4. Before marking a session `[x] DONE`, verify every **Exit Gate** item with real commands/outputs and record the exact measured numbers in the **Session Log** below.

---

## Current Status Overview
- [x] **Pre-Flight:** Directory skeleton created & hardened `CLAUDE.md` locked (`DONE`)
- [x] **Session 0 (WINDOWS):** Upstream recon (`tiny-voca` + `apptor-tiny-tts`) & 30-sentence baseline (`DONE`)
- [ ] **Session 1 (WINDOWS):** Warm FastAPI backend, DE normalizer & Playwright-verified comparison UI (`READY`)
- [ ] **Session 2 (WINDOWS / COLAB):** 4,500-clip German customer-service dataset + Whisper WER filter (`LOCKED until Session 1 passes`)
- [ ] **Session 3 (WSL2_UBUNTU):** RTX 4060 8 GB two-stage training + ONNX export `<25 MB` (`LOCKED until Session 2 passes`)
- [ ] **Session 4 (WINDOWS):** Single-core & 4-core CPU benchmarks, `hard_cases.csv` WER & `README.md` (`LOCKED until Session 3 passes`)

---

## Session 0 — Upstream Recon & Failure Baseline
- **Environment:** `WINDOWS` (Native PowerShell `.venv`, Python 3.11)
- **Status:** `DONE`
- **Tasks:**
  1. Clone `tiny-voca` (`n4ze3m`) and `apptor-tiny-tts` into `upstream/` (ensure `upstream/` is in `.gitignore`).
  2. Inspect upstream config files: exact sample rate (`24000` Hz), phoneme inventory, ONNX tensor shapes, and Vocos vocoder footprint.
  3. Implement and run `scripts/00_run_upstream.py` on 30 German customer-service sentences (prices, times, dates, ticket numbers, *Sie*-form apologies, service terms).
  4. Write `docs/upstream_gap_report.md` documenting exact upstream parameters, discrepancies with `CLAUDE.md`, and pronunciation failures.
- **Hard Exit Gate:**
  - [x] `docs/upstream_gap_report.md` created with verified upstream config & tensor shapes.
  - [x] 30 WAV files generated in `data/baseline_30/` and audited.
  - [x] `SESSIONS.md` updated (`Session 0 -> [x] DONE`, `Session 1 -> READY`).
  - [x] Git commit created (`feat(m0): upstream recon and 30-sentence failure baseline`).

---

## Session 1 — FastAPI Backend, Persistent Phonemizer & Comparison UI
- **Environment:** `WINDOWS` (Native PowerShell `.venv`) + Playwright MCP
- **Status:** `READY`
- **Plan Mode Required:** YES (`Shift+Tab` twice before editing files)
- **Tasks:**
  1. Implement `backend/phonemizer_worker.py` with German customer-service text normalization (numbers, currencies, times, dates, phone digits, ticket codes) and long-lived `espeak-ng` subprocess pipe (zero per-request spawn, GPL-3.0 boundary).
  2. Implement `backend/tts_engine.py` loading Piper `de_DE-thorsten-medium` and upstream German ONNX model with `intra_op_num_threads=4`.
  3. Implement `backend/main.py` serving `frontend/index.html`, `/api/presets`, `/api/tts/baseline`, and `/api/tts/tiny` with CORS-exposed headers: `X-Inference-Ms`, `X-Audio-Duration-Ms`, `X-Real-Time-Factor`, `X-Model-Size-Mb`.
  4. Build `frontend/index.html` dark-mode comparison UI with Web Audio API `AnalyserNode` RMS mouth animation.
  5. Verify UI via Playwright screenshots at `1440x900` and `390x844` (idle + speaking states).
- **Hard Exit Gate:**
  - [ ] `curl -I` confirms all 4 `X-*` telemetry headers return real measured values.
  - [ ] Playwright screenshots at `1440x900` and `390x844` inspected with zero layout overflow.
  - [ ] `SESSIONS.md` updated (`Session 1 -> [x] DONE`, `Session 2 -> READY`).
  - [ ] Git commit created (`feat(m1): warm-loaded FastAPI backend and verified comparison UI`).

---

## Session 2 — German Customer-Service Text & Teacher Audio Pipeline
- **Environment:** `WINDOWS` (or Colab/Kaggle fallback if teacher model >8 GB VRAM)
- **Status:** `LOCKED`
- **Tasks:**
  1. Implement `scripts/01_generate_text.py` generating:
     - `data/raw/hard_cases.csv` (100 strict held-out edge-case sentences, zero overlap with train/val).
     - `data/raw/train_sentences.csv` (~4,500 utterances: >=1,800 customer-service dialogues + ~2,700 broad German sentences, all normalized).
  2. Implement `scripts/02_synthesize_data.py` with streaming disk writes (RAM-safe), `-45 dB` silence trimming, `24000 Hz` 16-bit mono PCM resampling, and `faster-whisper` WER filtering (`WER <= 10%`).
  3. Run a 20-clip dry run first, verify audio + RAM usage, then run the full batch.
  4. Generate `DATA_SOURCES.md` documenting dataset counts, dropped clip stats, and license provenance.
- **Hard Exit Gate:**
  - [ ] ~4,500 clean clips in `data/processed/metadata.csv` with zero leakage from `hard_cases.csv`.
  - [ ] `DATA_SOURCES.md` complete.
  - [ ] `SESSIONS.md` updated (`Session 2 -> [x] DONE`, `Session 3 -> READY`).
  - [ ] Git commit created (`feat(m2): normalized German support dataset and Whisper-filtered audio pipeline`).

---

## Session 3 — Two-Stage Student Training on RTX 4060
- **Environment:** `WSL2_UBUNTU` (`memory=10GB` in `.wslconfig`, CUDA PyTorch `.venv-wsl`)
- **Status:** `LOCKED`
- **Plan Mode Required:** YES (`Shift+Tab` twice before writing training loop)
- **Tasks:**
  1. Implement `scripts/03_train_student.py` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `torch.autocast` mixed precision, `>10s` clip filter, streaming dataset loader (`RAM < 4 GB`), 500-step checkpoints, and auto-resume supervisor loop.
  2. Run a 100-step VRAM/speed benchmark + 100-sentence overfit sanity test on RTX 4060 8 GB; verify checkpoint WAV intelligibility.
  3. Execute Stage 1 (broad German) followed by Stage 2 (customer-service fine-tuning).
  4. Export trained model to `models/tiny_kundenservice/` (`< 25 MB` ONNX) and wire into `backend/tts_engine.py`.
- **Hard Exit Gate:**
  - [ ] Peak VRAM `< 7.2 GB` and WSL2 RAM safe throughout training.
  - [ ] Exported ONNX weights `< 25 MB` and verified working in FastAPI on Windows.
  - [ ] `SESSIONS.md` updated (`Session 3 -> [x] DONE`, `Session 4 -> READY`).
  - [ ] Git commit created (`feat(m3): trained Tiny-Kundenservice DE ONNX model (<25MB)`).

---

## Session 4 — Rigorous CPU Benchmarking & Final Documentation
- **Environment:** `WINDOWS` (Native PowerShell `.venv`)
- **Status:** `LOCKED`
- **Tasks:**
  1. Implement `scripts/04_benchmark_eval.py` comparing Piper `de_DE-thorsten-medium` vs. `Tiny-Kundenservice DE` on 100 held-out customer-service sentences and `hard_cases.csv`.
  2. Measure disk size (MB), single-core CPU speed (`intra_op_num_threads=1`), 4-core CPU speed (`intra_op_num_threads=4`), and `faster-whisper` WER (%).
  3. Update `README.md` with measured Markdown benchmark table, quickstart, GPL-3.0 `espeak-ng` subprocess notice, and `curl` + n8n webhook example.
- **Hard Exit Gate:**
  - [ ] All `CLAUDE.md` Section 7 Definition-of-Done checks verified with real measurements.
  - [ ] `SESSIONS.md` updated (`Session 4 -> [x] DONE`).
  - [ ] Git commit created (`docs(m4): measured CPU/WER benchmarks and n8n integration guide`).

---

## Session Log (Claude Records Verified Metrics Here)
- **Pre-Flight:** Completed. Folder structure and `CLAUDE.md` locked.
- **Session 0 (2026-12-02): DONE.**
  - Upstream cloned into `upstream/` (git-ignored): `tiny-voca` commit `789f433`, `apptor-tiny-tts` (Hugging Face).
  - Verified with ONNX Runtime 1.32.0 and the config JSON: 24000 Hz, hop 256, 67 symbols, voices F2/M2, max 512 tokens / 3000 frames. TTS ONNX inputs: `tokens`/`stress` int64 [1,T], `voice` int64 [1], `speed`/`pitch_shift`/`pitch_range` float [1]. Outputs: `audio` float [1,S], `durations` int64 [1,T].
  - Sizes: TTS 21.38 MB, G2P 12.36 MB, Vocos int8 16.66 MB.
  - Speed, measured on this CPU without Vocos: 30.0x on 1 thread, 44.3x on 4 threads. With Vocos: 14.5x and 26.0x.
  - `data/baseline_30/`: 30 WAVs (released model, upstream normalizer, voice M2, Vocos on), 132.7 s in total. Audit PASS: all 24 kHz mono 16-bit, nothing silent or clipped, leading silence 90–250 ms.
  - Whisper small: mean WER 17.4%, 12 of 30 clips above 10%. Failures are mostly in text normalization (phone numbers, codes, URLs, email).
  - Our normalizer measured on the same 30 sentences: 6.8% WER (`data/upstream_eval_ours/`).
  - Report: `docs/upstream_gap_report.md`. Older long form: `docs/MILESTONE0_REPORT.md`.
  - Open user decisions (report §3): (1) the >100x single-core target, against 30x measured; (2) the 25 MB budget against Vocos; (4) apptor releases no `.pt` checkpoint for stage 2.
  - Housekeeping: `git init` (repo created this session); tracker renamed `Sessions.md` → `SESSIONS.md` and heredoc wrapper lines removed; `.gitignore` BOM removed (it stopped `.venv/` from matching).
  - Not verified: manual listening pass; Whisper large-v3-turbo.
  - Note for Session 1: backend, frontend and screenshots from earlier work already exist and are included in this commit, but Session 1's exit gate has **not** been re-run yet.
- **Session 1:** _Pending_
- **Session 2:** _Pending_
- **Session 3:** _Pending_
- **Session 4:** _Pending_
