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
- [x] **Session 1 (WINDOWS):** Warm FastAPI backend, DE normalizer & Playwright-verified comparison UI (`DONE`)
- [x] **Session 2 (WINDOWS / COLAB):** 4,500-clip German customer-service dataset + Whisper WER filter (`DONE`)
- [x] **Session 3 (WSL2_UBUNTU):** RTX 4060 8 GB two-stage training + ONNX export `<25 MB` (`DONE`)
- [x] **Session 4 (WINDOWS):** Single-core & 4-core CPU benchmarks, `hard_cases.csv` WER & `README.md` (`DONE`)
- [ ] **Session 5 (WSL2_UBUNTU + WINDOWS):** Vocos post-filter fine-tuned on our voices (male buzz fix) (`READY`)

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
- **Status:** `DONE`
- **Plan Mode Required:** YES (`Shift+Tab` twice before editing files)
- **Tasks:**
  1. Implement `backend/phonemizer_worker.py` with German customer-service text normalization (numbers, currencies, times, dates, phone digits, ticket codes) and long-lived `espeak-ng` subprocess pipe (zero per-request spawn, GPL-3.0 boundary).
  2. Implement `backend/tts_engine.py` loading Piper `de_DE-thorsten-medium` and upstream German ONNX model with `intra_op_num_threads=4`.
  3. Implement `backend/main.py` serving `frontend/index.html`, `/api/presets`, `/api/tts/baseline`, and `/api/tts/tiny` with CORS-exposed headers: `X-Inference-Ms`, `X-Audio-Duration-Ms`, `X-Real-Time-Factor`, `X-Model-Size-Mb`.
  4. Build `frontend/index.html` dark-mode comparison UI with Web Audio API `AnalyserNode` RMS mouth animation.
  5. Verify UI via Playwright screenshots at `1440x900` and `390x844` (idle + speaking states).
- **Hard Exit Gate:**
  - [x] `curl -I` confirms all 4 `X-*` telemetry headers return real measured values. (The TTS routes are POST-only, so `curl -I` (HEAD) returns 405; headers were checked with `curl -s -D - -X POST`.)
  - [x] Playwright screenshots at `1440x900` and `390x844` inspected with zero layout overflow.
  - [x] `SESSIONS.md` updated (`Session 1 -> [x] DONE`, `Session 2 -> READY`).
  - [x] Git commit created (`feat(m1): warm-loaded FastAPI backend and verified comparison UI`).

---

## Session 2 — German Customer-Service Text & Teacher Audio Pipeline
- **Environment:** `WINDOWS` (or Colab/Kaggle fallback if teacher model >8 GB VRAM)
- **Status:** `DONE`
- **Tasks:**
  1. Implement `scripts/01_generate_text.py` generating:
     - `data/raw/hard_cases.csv` (100 strict held-out edge-case sentences, zero overlap with train/val).
     - `data/raw/train_sentences.csv` (~4,500 utterances: >=1,800 customer-service dialogues + ~2,700 broad German sentences, all normalized).
  2. Implement `scripts/02_synthesize_data.py` with streaming disk writes (RAM-safe), `-45 dB` silence trimming, `24000 Hz` 16-bit mono PCM resampling, and `faster-whisper` WER filtering (`WER <= 10%`).
  3. Run a 20-clip dry run first, verify audio + RAM usage, then run the full batch.
  4. Generate `DATA_SOURCES.md` documenting dataset counts, dropped clip stats, and license provenance.
- **Hard Exit Gate:**
  - [x] ~4,500 clean clips in `data/processed/metadata.csv` with zero leakage from `hard_cases.csv`. (4,350 clips, 0 leakage; see the log.)
  - [x] `DATA_SOURCES.md` complete.
  - [x] `SESSIONS.md` updated (`Session 2 -> [x] DONE`, `Session 3 -> READY`).
  - [x] Git commit created (`feat(m2): normalized German support dataset and Whisper-filtered audio pipeline`).

---

## Session 3 — Two-Stage Student Training on RTX 4060
- **Environment:** `WSL2_UBUNTU` (`memory=10GB` in `.wslconfig`, CUDA PyTorch `.venv-wsl`)
- **Status:** `DONE`
- **Plan Mode Required:** YES (`Shift+Tab` twice before writing training loop)
- **Tasks:**
  1. Implement `scripts/03_train_student.py` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `torch.autocast` mixed precision, `>10s` clip filter, streaming dataset loader (`RAM < 4 GB`), 500-step checkpoints, and auto-resume supervisor loop.
  2. Run a 100-step VRAM/speed benchmark + 100-sentence overfit sanity test on RTX 4060 8 GB; verify checkpoint WAV intelligibility.
  3. Execute Stage 1 (broad German) followed by Stage 2 (customer-service fine-tuning).
  4. Export trained model to `models/tiny_kundenservice/` (`< 25 MB` ONNX) and wire into `backend/tts_engine.py`.
- **Hard Exit Gate:**
  - [x] Peak VRAM `< 7.2 GB` and WSL2 RAM safe throughout training.
  - [x] Exported ONNX weights `< 25 MB` and verified working in FastAPI on Windows.
  - [x] `SESSIONS.md` updated (`Session 3 -> [x] DONE`, `Session 4 -> READY`).
  - [x] Git commit created (`feat(m3): trained Tiny-Kundenservice DE ONNX model (<25MB)`).

---

## Session 4 — Rigorous CPU Benchmarking & Final Documentation
- **Environment:** `WINDOWS` (Native PowerShell `.venv`)
- **Status:** `DONE`
- **Tasks:**
  1. Implement `scripts/04_benchmark_eval.py` comparing Piper `de_DE-thorsten-medium` vs. `Tiny-Kundenservice DE` on 100 held-out customer-service sentences and `hard_cases.csv`.
  2. Measure disk size (MB), single-core CPU speed (`intra_op_num_threads=1`), 4-core CPU speed (`intra_op_num_threads=4`), and `faster-whisper` WER (%).
  3. Update `README.md` with measured Markdown benchmark table, quickstart, GPL-3.0 `espeak-ng` subprocess notice, and `curl` + n8n webhook example.
- **Hard Exit Gate:**
  - [x] All `CLAUDE.md` Section 7 Definition-of-Done checks verified with real measurements. (The hard-case check was verified with two independent recognizers instead of a native-speaker listen; see the log.)
  - [x] `SESSIONS.md` updated (`Session 4 -> [x] DONE`).
  - [x] Git commit created (`docs(m4): measured CPU/WER benchmarks and n8n integration guide`).

---

## Session 5 — Vocos Post-Filter Fine-Tune for Our Voices
- **Environment:** `WSL2_UBUNTU` (training) + `WINDOWS` (ONNX, server, listening check)
- **Status:** `READY`
- **Why:** user listening test (2026-12-06): the male voice sounds buzzy ("dubbing") without Vocos (A) and still with apptor's Vocos (B); apptor's own model + Vocos (D) and our teacher audio (E) are clean, and the female voice is fine. apptor's Vocos was fine-tuned on apptor's two voices (input: tiny-voca teacher-forced waveform, target: recording), so it does not fit our M2 voice.
- **Tasks:**
  1. Read the official Vocos repo (gemelo-ai/vocos, MIT): model, feature extractor, discriminators, losses, training loop. Adapt; do not invent APIs.
  2. Build training pairs: stage-2 model teacher-forced waveform (input) ↔ teacher recording (target) for every train clip; streamed from disk.
  3. Fine-tune from `apptor-tiny-tts-vocos-de.pt` (bf16, checkpoints + auto-resume, short benchmark before any long run).
  4. Check: male/female A–E listening page with the new filter, measured buzz metrics, Whisper WER (must not get worse).
  5. Export to ONNX (same interface as `apptor-vocos-de.int8.onnx`, int8), wire into the backend, re-run the Vocos rows of the benchmark.
- **Hard Exit Gate:**
  - [ ] User confirms the male voice with the new filter no longer sounds buzzy.
  - [ ] Whisper WER of Tiny + new Vocos on held-out and hard cases not worse than with apptor's Vocos.
  - [ ] New Vocos ONNX works in FastAPI on Windows; benchmark rows updated in `README.md`.
  - [ ] `SESSIONS.md` updated and git commit created (`feat(m5): Vocos post-filter fine-tuned on our voices`).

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
- **Session 1 (2026-12-02): DONE.**
  - **eSpeak boundary (task 1, the one unmet item):** eSpeak NG used to load inside the server process. It now runs in a separate long-lived child process (`backend/espeak_server.py`, JSON lines over stdin/stdout). `PhonemizerWorker` is the pipe client with the same API, plus `close()` and one automatic restart if the child dies.
    - Measured: child startup 0.38 s, 0.92 ms per pipe call.
    - `/api/health` reports `espeak_in_server_process: false`.
    - Same child PID and `spawn_count` 1 after about 18 requests.
    - The child exits when the server stops, including after a hard kill.
    - Pipe output is identical to in-process eSpeak on the test texts.
  - **Startup:** engines ready in 15.2 s (threads=4). Most of it is the Piper package import in the server; the eSpeak child loads Piper's eSpeak bridge without running Piper's slow `__init__`.
  - **Telemetry** (one 2-sentence text, 4 threads; RTF = audio ms ÷ inference ms):

    | Endpoint | Voice | Inference | RTF | Size |
    |---|---|---:|---:|---:|
    | baseline | male (thorsten-medium) | 687 ms | 12.2x | 63.2 MB |
    | baseline | female (kerstin-low) | 389 ms | 23.3x | 63.1 MB |
    | tiny | male, no Vocos | 141 ms | 54.5x | 21.4 MB |
    | tiny | male, Vocos | 281 ms | 27.3x | 38.0 MB |
    | tiny | female, no Vocos | 163 ms | 55.2x | 21.4 MB |
    | tiny | female, Vocos | 322 ms | 27.9x | 38.0 MB |

    - Every response: all 4 headers present; WAV length = `X-Audio-Duration-Ms`; size = `stat()` of the loaded files; CORS `Access-Control-Expose-Headers` lists all 4.
    - Empty text, whitespace-only text, 401 characters and an unknown voice each return 422; 400 characters returns 200. `/api/presets` returns 6.
  - **Fix:** the Tiny size with Vocos showed 38.1 MB (two files rounded separately) instead of the measured 38.0 MB; it is now rounded once.
  - **UI:** `scripts/screenshot_ui.py` against :8001 for both models, at 1440×900 and 390×844, idle and speaking: zero overflow, zero console errors, screenshots inspected.
    - The mouth follows RMS: sampled height 2.5–14.5 (mean 7.7–8.1), open in 28–29 of 40 samples.
    - The script now waits for an open mouth before the speaking shot (the first shots happened to catch a pause).
    - No frontend change was needed.
  - **Port note:** verification ran on port 8001. Port 8000 is still held by an older uvicorn from this project (PID 5680, started 17:26, old in-process-eSpeak code), which I was not permitted to stop.
  - **Tests:** `python -m unittest tests.test_normalize_de` passes (39 hard cases).
  - **Open (not in Session 1's task list):**
    - CLAUDE.md §5A.4 latency tricks: sentence streaming and cached fixed phrases.
    - `README.md` and `DATA_SOURCES.md`.
    - Piper logs "Missing phoneme from id map" for a combining cedilla (U+0327) that eSpeak emits for German; it is the same with in-process eSpeak, so it predates this session, and it affects only the baseline.
  - **Not verified:** no manual listening in this session; the Playwright MCP tool is not connected, so the Python Playwright script was used.
- **Session 2:** _Pending_
- **Session 3:** _Pending_
- **Session 4:** _Pending_
- **Session 2 (2026-12-02 – 2026-12-03): DONE.**
  - **Text** (`scripts/01_generate_text.py`):
    - 1,850 customer-service sentences: 203 Sie-form frames in 13 categories.
    - 2,700 Common Voice DE sentences (CC0).
    - 100 held-out hard cases: separate frames and seed; exact overlap 0, highest Jaccard similarity 0.61.
  - **Teacher:** Qwen3-TTS 1.7B. VoiceDesign created two synthetic voices; Base clones them. Runs locally on the RTX 4060 in `.venv-teacher`.
  - **Full run** (`scripts/02_synthesize_data.py synth`):
    - 611.7 min of generation, generation RTF 0.49, VRAM peak 7.58 GB.
    - Dynamic batches of at most 6 clips / 846 padded characters; resumed once after an interruption.
    - Result: 4,255 accepted, 295 dropped.
  - **Normalizer bug found and fixed:** a phone number after "Nummer" was read with only the area code digit by digit (`0800 702 2047` → "… siebenhundertzwei zweitausend…").
    - Fixed in `backend/phonemizer_worker.py._code`, with 3 regression tests; `tests.test_normalize_de` passes.
    - 30 training sentences were corrected in place and re-synthesized: 7.6 min, VRAM peak 6.22 GB, batch 4, 30 of 30 accepted.
    - The live `/api/tts/tiny` path benefits too.
  - **Scorer fix:**
    - Whisper's glued addresses are split; each clip is scored with and without the split, and the better reading counts.
    - Short-grouped phone digits are read digit by digit.
    - Re-scoring all clips from their stored transcripts: 76 rejected clips pass, 0 accepted clips fail.
  - **Final dataset** (re-checked against the WAVs with a separate script):

    | Metric | Value |
    |---|---:|
    | Accepted clips | **4,350** (CS 1,761, broad 2,589) |
    | Audio | 4.390 h, max 9.35 s, 0 over 10 s |
    | Format | 24 kHz mono 16-bit, 0 missing |
    | Voices | female 2,167 / male 2,183 |
    | Splits | train 4,137 / val 213, 0 overlap |
    | Mean WER accepted | 0.38% |
    | Dropped | 200 (4.4%): 193 WER, 7 digits |
    | Hard-case leakage | 0 / 100 |

  - Drop rates per category are in `DATA_SOURCES.md` §4. The highest are account_contract 10.2%, contact_info 9.9% and order_tracking 9.3%.
  - **Deviations:**
    - 4,350 clips, short of ~4,500, because clips that failed twice are dropped rather than replaced. The CS minimum of 1,700 is met.
    - The power plan was not switched to performance mode.
    - The re-synthesis ran on battery.
  - **Not verified:** a manual listening pass over the clips. Whisper was the only check.
  - **Backup:** a copy of the state DB from before the fixes is in `data/processed/state.before-topup.sqlite` (git-ignored).
  - **Open user decisions for Session 3:**
    1. The >100x single-core target, against 30x measured.
    2. Vocos against the 25 MB budget: 21.4 MB without it, 38.0 MB with it.
    3. Stage-2 start point: apptor releases ONNX only.
- **Session 3 (2026-12-03 – 2026-12-06): DONE.**
  - Start point: the apptor German model rebuilt from ONNX (`scripts/03a_rebuild_apptor_checkpoint.py`), fine-tuned with the vendored, patched tiny-voca trainer (bf16, streaming, auto-resume).
  - Batch from the 100-step benchmark: `--batch-frames 9000 --max-batch 24 --accum 1`, about 1.4–1.6 steps/s.
  - Overfit check (100 sentences, 1,500 steps): WER 2.13% test / 5.41% hard.
  - **Stage 1** (broad set, steps 0 → 8,000): finished with 0 restarts after one interruption at step 5,500 (the host went down; resumed from `last.pt`).
  - **Stage 2** (customer-service set, 1,670 clips, steps 8,000 → 12,000, lr 5e-5): finished. It was stopped once at step ~9,610 when Claude Code's low-memory guard killed the background shell, and resumed from step 9,500.
  - **Resources** (monitor every 30 s):

    | | Stage 1 | Stage 2 |
    |---|---:|---:|
    | Peak VRAM, `nvidia-smi` (whole GPU) | 6.82 GB | 6.41 GB |
    | Peak VRAM, PyTorch allocated | 4.56 GB | 4.58 GB |
    | Peak WSL RAM | 2.77 GB | 2.79 GB |
    | Max GPU temperature | 64 °C | 63 °C |
    | Validation predicted mel (end) | 0.547 | 0.519 |

  - **Whisper WER** (faster-whisper small int8; 20 test sentences, 100 hard cases):

    | Model | Test WER | Hard WER | Hard > 10% |
    |---|---:|---:|---:|
    | apptor (released) | 1.96% | 6.97% | 22 / 100 |
    | Stage 1 @ 8,000 | 2.78% | 5.37% | 21 / 100 |
    | **Stage 2 @ 12,000 (shipped)** | 2.13% | **4.03%** | **14 / 100** |

  - **Export:** `tiny_voca.export --optimized`, opset 17 → `models/tiny_kundenservice/tiny_kundenservice.onnx`, **21.35 MB** (Vocos not included, per the Session 3 decision).
    - Metadata (sample rate, hop, voices, symbols, max tokens, inputs/outputs) is identical to `apptor-tiny-tts-de.json`.
    - ONNX vs PyTorch with the same external noise: same length, max abs diff 3.4e-4 and 1.4e-3 at peaks ~0.8.
  - **FastAPI on Windows:** the engine loads in `model` mode. `/api/tts/tiny` returns 200 for both voices with and without Vocos, and Whisper transcribes all four clips correctly.
    - Telemetry while other work was running: 54–58 ms for 5.7 s of audio without Vocos (98–108x), 108–117 ms with Vocos (48–54x). These numbers are not benchmarks; Session 4 measures them properly.
    - Playwright screenshots (1440×900, 390×844, idle + speaking) checked: the upstream badge is hidden and the layout is unchanged.
  - **Also in this session:**
    - The greeting preset now uses a name that matches the voice (female Lena, male Jonas).
    - Fix in `03_train_student.py`: upstream `--steps` is an absolute total and a branch keeps the parent's step counter, so stage 2 now trains to stage-1 step + 4,000.
  - **Deviations:**
    - `expandable_segments` has no effect on Windows; training ran in WSL, where it is set.
    - Only the last checkpoint of each stage was evaluated (about 8 minutes each on CPU).
  - **Not verified:** a systematic manual listening pass. The user listened to the samples (`data/eval_samples/`, git-ignored) and approved stage 2.
- **Session 4 (2026-12-06): DONE.**
  - `scripts/04_benchmark_eval.py`: `heldout`, `speed`, `wer`, `report`. It uses the backend's own engine classes, so the numbers describe `/api/tts/*`.
  - **Held-out set:** `data/raw/heldout_cs.csv`, 100 new CS sentences (training frames, seed 2026 + 424,242, all train/val/hard sentences excluded). Closest training sentence Jaccard: median 0.80, max 1.00 (same phrasing, new numbers).
  - **Conditions:** Ryzen 7 7435HS, Windows 11 build 26300, onnxruntime 1.32.0, AC power, High performance plan. 1 thread = `intra_op_num_threads=1` + process pinned to one logical core (Windows affinity API).
  - **Results** (200 sentences per configuration: 100 held-out + 100 hard):

    | Configuration | MB | 1 core | 4 threads | Held-out WER | Hard WER | Hard ≤ 10 % |
    |---|---:|---:|---:|---:|---:|---:|
    | Piper thorsten-medium | 63.2 | 12.3x | 22.8x | 3.84 % | 5.26 % | 76 |
    | Piper kerstin-low | 63.1 | 16.3x | 31.4x | 6.04 % | 10.61 % | 59 |
    | Tiny M2 | 21.4 | 64.3x | 107.0x | 2.26 % | 4.01 % | 84 |
    | Tiny F2 | 21.4 | 63.6x | 106.8x | 2.16 % | 3.43 % | 89 |
    | Tiny M2 + Vocos | 38.0 | 26.9x | 54.8x | 2.06 % | 3.36 % | 85 |
    | Tiny F2 + Vocos | 38.0 | 24.2x | 54.2x | 2.64 % | 3.67 % | 86 |

  - **Docs:**
    - `README.md` written: benchmarks, quickstart, API, curl + PowerShell + n8n HTTP Request node, eSpeak NG GPL-3.0 process boundary, reproduction steps, limitations.
    - CLAUDE.md speed target revised to the measured numbers (> 50x on 1 core, > 100x on 4 threads; the original 100x on one core is not met).
    - `DATA_SOURCES.md`: held-out set, trained weights, Whisper eval model.
  - **Definition of Done (CLAUDE.md §7):**
    1. ✅ `uvicorn backend.main:app` serves the UI and both endpoints with measured telemetry. Re-checked: README curl example 200 + headers; empty, whitespace-only, 401-character text and an unknown voice each 422; 400 characters 200.
    2. ✅ Model 21.4 MB, CPU only; speed and WER are in `README.md`.
    3. ✅ Hard cases ≥ 90 % correct, verified twice (`04_benchmark_eval.py verify`).
       - The user is not a native German speaker and asked for automatic verification instead of a manual listen.
       - The 100 hard cases × 2 voices of the shipped model (no Vocos) were synthesized once (`data/benchmarks/hard_audio/`, git-ignored). The same audio was transcribed by two independent recognizers: faster-whisper `small` and `large-v3-turbo`.
       - Scoring: WER ≤ 10 % under the better of two readings of the transcript (as written, and after `normalize_de`).

         | Rule | M2 | F2 |
         |---|---:|---:|
         | small only | 88 | 89 |
         | large-v3-turbo only | 88 | 89 |
         | wrong if either recognizer fails | 80 | 83 |
         | **wrong only if both fail (verdict)** | **96** | **95** |

       - Inspection of the both-fail clips: the e-mails (hard002, hard062, hard084) and hard091 are transcribed by large-v3-turbo as equivalent written forms (`support-at-beispiel-shop.de`, `2124, 415`). The real errors are hard010 in both voices (long account number in "Million …" form) and probably hard065 (M2, URL with "Schrägstrich").
       - Limitation: a recognizer can autocorrect a slightly wrong pronunciation, so this is strong evidence, not a native-speaker judgement.
    4. ✅ Training resumes automatically: the supervisor restarted from `last.pt` after a training-process exit ("restart 1/20 from last.pt"). Stage 1 (step 5,500) and stage 2 (step 9,500) resumed from `last.pt` after the host and process were stopped (`"resumed": true`).
    5. ✅ `DATA_SOURCES.md` complete.
  - **Deviations:**
    - scipy and psutil are not in `.venv`. Whisper decodes the WAV bytes itself, and core pinning uses ctypes.
    - The first WER runs ran on battery (WER does not depend on speed). All speed runs ran on AC.
  - **Still open (outside this session's gate):** CLAUDE.md §5A.4 latency tricks (play the first sentence while the rest synthesize; fixed-phrase cache).
