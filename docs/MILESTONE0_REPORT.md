# Milestone 0 — Upstream run and gap report

Date: 2026-12-02 · Machine: AMD Ryzen laptop (family 25 model 68), Windows 11, Python 3.11 `.venv`, CPU only.
Script: `scripts/00_run_upstream.py` · Raw results: `data/upstream_eval/` (`results.csv`, `normalization.csv`, `summary.json`, 120 WAVs in `wav/`).

## 1. What was cloned

| Source | Where | License | What it contains |
|---|---|---|---|
| `n4ze3m/tiny-voca` (GitHub, commit `789f433`) | `upstream/tiny-voca/` | Apache-2.0 (code, weights), CC BY 4.0 (dataset) | Full English recipe: prepare, annotate, train, evaluate, export |
| `apptor/apptor-tiny-tts` (Hugging Face) | `upstream/apptor-tiny-tts/` | Apache-2.0; Vocos files MIT | **Inference only**: German TTS ONNX, G2P ONNX, Vocos (int8 ONNX + `.pt`), German text front end (`tinyvoca/`), `speak.py` |

## 2. Measured on this machine (30 sentences, 132.8 s of audio, median of 3 runs, voice M2)

| Setup | 1 thread | 4 threads |
|---|---:|---:|
| TTS model only (no Vocos) | **30.0x** real time | **44.3x** real time |
| TTS + Vocos | 14.5x | 26.0x |

Vocos takes about as long as the TTS model itself, so it roughly halves the speed.

| File | Size |
|---|---:|
| `apptor-tiny-tts-de.onnx` (TTS) | 21.38 MB |
| `apptor-g2p-de.onnx` (letters → phonemes) | 12.36 MB |
| `apptor-vocos-de.int8.onnx` (optional sound filter) | 16.66 MB |

Whisper check (`faster-whisper small`, CPU int8; reference and transcript both passed through our normalizer):

| Category | Mean WER (with Vocos, both voices) |
|---|---:|
| greeting, formal, empathy, hold, goodbye, service terms | **0–3%** |
| prices, dates | 3–5% |
| ticket, customer, abbreviations | 22–25% |
| order, time, email, mixed codes, URL | 28–35% |
| phone numbers | **55%** |
| **All 30 sentences** | **16.2% (with Vocos), 15.8% (without Vocos)** |

No phoneme fell outside the 67-symbol inventory (`unknown_phones` is empty for every clip). Not measured: a manual listening pass, and Whisper large-v3-turbo (upstream's scorer).

## 3. Failures and their cause

The conversational sentences are already fine. **Nearly every failure starts in the text front end (normalization), not in the acoustic model:**

| Input | Upstream reads it as | Problem |
|---|---|---|
| `Support-Ticket #482` | `#vierhundertzweiundachtzig` | Ticket numbers read as one large number, `#` left in |
| `Nummer 48213` | `achtundvierzigtausendzweihundertdreizehn` | Order numbers read as one large number |
| `4821-337`, `KD-2024-118` | `viertausend…-dreihundert…`, `KD-zweitausend…` | Codes not read digit by digit |
| `0800 123 4567` | `achthundert hundertdreiundzwanzig viertausend…` | Phone numbers read as large numbers (WER 73%) |
| `12.03.2026` | `zwölf.drei.zweitausend…` | Numeric dates not handled (only `3. Mai`) |
| `Mo.-Fr.` | `Mo.-Frau` | `Fr.` is always expanded to "Frau" |
| `1.249,00 €` | `eins.zweihundertneunundvierzig Euro` | Thousands separator in prices breaks |
| `DE123456789` | `DE einhundertdreiundzwanzig Millionen…` | Tracking codes |
| `service@beispiel-shop.de`, `www…/tracking` | left as-is | Email addresses and URLs are not spelled out |

Possible acoustic or pronunciation issues seen in the transcripts (still to be confirmed by listening): "Support" → "Subort", "Hotline" → "Rotlinie", "Rückruftermin" → "Rückruf der Min", "Lieferschein" → "Lieverschein".

Our own normalizer (`backend/phonemizer_worker.py`) already fixes most rows in the table above (tickets, orders, codes, numeric dates, `Mo.-Fr.`, `0800…` phone numbers, prices with thousands separators). **It still fails on** `+49 30 1234567` (read as a large number), email addresses, and URLs. Those belong in the hard-case set (CLAUDE.md §5C.8).

**Consequence:** putting our normalizer in front of the upstream model should remove most failures without any training. Milestone 1 should measure that before any data generation starts.

## 4. Upstream architecture (tiny-voca, also used by apptor)

- About 4.5M parameters, built like FastSpeech 2:
  - phoneme, stress and voice embeddings
  - a 4-block text encoder
  - a duration and pause predictor
  - frame transformer A (2 blocks), which predicts pitch, voicing and energy
  - frame transformer B (5 blocks), which predicts filter cepstra
  - a **source-filter waveform head** (a pulse train plus noise, shaped per frame; 25,862 parameters), so there is no neural vocoder.
- 192 channels, 4 heads, rotary positions. Audio is 24 kHz with a hop of 256 (10.7 ms).
- ONNX inputs:
  - `tokens` and `stress`: int64 [1,N]
  - `voice`: int64 [1]
  - `speed`, `pitch_shift`, `pitch_range`: float32 [1]
- ONNX outputs: `audio` (float32 [1,S]) and `durations`.
- Limits: max 512 tokens per call and 3000 frames. Text is split into sentences.
- The German fork uses a **67-symbol** German inventory: 5 specials, 12 punctuation marks, 26 consonants, 24 vowels. English tiny-voca has 76. The model was trained on eSpeak NG `de` phonemes, and at run time the G2P ONNX model reproduces them (98% of held-out words identical, per the model card).

## 5. Training recipe (from `upstream/tiny-voca`)

- **Pipeline:**
  1. `prepare` (parquet/jsonl with `id`, `text`, `voice_id` and 24 kHz `audio` → per-clip `.pt` features)
  2. `annotate` (forced alignment with `facebook/wav2vec2-lv-60-espeak-cv-ft` on GPU in fp16 → `train/validation/test.jsonl`)
  3. `train`
  4. `evaluate` (Whisper WER)
  5. `export` (ONNX opset 17, `--optimized`)
- **Train defaults:**
  - 100k steps, batches by padded frames (`--batch-frames 9000`, max 32 clips), AdamW lr 3e-4 with a 1k warm-up
  - adversarial (GAN) loss from step 8000
  - teacher forcing of pitch, voicing and energy, ramped down over steps 3k–10k
  - saves every 1000 steps (`--save-every`), stops after `--max-seconds 3600` per run, and resumes only with an identical recipe and data (`--resume`)
  - `--init-from` continues from a checkpoint with new data (`--new-data`). This is how stage 2 works.
- **Teacher data upstream:** Qwen3-TTS 1.7B Base, voice clones of two designed voices, bf16 on GPU, batches of 8, Whisper screening at 15% WER.

## 6. Where upstream disagrees with CLAUDE.md (per §0, upstream wins; please decide)

1. **Speed target.** CLAUDE.md asks for more than 100x on one core and quotes about 270x. Measured here: 30x on one core and 44x on four, without Vocos. The apptor card itself says about 40x on four threads, and English tiny-voca says about 70x. No upstream doc in either repo mentions 270x. **The >100x single-core target is not supported by any upstream measurement.**
2. **Size budget vs. Vocos.** The TTS model alone is 21.4 MB (fits under 25 MB). With Vocos the total is 38 MB, and with the G2P model 50 MB. Vocos also halves the speed. Without Vocos the sound is buzzier, which matches the card and is still to be confirmed by listening.
3. **eSpeak at run time (§5A.2).** It is no longer needed: apptor replaced it with the Apache-2.0 G2P model (12.4 MB). eSpeak is still needed for **training-data phonemes and alignment**, since the model was trained on eSpeak output. A separate eSpeak process only matters for training, or if we keep eSpeak for inference instead of the G2P model.
4. **No German training checkpoint.** apptor publishes only ONNX (and the Vocos `.pt`), not a tiny-voca `.pt` checkpoint, and none of its training code. Stage 2 ("continue training the German model on customer-service data") therefore cannot use `--init-from` on the released model. The options are:
   - ask the apptor author for the checkpoint,
   - rebuild the PyTorch weights from the ONNX file (unverified, risky), or
   - train German from scratch (apptor: 82k steps, about 10 h on an RTX 3090; expect longer on a laptop RTX 4060).
5. **Training code vs. §5B.6.**
   - No mixed precision: the waveform head forces fp32.
   - No gradient accumulation: batching is by frame budget (`--batch-frames`).
   - Checkpoints every 1000 steps by default; `--save-every 500` works.
   - The data loader caches every clip in RAM even with `--no-preload`, which is a problem with 2.5–3 GB free.
   - `prepare.py` imports `fcntl`, so it is Linux only, which is consistent with training in WSL.
   - All of these need patches, not just flags.
6. **10 s clip limit.** Upstream allows up to 3000 frames (about 32 s). Filtering to 10 s must happen during data preparation, since training raises an error on over-long rows rather than skipping them.
7. **Sample rate:** 24 kHz, which matches the updated CLAUDE.md. Piper thorsten-medium is 22.05 kHz, and that only matters for the baseline.
8. **Text front end.** CLAUDE.md §5C.8 asks for our own normalizer. The model was trained on apptor's normalization chain, and replacing it changes phoneme statistics only through the number words, so the risk is low. Both normalizers are compared in `normalization.csv`.

## 7. Recommended next steps

1. **Milestone 1 rework:**
   - Wire `apptor-tiny-tts-de.onnx` (with the apptor G2P, behind our normalizer) into `/api/tts/tiny`, with a Vocos on/off switch, and report both speeds.
   - Then re-run this script with our normalizer to measure the WER gain.
   - Fix the `+49` phone, email and URL cases.
2. Decide on items 1, 2 and 4 of section 6 before Milestone 2: the speed target, Vocos and the size budget, and where the stage-2 starting checkpoint comes from.

## 8. Follow-up (session 2, 2026-12-02): upstream model behind our normalizer

`/api/tts/tiny` now runs four steps: `normalize_de` → apptor G2P → `apptor-tiny-tts-de.onnx` → optional Vocos (`"vocos": true|false` in the request, response header `X-Vocos`, server default `TINY_VOCOS=1`). Engine mode `upstream` (the UI shows "Upstream-Modell · nicht nachtrainiert"). The hard-case set `tests/test_normalize_de.py` has 39 cases, all passing (now including `+49` numbers, email and URLs).

Re-run of the 30 sentences with `--normalizer ours` (`data/upstream_eval_ours/`, Whisper small):

| | Upstream normalizer | Our normalizer |
|---|---:|---:|
| Mean WER, with Vocos | 16.2% | **6.8%** |
| Mean WER, without Vocos | 15.8% | **9.7%** |
| Clips above 10% WER (with Vocos) | 25 of 60 | 13 of 60 |

Biggest gains: phone 55→15%, URL 35→9%, mixed codes 32→8%, order 29→7%. Speed is unchanged (30x on 1 thread and 45x on 4 threads without Vocos; 26x on 4 threads with Vocos).

**Scoring caveat:** Whisper writes digit codes as digits ("4821 337", "kd2024118"), and our WER normalizer then reads them back as cardinals. Correctly spoken codes therefore still count as errors; customer numbers even appear to get worse (25→38%) for this reason. Milestone 4 should score code tokens digit by digit.

Remaining real pronunciation issues, still to confirm by listening: "Support" → "Subort", "Rückruftermin" → "Rückruf der Min", "beispiel" inside addresses, "IBAN" → "eben", "abgebucht" → "abgebohnt".
