# Upstream gap report (Session 0)

Date: 2026-12-02 · Machine: AMD Ryzen laptop (family 25 model 68), Windows 11, Python 3.11 `.venv`, CPU only.
This is the Session 0 exit-gate report. The longer narrative, with the per-category tables and the follow-up run behind our normalizer, is in [`MILESTONE0_REPORT.md`](MILESTONE0_REPORT.md).

## 1. Sources

| Source | Local path | License |
|---|---|---|
| `n4ze3m/tiny-voca` (GitHub, commit `789f433`) | `upstream/tiny-voca/` | Apache-2.0 code and weights; CC BY 4.0 dataset |
| `apptor/apptor-tiny-tts` (Hugging Face) | `upstream/apptor-tiny-tts/` | Apache-2.0; Vocos files MIT |

`upstream/` is listed in `.gitignore`.

## 2. Verified upstream config and tensor shapes

The values below were read directly with ONNX Runtime 1.32.0 and from `apptor-tiny-tts-de.json`. Nothing here is copied from documentation.

**Config (`apptor-tiny-tts-de.json`)**

| Key | Value |
|---|---|
| `sample_rate` | **24000** |
| `hop` | 256 (10.67 ms per frame) |
| `voices` | `F2`, `M2` |
| `symbols` | **67**: 5 specials (`<pad> <bos> <eos> <sp> <unk>`), 12 punctuation marks, 26 consonants, 24 vowels and diphthongs |
| `max_tokens` / `max_frames` | 512 / 3000 (about 32 s) |
| `step` | 82044 (training steps of the released model) |
| `frontend` | `espeak` (the model was trained on eSpeak NG `de` phonemes; at run time `apptor-g2p-de.onnx` reproduces them) |

**ONNX graphs**

| File | Size | Inputs | Outputs |
|---|---:|---|---|
| `apptor-tiny-tts-de.onnx` | 21.38 MB | `tokens` int64 [1, T], `stress` int64 [1, T], `voice` int64 [1], `speed` float [1], `pitch_shift` float [1], `pitch_range` float [1] | `audio` float [1, S], `durations` int64 [1, T] |
| `apptor-g2p-de.onnx` | 12.36 MB | `chars` int64 [1, L] | `logp` float [1, steps, 179] |
| `apptor-vocos-de.int8.onnx` | 16.66 MB | `audio` float [1, S], `a_real` float [513, 1, 1024], `a_imag` float [513, 1, 1024], `synth` float [1026, 1, 1024] | `output` float [1, S'] |
| `apptor-tiny-tts-vocos-de.pt` | 54.37 MB | (PyTorch Vocos weights, not used at run time) | |

The Vocos graph takes fixed STFT/ISTFT basis matrices as inputs (n_fft 1024, 513 bins). These matrices are built by `speak.py` and are not stored in the ONNX file.

**Architecture (tiny-voca, also used by apptor).** About 4.5M parameters in a FastSpeech-2-style model. Phoneme, stress and voice embeddings feed a 4-block text encoder, followed by a duration and pause predictor. Frame transformer A (2 blocks) predicts pitch, voicing and energy, and frame transformer B (5 blocks) predicts filter cepstra. The waveform comes from a source-filter head (pulse train plus noise, 25,862 parameters), so the model has no neural vocoder of its own. Vocos is an optional post-filter.

**Training entry points (`upstream/tiny-voca`).** The pipeline runs `prepare` (24 kHz audio to `.pt` features; imports `fcntl`, so Linux only), then `annotate` (wav2vec2 espeak forced alignment on GPU), `train`, `evaluate` (Whisper WER) and `export` (ONNX opset 17). Defaults: 100k steps, `--batch-frames 9000`, AdamW at lr 3e-4 with 1k warm-up steps, GAN loss from step 8000, `--save-every 1000`. Stage 2 continues training with `--init-from` plus `--new-data`.

## 3. Discrepancies with CLAUDE.md

Under CLAUDE.md §0 the upstream values win wherever the two disagree. The user still has to decide items 1, 2 and 4.

| # | CLAUDE.md says | Upstream / measured | Impact |
|---|---|---|---|
| 1 | > 100x real time on one core, about 270x overall | **30.0x** on 1 thread and **44.3x** on 4 threads, without Vocos (measured). The apptor card says about 40x; no upstream document mentions 270x. | The speed target is not supported. **Decision needed.** |
| 2 | Model < 25 MB, Vocos optional | TTS 21.38 MB; + Vocos = 38.0 MB; + G2P = 50.4 MB. Vocos roughly halves the speed (26.0x on 4 threads). | The size budget only fits without Vocos (and without counting G2P). **Decision needed.** |
| 3 | Persistent eSpeak NG process at run time (§5A.2) | apptor replaced eSpeak at run time with the Apache-2.0 G2P ONNX model. eSpeak is still needed for training phonemes and alignment. | The GPL boundary matters mainly for training, or for Piper's in-process eSpeak. |
| 4 | Stage 2 continues training the released German model | apptor releases **only ONNX** (plus the Vocos `.pt`): no tiny-voca checkpoint and no German training code. | `--init-from` is not possible. Options: ask the author for the checkpoint, rebuild the weights from the ONNX file (risky), or train German from scratch (about 10 h on a 3090; longer on the 4060). **Decision needed.** |
| 5 | Mixed precision + gradient accumulation (§5B.6) | The waveform head forces fp32, batches are built by frame budget, and the loader caches every clip in RAM. | All three need patches to the upstream code, not just flags. |
| 6 | Drop clips > 10 s | Upstream allows up to 3000 frames (about 32 s) and raises an error on longer rows. | Filter during data preparation (Session 2), not in the loader. |
| 7 | 24 kHz | 24000 Hz confirmed. Piper thorsten-medium uses 22.05 kHz (baseline only). | No conflict. |
| 8 | Dataset about 4,500 clips | Upstream recipe: Qwen3-TTS 1.7B Base voice clones, Whisper screening at **15%** WER | CLAUDE.md uses a stricter 10% filter, which is kept. |

## 4. 30-sentence failure baseline (`data/baseline_30/`)

The released model with its own (upstream) normalizer, voice M2, Vocos on: one clip per sentence, with categories covering greetings, *Sie*-form phrasing, empathy, holds, goodbyes, tickets, orders, customer numbers, prices, dates, times, phone numbers, email, URL, service terms, abbreviations and mixed codes. The clips were produced by `scripts/00_run_upstream.py --whisper` and copied and audited by `scripts/00_audit_baseline.py`. Per-clip results are in `data/baseline_30/audit.csv`.

**Audit result: PASS.**
- All 30 files are 24000 Hz, mono, 16-bit PCM.
- No file is empty or clipped.
- RMS levels are -15.8 to -19.0 dBFS.
- Total audio is 132.7 s.
- Leading silence is 90–250 ms and trailing silence 0–40 ms (below -45 dBFS). This is relevant for the trimming step in Session 2.

**Whisper (`faster-whisper small`, CPU int8).** Mean WER is **17.4%**, and 12 of 30 clips are above the 10% threshold. All conversational categories (greeting, formal, empathy, hold, goodbye, service terms) score 0–8%.

| Clip | WER | Failure | Cause |
|---|---:|---|---|
| s21 phone `0800 123 4567` | 73% | read as "achthundert hundertdreiundzwanzig viertausend…" | front end: phone numbers not read digit by digit |
| s12 order `4821-337` | 60% | read as cardinals | front end: codes |
| s29 mixed `DE123456789`, `Nr. 3` | 58% | tracking code read as "…Millionen…" | front end |
| s09 ticket `#482` | 50% | "#vierhundertzweiundachtzig" | front end: `#` kept, number read as a cardinal |
| s24 url `www.beispiel-shop.de/tracking` | 40% | not spelled out | front end |
| s19 time `15:30 Uhr` | 38% | "Rückruftermin" → "Rückruf der Min"; the time itself is normalized correctly ("fünfzehn Uhr dreißig") | acoustic + scoring |
| s22 phone `+49 30 1234567` | 33% | read as a large number | front end |
| s20 time `Mo.-Fr. 8:00` | 31% | "Fr." → "Frau"; "Hotline" → "Rotlinie" | front end + acoustic |
| s23 email | 30% | `@` address not spelled out | front end |
| s13 customer `KD-2024-118` | 25% | "KD-zweitausend…" | front end |
| s28 abbrev `z. B.`, `inkl.` | 25% | "Lieferschein" → "Lieverschein"; Whisper writes "ZB" | acoustic + scoring |
| s10 ticket `7 3 9 1 5` | 15% | spoken digit by digit correctly; Whisper writes "73915" | scoring only |

**Conclusion.** Nearly every failure comes from text normalization, not from the acoustic model. Our normalizer (`backend/phonemizer_worker.py`, 39 hard-case tests) brings the same 30 sentences down to **6.8%** mean WER with Vocos (`data/upstream_eval_ours/`, measured). Remaining issues to confirm by listening: "Support" → "Subort", "Rückruftermin", "IBAN" → "eben", "abgebucht" → "abgebohnt".

**Scoring caveat.** Whisper writes codes as digits, which the WER normalizer reads back as cardinals, so correctly spoken codes can still count as errors. Session 4 should score code tokens digit by digit.

## 5. Not verified in Session 0

- No manual listening pass was done; the acoustic issues above come from Whisper transcripts only.
- Upstream scores with Whisper large-v3-turbo; we used `small`.
- Training code was read but not run (it needs WSL2, Session 3).
