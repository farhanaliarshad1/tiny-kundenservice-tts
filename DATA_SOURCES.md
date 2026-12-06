# Data sources and provenance

Everything used to build the Tiny-Kundenservice DE dataset, with licenses (CLAUDE.md §5D.13).
Code and weights target **Apache-2.0**, like upstream.

## 1. Text

| Set | File | Sentences | Source | License |
|---|---|---:|---|---|
| Customer service (CS) | `data/raw/train_sentences.csv` (`source=project-frames`) | 1,850 | Written for this project in `scripts/01_generate_text.py`: 203 Sie-form frames in 13 categories, filled with fictional slot values | Apache-2.0 (project) |
| Broad German | `data/raw/train_sentences.csv` (`source=common-voice-de-sentence-collector`) | 2,700 | Mozilla Common Voice German [`sentence-collector.txt`](https://github.com/common-voice/common-voice/blob/3acf94e65c97ea1409a070ade72f379e7caea7da/server/data/de/sentence-collector.txt), commit `3acf94e`. Filtered to 6–22 words, no digits, no acronyms, one sentence per 3-word prefix, then sampled with seed 2027 | **CC0-1.0** (`server/data/LICENSE`) |
| Hard cases (held out) | `data/raw/hard_cases.csv` | 100 | Written for this project: 34 separate frames, separate seed | Apache-2.0 (project) |
| Held-out CS benchmark (Session 4) | `data/raw/heldout_cs.csv` | 100 | Same CS frames as training, new seed (2026 + 424,242), every train/val/hard sentence excluded; built by `scripts/04_benchmark_eval.py heldout`. Never synthesized by the teacher or trained on. Closest training sentence (word-set Jaccard): median 0.80, max 1.00, because the frames are shared and digit words come from a small vocabulary (new numbers in known phrasing) | Apache-2.0 (project) |

- **Splits:** 4,327 train / 223 val sentences, split by sentence (seed 2033).
- **Hard cases are never synthesized or trained on.**
  - Exact overlap with train/val: 0.
  - Highest word-set Jaccard similarity to any training sentence: 0.61. The generator aborts at 0.8 or above.
  - `02_synthesize_data.py` refuses to run if a hard case appears in the training text.
- **CS categories:** greeting, identification, order tracking, returns/refunds, complaint/defect, billing/payment, appointment, contact info, account/contract, empathy, hold/escalation, clarification, goodbye. Counts are in `data/raw/text_stats.json`.
- **Fictional data:**
  - All names are common German first and last names, not real persons.
  - Domains are `beispiel-shop.de`, `musterhandel.de`, `mein-kundenkonto.de` and `service-beispiel.de`.
  - Phone, order, ticket and customer numbers are random.
- **Normalization fix (2026-12-03):** a phone number after the word *Nummer* had been read with only its area code digit by digit (`0800 702 2047` → "null acht null null siebenhundertzwei zweitausend…"). After the fix the code rule leaves such numbers to the phone rule, which reads every group digit by digit. The 30 affected training sentences were corrected in place and re-synthesized. Hard cases were unaffected, and regression tests were added to `tests/test_normalize_de.py`.
- **Normalization:** every sentence is passed through `backend/phonemizer_worker.normalize_de` before synthesis. Column `text` is exactly what the teacher read; column `text_raw` keeps the written form. The generator fails if any digit or symbol survives normalization.

## 2. Teacher models (audio generation)

| Model | Use | License |
|---|---|---|
| [`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | Creates the two reference voices from text descriptions | Apache-2.0 |
| [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Clones those voices for every sentence | Apache-2.0 |
| `qwen-tts` 0.1.1 (PyPI) | Inference package | Apache-2.0 |
| [`Systran/faster-whisper-small`](https://huggingface.co/Systran/faster-whisper-small) via `faster-whisper` 1.2.1 | Screening transcripts | MIT |

- **The voices are synthetic** and were designed from text descriptions only. They are not recordings or imitations of any real person.
- The descriptions, seeds, reference text and chosen candidate are in `data/teacher/references/voices.json`.
- The reference clips are `data/teacher/references/female.wav` and `male.wav`, each with 0% Whisper WER.
- This is the same recipe as upstream tiny-voca (VoiceDesign references, cloned with Base).
- Generation ran locally on an RTX 4060 Laptop GPU (8 GB), in a separate `.venv-teacher` environment (PyTorch 2.7.1 + CUDA 12.6, bf16, SDPA attention).
- Batching: the benchmark measured VRAM peaks of 6.24 GB at batch 4, 7.25 GB at batch 6 and 7.86 GB at batch 8. The full run used length-aware dynamic batches (at most 846 padded characters, at most 6 clips). Its measured VRAM peak was 7.58 GB.

## 3. Audio processing and filtering (`scripts/02_synthesize_data.py`)

1. One voice per sentence, alternating female/male (`--voice-mode alternate`, CLAUDE.md §5C.9: about 4,500 clips). Upstream reads every sentence in both voices; `--voice-mode both` does that.
2. Resample to **24,000 Hz** (upstream `apptor-tiny-tts-de.json`), peak-normalize to 0.95, trim leading and trailing audio whose 10 ms RMS is below **-45 dBFS** (20 ms margin kept), and write **16-bit PCM mono WAV**.
3. Reject clips that are empty, **longer than 10 s**, or have an implausible speaking rate.
4. Transcribe with faster-whisper `small` (German, CPU int8) and reject clips with **WER > 10%**.
   - WER is computed after both sides pass through `normalize_de`.
   - Whisper's ways of writing digits, codes, `@` and URLs are mapped back to the spoken form.
   - Spelling variants of the same word (character similarity ≥ 0.8, e.g. *Willy/Willi*) count as matches.
   - Whisper often glues a spelled address into one token (`supportatmusterhandel.de`, `meinbindesstrichkundenkonto`). Such a token is split when it is exactly a sequence of reference words. The clip is scored with and without this split, and the better reading counts, so the split can fix a tokenization miss but never add an error.
   - Short-grouped phone numbers in Whisper's output (`0 800 262 9779`) are read digit by digit when the reference spells them that way.
   - These last two rules were added on 2026-12-03, after the full run. All 4,520 existing clips were re-scored with them from their stored Whisper transcripts (the audio was not re-transcribed): 76 rejected clips now pass, and no accepted clip fails.
5. Reject any clip whose **sequence of spoken digits** differs from the text, even under 10% WER: a wrong digit in a customer number is a critical error.
6. Rejected clips get one retry with a new seed; clips that fail twice are dropped.
   - They are listed in `data/processed/rejected.jsonl`, with audio in `rejected_wavs/` for listening audits.

## 4. Result

Final state 2026-12-03. The figures come from `data/processed/drop_report.json` and were re-checked against the WAV files with a separate script.

History of the run:
- The main run took 611.7 min of generation (resumed once after an interruption, generation RTF 0.49, VRAM peak 7.58 GB) and gave 4,255 accepted clips.
- Then, as described in §1 and §3, the scorer fix recovered 76 rejected clips, and the 30 corrected phone-number sentences were re-synthesized: 7.6 min, VRAM peak 6.22 GB, batch 4, all 30 accepted.

| | Value |
|---|---:|
| Clips attempted | 4,550 |
| Accepted | **4,350** (customer service 1,761, broad 2,589) |
| Dropped after retry | 200 (4.4%): 193 WER > 10%, 7 wrong digit sequence |
| Audio accepted | 4.390 h, longest clip 9.35 s, none over 10 s |
| Format | all 24,000 Hz, mono, 16-bit PCM; no missing files |
| Voices | female 2,167, male 2,183 |
| Splits | train 4,137, val 213 (no sentence in both) |
| Mean Whisper WER of accepted clips | 0.38% (max 10.0%) |
| Hard-case leakage | 0 of 100 |
| Text check | every `text` equals `normalize_de(text_raw)` with the current normalizer |

Dropped clips by category:

| Category | Accepted | Dropped | Rate |
|---|---:|---:|---:|
| account_contract | 114 | 13 | 10.2% |
| contact_info | 128 | 14 | 9.9% |
| order_tracking | 235 | 24 (4 digits) | 9.3% |
| identification | 103 | 10 | 8.8% |
| returns_refunds | 195 | 11 (2 digits) | 5.3% |
| billing_payment | 200 | 9 | 4.3% |
| hold_escalation | 67 | 3 | 4.3% |
| broad (Common Voice) | 2,589 | 111 | 4.1% |
| complaint_defect | 174 | 4 | 2.2% |
| appointment | 186 | 1 (digits) | 0.5% |
| clarification, empathy, goodbye, greeting | 78, 81, 63, 137 | 0 | 0% |

The total is 150 short of the ~4,500 target, because clips that failed twice are dropped rather than replaced. The customer-service minimum of 1,700 (CLAUDE.md §5C.9) is met.

## 5. Other components

| Component | License | Note |
|---|---|---|
| eSpeak NG (via `piper-tts` 1.8.0) | GPL-3.0 | Runs only as a separate process (`backend/espeak_server.py`); never linked into model code |
| apptor-tiny-tts German model, G2P | Apache-2.0 | Upstream baseline (`upstream/`, not redistributed) |
| apptor Vocos (`apptor-vocos-de.int8.onnx`) | MIT | Optional post-filter |
| tiny-voca (n4ze3m) | Apache-2.0 (code, weights) | Architecture and training recipe |
| **Tiny-Kundenservice DE weights** (`models/tiny_kundenservice/tiny_kundenservice.onnx`) | Apache-2.0 | Fine-tuned from the apptor German weights (Apache-2.0) on the synthetic Qwen3-TTS data above (Apache-2.0 teacher). Uses the apptor G2P (Apache-2.0) at inference, not eSpeak NG |
| faster-whisper `small` (Systran, MIT) | MIT | Evaluation only (Session 3 eval, Session 4 benchmark) |
| Piper `de_DE-thorsten-medium`, `de_DE-kerstin-low` | see the voices' model cards | Baseline only |
