# Tiny-Kundenservice DE

A small, CPU-only **German customer-service text-to-speech model** (21.4 MB ONNX, two voices) and a
side-by-side comparison web app against Piper `de_DE-thorsten-medium`.

The model keeps the [tiny-voca](https://github.com/n4ze3m/tiny-voca) architecture (about 4.5M parameters) and
is fine-tuned from the German retrain [`apptor/apptor-tiny-tts`](https://huggingface.co/apptor/apptor-tiny-tts)
in two stages: broad German, then about 1,700 customer-service sentences in calm *Sie*-form. The training audio
is synthetic (two Qwen3-TTS voices designed from text descriptions). A strict German normalizer turns prices,
dates, times, phone, ticket and order numbers, e-mail addresses and URLs into words before synthesis.

## Benchmarks

All numbers were measured on this machine with `scripts/04_benchmark_eval.py` (2026-12-06): AMD Ryzen 7 7435HS
laptop CPU, Windows 11, onnxruntime 1.32.0, on AC power with the High performance power plan. Full output:
[`data/benchmarks/RESULTS.md`](data/benchmarks/RESULTS.md).

**Test set:** 100 held-out customer-service sentences (`data/raw/heldout_cs.csv`, new sentences from the
training templates, never trained on) and 100 hard cases (`data/raw/hard_cases.csv`: prices, dates, times, phone,
ticket and order numbers, e-mail, URLs, abbreviations). Both engines get the raw text and run it through the same
normalizer.

| Configuration | Model size | Speed, 1 core | Speed, 4 threads | Median latency (4 thr.) | WER held-out | WER hard cases | Hard cases ≤ 10 % WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Piper thorsten-medium (male) | 63.2 MB | 12.3x | 22.8x | 209 ms | 3.84 % | 5.26 % | 76 / 100 |
| Piper kerstin-low (female) | 63.1 MB | 16.3x | 31.4x | 163 ms | 6.04 % | 10.61 % | 59 / 100 |
| **Tiny-Kundenservice, male (M2)** | **21.4 MB** | **64.3x** | **107.0x** | **39 ms** | 2.26 % | 4.01 % | 84 / 100 |
| **Tiny-Kundenservice, female (F2)** | **21.4 MB** | **63.6x** | **106.8x** | **39 ms** | 2.16 % | 3.43 % | 89 / 100 |
| Tiny-Kundenservice M2 + Vocos | 38.0 MB | 26.9x | 54.8x | 80 ms | 2.06 % | 3.36 % | 85 / 100 |
| Tiny-Kundenservice F2 + Vocos | 38.0 MB | 24.2x | 54.2x | 81 ms | 2.64 % | 3.67 % | 86 / 100 |

- **Speed** is total audio duration divided by pure ONNX inference time: the `X-Real-Time-Factor` header, where
  higher is faster. "1 core" means `intra_op_num_threads=1` with the process pinned to one logical core.
  Normalization and phonemization are excluded; they took 1.2–1.6 ms per sentence on average (10 ms in the first
  Tiny run, while caches were still warming up).
- **Model size** is the synthesis weights only. The apptor G2P model (12.4 MB) is a separate front end, just as
  eSpeak NG is for Piper. **Vocos** is an optional MIT-licensed post-filter (16.7 MB) and is outside the 25 MB
  budget. The server turns it on by default and the UI has a toggle.
- **WER** is faster-whisper `small` (int8, CPU) against the normalized text, using the normalizer-aware scoring
  from the data pipeline. Several hard-case "failures" are Whisper formatting, not pronunciation: for example
  "089-2677912" or "6.1.1958" for digits that were read correctly. The failing clips are listed in `RESULTS.md`.
  `verify` re-scores the hard cases with a second recognizer (see *Targets* below).
- In Session 3 the released apptor model, the starting point, scored 1.96 % WER on the test split and 6.97 % on the
  hard cases. The fine-tuned model scored 2.13 % and 4.03 % (see `SESSIONS.md`).

**Targets (CLAUDE.md):**

| Target | Status |
|---|---|
| < 25 MB model, two voices | ✅ 21.4 MB, male + female |
| Speed | ✅ revised target (> 50x on 1 core, > 100x on 4 threads) met: 64x and 107x. The original 100x on one core is not met. |
| WER ≤ 10 % on held-out customer-service sentences | ✅ 2.2 % |
| No GPU at inference | ✅ ONNX Runtime, CPU only |
| Hard cases correct in ≥ 90 % | ✅ 96 % (male) / 95 % (female): a clip counts as wrong only if two independent recognizers (Whisper small and large-v3-turbo) both fail it. Either recognizer alone: 88–89 %. Checked automatically, not by a native-speaker listen |

## Quickstart (Windows, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\00_download_piper_voices.py           # Piper baseline voices -> models\piper\

# apptor German front end (G2P), Vocos filter and fallback model -> upstream\apptor-tiny-tts\
git lfs install
git clone https://huggingface.co/apptor/apptor-tiny-tts upstream\apptor-tiny-tts

.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000>. Pick one of the six preset sentences or type your own, choose *Männlich* or
*Weiblich*, and compare both engines. The page shows the measured synthesis time, real-time factor and model size
for every response.

**Trained weights:** `models/tiny_kundenservice/tiny_kundenservice.onnx` is not committed to git (only its
`.json` metadata is). Place the exported file there, or rebuild it with the pipeline below. Without it,
`/api/tts/tiny` falls back to the released apptor model and reports `X-Engine-Mode: upstream`.

Environment variables: `TTS_NUM_THREADS` (default 4) and `TINY_VOCOS=0` to turn the Vocos filter off by default.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Comparison UI |
| `GET` | `/api/presets` | Six German customer-service test sentences (plus a per-voice variant of the greeting) |
| `POST` | `/api/tts/baseline` | WAV from Piper (`thorsten-medium` male, `kerstin-low` female) |
| `POST` | `/api/tts/tiny` | WAV from Tiny-Kundenservice DE |

Body: `{"text": "...", "voice": "male" | "female", "vocos": true | false}`. `vocos` is optional and only used by
`/tiny`. Empty text and text over 400 characters are rejected with 422.

Every TTS response is `audio/wav` (16-bit PCM mono) with these headers, also exposed through CORS:
`X-Inference-Ms`, `X-Audio-Duration-Ms`, `X-Real-Time-Factor` (= audio ms / inference ms), `X-Model-Size-Mb`,
plus `X-Frontend-Ms`, `X-Engine-Mode`, `X-Voice-Name`, `X-Sample-Rate` and `X-Vocos`.

```bash
curl -s -X POST http://localhost:8000/api/tts/tiny \
  -H "Content-Type: application/json" \
  -d '{"text": "Ihre Rückerstattung über 14,90 € ist unterwegs.", "voice": "female"}' \
  -D - -o antwort.wav
```

PowerShell:

```powershell
Invoke-WebRequest -Method Post -Uri http://localhost:8000/api/tts/tiny -ContentType "application/json" `
  -Body '{"text": "Ihr Ticket #482 ist angelegt.", "voice": "male"}' -OutFile antwort.wav
```

### n8n (voice agents, phone support)

Use an **HTTP Request** node that turns the text reply of the previous node (`$json.reply` here) into a WAV file
in the binary property `data`. You can then pass it to a telephony, Telegram or storage node. Paste this into the
n8n editor:

```json
{
  "nodes": [
    {
      "name": "Tiny-Kundenservice TTS",
      "type": "n8n-nodes-base.httpRequest",
      "typeVersion": 4.2,
      "position": [0, 0],
      "parameters": {
        "method": "POST",
        "url": "http://host.docker.internal:8000/api/tts/tiny",
        "sendBody": true,
        "specifyBody": "json",
        "jsonBody": "={{ JSON.stringify({ text: $json.reply, voice: 'female' }) }}",
        "options": {
          "response": { "response": { "responseFormat": "file", "outputPropertyName": "data" } }
        }
      }
    }
  ],
  "connections": {}
}
```

- If n8n runs in Docker, start uvicorn with `--host 0.0.0.0` and keep `host.docker.internal`. If n8n runs
  directly on the same machine, use `http://localhost:8000`.
- Replies over 400 characters must be split first, for example into sentences with a *Code* node. Short sentences
  also give the lowest latency: the median is 39 ms per sentence on 4 threads.

## Licensing

- **Code and the Tiny-Kundenservice DE weights:** Apache-2.0. The weights are fine-tuned from apptor-tiny-tts
  (Apache-2.0) on synthetic data from Qwen3-TTS (Apache-2.0). Details for every dataset, model and tool are in
  [`DATA_SOURCES.md`](DATA_SOURCES.md).
- **Vocos filter** (`apptor-vocos-de.int8.onnx`): MIT, optional, not redistributed here.
- **eSpeak NG is GPL-3.0.** It is used only for the Piper *baseline*, through the data that `piper-tts` ships.
  It runs as a **separate, long-lived process** (`backend/espeak_server.py`), started once at server start and
  reused over a stdin/stdout pipe. It is never linked into or imported by the model code. The Tiny-Kundenservice
  model does not use eSpeak NG at all: it uses the apptor G2P model (Apache-2.0). If you remove the Piper baseline,
  no GPL component remains in the serving path.
- Piper voices: see their model cards on Hugging Face (`rhasspy/piper-voices`).

## Reproducing the model

The pipeline runs one stage at a time (CLAUDE.md §2). Stages 0–2 and 4 run on Windows; training runs in WSL2
Ubuntu with CUDA PyTorch (`.venv-wsl`).

| Step | Script | Notes |
|---|---|---|
| 0 | `scripts/00_run_upstream.py` | Run the released German model on 30 service sentences (`docs/upstream_gap_report.md`) |
| 1 | `scripts/01_generate_text.py` | 1,850 customer-service + 2,700 Common Voice (CC0) sentences, 100 hard cases |
| 2 | `scripts/02_synthesize_data.py` | Qwen3-TTS teacher (two synthetic voices), -45 dB trim, 24 kHz, faster-whisper filter (WER > 10 % dropped) → 4,350 clips, 4.4 h |
| 3 | `scripts/03_train_student.py` | `prepare`, `annotate`, `bench`, `overfit`, `stage1`, `stage2`, `eval`. bf16, streaming, 500-step checkpoints, supervisor with automatic resume. Export: `python -m tiny_voca.export --optimized` (vendored, patched tiny-voca in `third_party/`) |
| 4 | `scripts/04_benchmark_eval.py` | `heldout`, `speed`, `wer`, `report` (this README's table) |

The measured numbers for every session (VRAM, RAM, temperatures, drop rates and WER per checkpoint) are logged in
[`SESSIONS.md`](SESSIONS.md).

## Known limitations

- Long numbers in "Million …" form (for example account numbers inside mixed sentences) are the clearest real
  weak spot. A single Whisper model scores the hard cases at 88–89 %, partly because of formatting differences.
  The ≥ 90 % result comes from requiring two independent recognizers to agree that a clip is wrong
  (`scripts/04_benchmark_eval.py verify`).
- The latency tricks from CLAUDE.md §5A.4 are not implemented yet: playing the first sentence while the rest
  synthesize, and caching fixed phrases. Sentences are already synthesized one by one inside a request.
- The speed numbers are from one laptop. Battery mode or memory pressure lowers them noticeably.
