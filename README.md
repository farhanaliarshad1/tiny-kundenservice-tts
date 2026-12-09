<p align="center">
  <img src="docs/logo.svg" width="120" alt="Tiny-Kundenservice DE logo: a hummingbird">
</p>

<h1 align="center">Tiny-Kundenservice DE</h1>

<p align="center">
  A German customer-service voice in 21.4 MB that runs on a laptop CPU.<br>
  <a href="https://tiny-kundenservice-de.vercel.app"><b>Project page</b></a> · <a href="#demo">Demo</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quickstart">Quickstart</a> · <a href="#api">API</a>
</p>

---

Most small German text-to-speech voices sound like someone reading an audiobook. A support line needs
something different: a calm, polite voice in the *Sie* form that reads prices, dates and order numbers the way
a person would say them on the phone.

Tiny-Kundenservice DE is a small text-to-speech model built for exactly that. It has two voices (male and female),
needs no GPU, and generates speech about 100 times faster than real time on four CPU threads. A comparison web
app plays it next to Piper `de_DE-thorsten-medium`, a well-known open German voice that is three times the size.

The model keeps the [tiny-voca](https://github.com/n4ze3m/tiny-voca) architecture (about 4.5M parameters) and is
fine-tuned from the German retrain [apptor-tiny-tts](https://huggingface.co/apptor/apptor-tiny-tts) in two stages:
first on broad German, then on about 1,850 customer-service sentences. All training audio is synthetic, spoken
by two voices designed with Qwen3-TTS from text descriptions.

Before any text reaches the model, a German normalizer writes out everything a voice could trip over:

| Written | Spoken |
|---|---|
| 14,90 € | vierzehn Euro neunzig |
| 15:30 Uhr | fünfzehn Uhr dreißig |
| Ticket #482 | Ticket Nummer vier acht zwei |
| 0800 702 2047 | null acht null null, sieben null zwei, zwei null vier sieben |

It also handles dates, ordinals, percentages, abbreviations such as *z. B.* and *Nr.*, e-mail addresses and URLs.

## Demo

https://github.com/user-attachments/assets/9fe87a6d-a5ab-408d-b624-876dac0a99a4

Turn the sound on. Piper (left) and Tiny-Kundenservice DE (right) read the same customer-service sentences, one
after the other. At the end I type a sentence with an order number and a price. The numbers under each avatar are
real timings from that request, recorded on a laptop CPU (Ryzen 7 7435HS, 4 threads, on battery).

While a voice is speaking, a caption under its avatar follows along word by word. Prices and order numbers show up
the way you typed them, not spelled out. If you'd rather not see captions, switch them off with the CC button in the
top bar.

You can also watch it on the [project page](https://tiny-kundenservice-de.vercel.app), together with short
audio samples of both voices.

To record it again, start the server and run `scripts/record_demo_video.py`. The video file is also in the repo
at [`docs/demo.mp4`](docs/demo.mp4).

## Benchmarks

Measured with `scripts/04_benchmark_eval.py` on 2026-12-06. The setup was an AMD Ryzen 7 7435HS laptop on
Windows 11 with onnxruntime 1.32.0, plugged in and on the High performance power plan. The full output,
including every failed sentence, is in [`data/benchmarks/RESULTS.md`](data/benchmarks/RESULTS.md).

The test set has two parts, and neither was used in training. The first is 100 held-out customer-service
sentences. The second is 100 hard cases: prices, dates, times, phone numbers, ticket and order numbers, e-mail
addresses, URLs and abbreviations. Both engines get the same raw text and the same normalizer.

| Configuration | Size | 1 core | 4 threads | Median latency | WER held-out | WER hard cases |
|---|---:|---:|---:|---:|---:|---:|
| Piper thorsten-medium (male) | 63.2 MB | 12.3x | 22.8x | 209 ms | 3.84 % | 5.26 % |
| Piper kerstin-low (female) | 63.1 MB | 16.3x | 31.4x | 163 ms | 6.04 % | 10.61 % |
| **Tiny-Kundenservice, male** | **21.4 MB** | **64.3x** | **107.0x** | **39 ms** | 2.26 % | 4.01 % |
| **Tiny-Kundenservice, female** | **21.4 MB** | **63.6x** | **106.8x** | **39 ms** | 2.16 % | 3.43 % |
| Tiny male + Vocos filter | 38.0 MB | 26.9x | 54.8x | 80 ms | 2.06 % | 3.36 % |
| Tiny female + Vocos filter | 38.0 MB | 24.2x | 54.2x | 81 ms | 2.64 % | 3.67 % |

How to read the table:

- **Speed** is seconds of audio produced per second of computing, so 107x means one minute of speech takes about
  0.56 seconds. Only the model itself is timed. Text normalization and pronunciation lookup add about 1.2 to
  1.6 ms per sentence. "1 core" means one thread, with the process pinned to one logical core.
- **Size** counts the voice model only. The pronunciation model (apptor G2P, 12.4 MB) is a separate front end,
  just as eSpeak NG is for Piper. **Vocos** is an optional MIT-licensed filter (16.7 MB) that smooths the sound.
  The server turns it on by default, and the web app has a switch for it.
- **WER** (word error rate) is measured by transcribing the audio with faster-whisper `small` and comparing the
  transcript with the input text. Lower is better.

Some hard-case "errors" come from how Whisper formats its transcript, not from wrong pronunciation. For
example, it writes "6.1.1958" for a case number that was read correctly digit by digit. To separate the two, a
clip counts as wrong only if two independent recognizers (Whisper `small` and `large-v3-turbo`) both fail it.
By that measure, 96 of 100 hard cases are correct for the male voice and 95 for the female voice. Either
recognizer alone gives 88 to 89. Nobody has checked these clips with a native-speaker listen yet.

For comparison, the released apptor model that training started from scored 1.96 % WER on the test sentences
and 6.97 % on the hard cases. After fine-tuning it scores 2.13 % and 4.03 % (Whisper `small`, 20 test sentences
and the same 100 hard cases). General German stayed about the same, and numbers and codes got clearly better.

## Quickstart

Windows, Python 3.11:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\00_download_piper_voices.py

# apptor German front end (G2P), Vocos filter and fallback model
git lfs install
git clone https://huggingface.co/apptor/apptor-tiny-tts upstream\apptor-tiny-tts

.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000>, pick one of the six preset sentences or type your own, choose *Männlich* or
*Weiblich*, and listen to both engines. Every reply shows its measured synthesis time, speed and model size.

The trained weights (`models/tiny_kundenservice/tiny_kundenservice.onnx`) are not in git. Only their `.json`
metadata is. Put the exported file in that folder, or rebuild it with the pipeline below. Without it, the
server falls back to the released apptor model and sends the header `X-Engine-Mode: upstream`.

Two environment variables change the defaults: `TTS_NUM_THREADS` (default 4) and `TINY_VOCOS=0` to start with
the Vocos filter off.

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | The comparison web app |
| `GET` | `/api/presets` | Six German customer-service test sentences |
| `POST` | `/api/tts/baseline` | WAV from Piper (`thorsten-medium` male, `kerstin-low` female) |
| `POST` | `/api/tts/tiny` | WAV from Tiny-Kundenservice DE |

The request body is `{"text": "...", "voice": "male" | "female", "vocos": true | false}`. `vocos` is optional
and only applies to `/tiny`. Empty text and text longer than 400 characters are rejected with status 422.

```bash
curl -s -X POST http://localhost:8000/api/tts/tiny \
  -H "Content-Type: application/json" \
  -d '{"text": "Ihre Rückerstattung über 14,90 € ist unterwegs.", "voice": "female"}' \
  -D - -o antwort.wav
```

```powershell
Invoke-WebRequest -Method Post -Uri http://localhost:8000/api/tts/tiny -ContentType "application/json" `
  -Body '{"text": "Ihr Ticket #482 ist angelegt.", "voice": "male"}' -OutFile antwort.wav
```

Every response is a 16-bit mono WAV. It comes with timing headers, which are also exposed through CORS:
`X-Inference-Ms`, `X-Audio-Duration-Ms`, `X-Real-Time-Factor` (audio ms divided by inference ms), `X-Model-Size-Mb`,
`X-Frontend-Ms`, `X-Engine-Mode`, `X-Voice-Name`, `X-Sample-Rate` and `X-Vocos`.

## How the model was built

The pipeline runs one stage at a time. Stages 0 to 2 and 4 run on Windows. Training runs in WSL2 Ubuntu with
CUDA PyTorch on an 8 GB laptop GPU.

0. **`scripts/00_run_upstream.py`** runs the released German model on 30 service sentences and logs where it
   fails.
1. **`scripts/01_generate_text.py`** writes the text: 1,850 customer-service sentences, 2,700 Common Voice
   sentences (CC0) and 100 hard cases.
2. **`scripts/02_synthesize_data.py`** creates the training audio:
   - The two Qwen3-TTS voices read every sentence.
   - Silence below -45 dB is trimmed and the audio is resampled to 24 kHz.
   - faster-whisper checks every clip and drops it above 10 % WER. That kept 4,350 of 4,550 clips, or 4.4 hours.
3. **`scripts/03_train_student.py`** trains in two stages, broad German and then customer service. It uses
   bf16, streams audio from disk, checkpoints every 500 steps and resumes automatically after a crash. Export
   runs through the vendored tiny-voca in `third_party/`: `python -m tiny_voca.export --optimized`.
4. **`scripts/04_benchmark_eval.py`** builds the held-out set and measures speed, size and WER for the table
   above.

## Known limitations

- **Long numbers** are the clearest weak spot. Account numbers read as "drei Millionen siebenhundert…" inside
  long sentences are the failures that are real pronunciation problems rather than transcript formatting.
- **The male voice** can sound slightly buzzy. A Vocos filter fine-tuned on the male voice
  (`scripts/05_vocos_finetune.py`) is in progress. It is not yet better on word error rate (3.45 % vs 3.36 % on
  the hard cases), so the published numbers and the demo use apptor's filter.
- **Two latency tricks are not built yet:** playing the first sentence while the rest are still being
  generated, and caching fixed phrases such as the greeting. Long texts are already split into sentences inside
  each request.
- **Speed was measured on one laptop.** Battery mode or low free memory lowers it noticeably.

## License

- **Code and model weights:** Apache-2.0. The weights are fine-tuned from apptor-tiny-tts (Apache-2.0) on
  synthetic audio from Qwen3-TTS (Apache-2.0). Every dataset, model and tool is listed with its license in
  [`DATA_SOURCES.md`](DATA_SOURCES.md).
- **Vocos filter** (`apptor-vocos-de.int8.onnx`): MIT, optional, and not redistributed here.
- **eSpeak NG (GPL-3.0)** is used only by the Piper baseline. It runs as a separate, long-lived process
  (`backend/espeak_server.py`) and talks to the server over a pipe. It is never linked into or imported by the
  model code. Tiny-Kundenservice DE does not use it at all, so removing the Piper baseline leaves no GPL code
  in the serving path.
- **Piper voices:** see their model cards at [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
