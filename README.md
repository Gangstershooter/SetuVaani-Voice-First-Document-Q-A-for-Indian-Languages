# 🪔 SetuVaani — Voice-First Document Q&A for Indian Languages

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)


![alt text](image.png)
> Ask a question out loud in Hindi, Kannada, or Tamil — get a **spoken answer grounded in your own documents**. Built end-to-end on Sarvam AI's Indic model stack, with a model-feedback eval harness that turns model failures into reproducible reports.

*Setu = bridge, Vaani = voice — a voice bridge to information.*

## 📸 Demo

_A short screen recording of the voice flow goes here._ <!-- ![SetuVaani demo](docs/screenshot.png) -->

> To add one: run the app, record yourself asking a question and the spoken answer, save it as `docs/screenshot.png` (or a `.gif`), and uncomment the line above.

## What it is

A small, readable demo of a full Indic **voice → RAG → voice** pipeline:

```
🎤 voice question (hi / kn / ta / …)
      │
      ▼  Saaras        speech → text (ASR)
      ▼  RAG           local semantic search over your documents
      ▼  Sarvam-105B   grounded answer, plain spoken text (LLM)
      ▼  strip markup  make it safe for speech
      ▼  Bulbul        text → speech (TTS)
      ▼
🔊 spoken answer  +  cited source passages
```

Retrieval runs **locally** (free and offline); only the ASR, LLM, and TTS hops call the Sarvam API.

## Features

- 🎙️ **Voice in, voice out** — record a question, hear a spoken answer in your language.
- 📚 **Grounded with citations** — answers come from your docs and cite their sources; it says "I don't have that" instead of hallucinating.
- 🌐 **Multilingual retrieval** — Indic questions match an English corpus (multilingual embeddings).
- 🗣️ **TTS-safe output** — markdown is stripped so the voice never reads "asterisk asterisk".
- 🧪 **Model-feedback eval harness** — captures real, reproducible failures across ASR/LLM/TTS/MT.

## Quickstart

Requires **Python 3.10+** and a Sarvam API key (free tier at [dashboard.sarvam.ai](https://dashboard.sarvam.ai)).

```bash
# 1. Setup
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                  # then add your SARVAM_API_KEY

# 2. Build the local index from the sample docs
python ingest.py --corpus data/corpus/ --index data/index/

# 3. Run (two terminals)
uvicorn app.api:app --reload          # orchestration API  → :8000  (GET /health, POST /ask)
streamlit run app/ui.py               # voice UI            → :8501  (start the API first)
```

> First run downloads the multilingual embedding model (~470 MB), cached afterwards.

## The eval harness

`eval/` probes each model on known-hard Indic inputs and records the **real** output — never fabricated — so failures are reproducible and prioritizable.

```bash
python eval/run_eval.py --suite eval/suites/indic_hard.yaml --out eval/reports/
```

Findings are written up in [`eval/REPORT.md`](eval/REPORT.md). A first live run already surfaced concrete model behavior — e.g. `sarvam-translate:v1` is formal-only (colloquial translation needs `mayura:v1`), and default ASR transliterates code-mixed English to Devanagari (use `mode="codemix"` to keep it in Latin). Targeted failure classes: code-mixed speech, named entities, numbers/alphanumerics, colloquial translation, TTS acronym/OTP/currency reading, and cross-model pipeline failures.

## Project structure

```
.
├── app/
│   ├── api.py          # FastAPI: ASR → RAG → LLM → TTS orchestration
│   ├── ui.py           # Streamlit voice UI
│   ├── rag.py          # chunk / embed / search (local)
│   └── text_utils.py   # strip_markup + markdown detection
├── ingest.py           # build the index from data/corpus/
├── data/corpus/        # sample documents (+ your own)
├── eval/
│   ├── run_eval.py     # model-feedback harness
│   ├── suites/         # hard Indic test cases (YAML)
│   └── REPORT.md       # human-readable findings
├── ARCHITECTURE.md     # detailed, function-by-function code walkthrough
├── docs/BUILD_BRIEF.md # the original spec / build prompt
└── requirements.txt
```

## Tech stack

| Layer        | Choice                                            |
|--------------|---------------------------------------------------|
| ASR          | Sarvam **Saaras** (`saaras:v3`)                   |
| LLM          | Sarvam **Sarvam-105B** (`sarvam-105b`)            |
| TTS          | Sarvam **Bulbul** (`bulbul:v3`)                   |
| Translation  | Sarvam **Mayura** (`mayura:v1`)                   |
| Retrieval    | local `sentence-transformers` + cosine search     |
| API / UI     | FastAPI · Streamlit                               |
| SDK          | `sarvamai` (Python) · [docs](https://docs.sarvam.ai) |

## Architecture

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for a full walkthrough: the request lifecycle, every function explained, the import graph, and the design rationale.

## Limitations

- A **demo, not a product** — retrieval is intentionally simple and not tuned for scale.
- The eval suite is small and hand-curated — it shows *how* to characterize failures precisely, not a comprehensive benchmark.
- Model/SDK strings follow Sarvam's published API; always confirm current names at [docs.sarvam.ai](https://docs.sarvam.ai).



## License

[MIT](LICENSE).
