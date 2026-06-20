> **Note:** This is the original project spec. It references the now-deprecated `sarvam-m`; the project *as built* uses `sarvam-105b` — see the "How to run (as built)" section below.

---

# SetuVaani — Voice-First Document Q&A for Indian Languages

> Ask a question out loud in Hindi, Kannada, or Tamil; get a spoken answer grounded in a real document corpus. Built end-to-end on Sarvam AI's Indic model stack — Saaras (ASR), Sarvam-M (LLM), and Bulbul (TTS) — with a built-in **model-feedback harness** that turns model failures into reproducible bug reports.

*Setu = bridge, Vaani = voice. A voice bridge to information for the next billion users.*

---

## What you're building

```
 🎤 Voice question (hi/kn/ta/…)
        │
        ▼
 ┌──────────────┐   transcribe (+ optional translate)
 │   Saaras     │   speech-to-text, 22 Indian languages + English
 └──────┬───────┘
        │  text query
        ▼
 ┌──────────────┐   chunk → embed → semantic search over your corpus
 │   RAG core   │   (FastAPI: retrieval + context assembly)
 └──────┬───────┘
        │  query + retrieved context
        ▼
 ┌──────────────┐   grounded answer in the user's language (PLAIN TEXT for TTS)
 │  Sarvam-M    │   Indic chat LLM via /chat/completions
 └──────┬───────┘
        │  answer text
        ▼
 ┌──────────────┐   natural Indic voice
 │   Bulbul     │   text-to-speech → spoken reply
 └──────┬───────┘
        ▼
 🔊 Spoken answer + cited source passages
```

A thin Streamlit UI sits on top; FastAPI does retrieval and orchestration underneath. Alongside the demo, an `eval/` harness probes each model on hard Indic inputs and emits structured failure reports.

---

## Project spec (what gets built)

| Layer        | Choice                                                        |
|--------------|--------------------------------------------------------------|
| ASR          | Sarvam **Saaras** (`/speech-to-text` or `/speech-to-text-translate`) |
| LLM          | Sarvam **Sarvam-M** (`model: sarvam-m`, `/chat/completions`) |
| TTS          | Sarvam **Bulbul** (`model: bulbul:v3`, `/text-to-speech`)    |
| Translation  | **Sarvam-Translate / Mayura** (`/translate`)                 |
| Retrieval    | FastAPI · local sentence-embeddings + semantic search        |
| UI           | Streamlit                                                    |
| SDK          | `sarvamai` (Python) · docs: https://docs.sarvam.ai           |

```
setuvaani/
├── app/
│   ├── api.py          # FastAPI: ASR -> RAG -> LLM -> TTS orchestration
│   ├── ui.py           # Streamlit voice interface
│   └── rag.py          # chunk / embed / search
├── ingest.py           # build the index from data/corpus/
├── eval/
│   ├── run_eval.py     # the model-feedback harness
│   ├── suites/         # curated hard Indic test cases (YAML)
│   ├── reports/        # machine-readable failure logs
│   └── REPORT.md       # human-readable Model Feedback Report
├── data/corpus/        # sample + your own documents
├── .env.example        # SARVAM_API_KEY=
└── requirements.txt
```

**The one pipeline detail that matters:** Sarvam-M must return plain spoken text. If it emits markdown/bullets/emojis, Bulbul reads them aloud ("asterisk asterisk…"). The app instructs the LLM for plain text and strips markup before TTS — this is itself one of the bugs the eval harness is meant to catch.

---

## The model-feedback harness (the part that stands out)

The point of this repo isn't just the demo — it's showing that model output can be *characterised precisely* instead of vaguely. `eval/run_eval.py` runs a curated set through each model and logs failures a research/eng team can reproduce and prioritise.

Failure classes the suite targets, because they're the known-hard cases:
- **Code-mixed speech** (English tokens inside Hindi/Kannada sentences)
- **Named entities & alphanumerics in TTS** — account numbers, OTPs, scheme names, currency
- **Colloquial vs. formal translation** — where literal translation loses intent
- **Numerals & telephony-grade (8kHz) audio**
- **Pipeline failures** — markdown leaking into TTS; an ASR slip that changes the query

Example report entry shape:

```yaml
- id: ASR-014
  model: saaras (transcribe)
  language: hi-IN
  failure_class: code-mix-transcription
  input: audio/asr_014.wav          # "मेरा EMI कब due है?"
  expected: "मेरा EMI कब due है?"
  actual:   "मेरा EMI कब दू है?"     # fill in after running
  repro: POST /speech-to-text  model=saaras  language_code=hi-IN
  severity: medium
  note: English "due" transcribed phonetically into Devanagari; misroutes the LLM
```

Aim for ~6–8 entries, including at least two pipeline-level ones, each with the *real* captured output. Only report what actually reproduces against the live API.

```bash
python eval/run_eval.py --suite eval/suites/indic_hard.yaml --out eval/reports/
open eval/REPORT.md
```

---

## Notes & limitations

- Demo, not a product — retrieval is intentionally simple and not tuned for scale.
- The eval suite is small and hand-curated; it illustrates *how* to characterise failures precisely, not a comprehensive benchmark.
- Model/SDK/endpoint names follow Sarvam's published API; always confirm current strings at https://docs.sarvam.ai.
- Free Sarvam tier is enough to run and evaluate this.

---

Built to explore voice-first Indic AI on Sarvam's model stack.

---

## How to run (as built)

Requires Python 3.10+. The LLM step uses **`sarvam-105b`** (the spec's original
`sarvam-m` is now deprecated in Sarvam's docs); override via `SARVAM_LLM_MODEL`
in `.env` if you prefer `sarvam-30b`.

```bash
cp .env.example .env                 # paste your SARVAM_API_KEY
pip install -r requirements.txt      # installs sentence-transformers (pulls PyTorch)

python ingest.py --corpus data/corpus/ --index data/index/   # build the local index

uvicorn app.api:app --reload         # orchestration API on :8000  (GET /health, POST /ask)
streamlit run app/ui.py              # voice UI on :8501  (start the API first)
```

Eval harness (records real model outputs; fill in severity/notes by hand):

```bash
# record the 3 short clips listed in eval/audio/README.md first (optional —
# missing clips are skipped, so the text/LLM/TTS cases still run)
python eval/run_eval.py --suite eval/suites/indic_hard.yaml --out eval/reports/
# then open eval/REPORT.md and fill in the reproduced failures
```

Notes:
- First query/ingest downloads the multilingual embedding model (~470 MB), cached after.
- Confirmed SDK calls: `speech_to_text.transcribe` (saaras:v3), `chat.completions`
  (sarvam-105b), `text_to_speech.convert` (bulbul:v3), `text.translate` (sarvam-translate:v1).
