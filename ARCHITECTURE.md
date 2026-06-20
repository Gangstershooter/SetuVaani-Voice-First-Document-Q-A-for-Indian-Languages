# SetuVaani — Code Walkthrough & Architecture

A detailed, file-by-file explanation of how the project works: what each file is
for, what every function does, how data flows through the system, and why the
key design choices were made.

---

## 1. The 30-second overview

SetuVaani answers spoken questions about your documents, out loud, in Indian
languages. There are **two independent subsystems**:

1. **The live demo pipeline** (what a user interacts with):

   ```
   voice question
     → Saaras  (ASR: speech → text)
     → RAG     (find relevant passages in your docs, locally)
     → Sarvam-105B (LLM: write a grounded answer)
     → strip markup (make it safe for speech)
     → Bulbul  (TTS: text → speech)
     → spoken answer + sources
   ```

2. **The offline eval harness** (for developers): runs hard test cases through
   each Sarvam model and records what actually came back, so model weaknesses
   are documented and reproducible.

Only three hops touch the network (ASR, LLM, TTS — all Sarvam). Retrieval runs
entirely **locally** so it stays free and offline.

---

## 2. System diagram

```mermaid
flowchart TD
    subgraph offline["OFFLINE (run once)"]
        corpus[data/corpus/*.txt] --> ingest[ingest.py]
        ingest --> ragbuild[rag.py: RagIndex.build]
        ragbuild --> index[(data/index/<br/>embeddings.npy<br/>chunks.json)]
    end

    subgraph live["LIVE PIPELINE"]
        user([User]) -->|records audio| ui[ui.py — Streamlit]
        ui -->|POST /ask| api[api.py — FastAPI]
        api -->|1. transcribe| saaras{{Saaras ASR}}
        api -->|2. search| search[rag.py: RagIndex.search]
        index -.loaded at startup.-> search
        api -->|3. chat| llm{{Sarvam-105B}}
        api -->|strip_markup| util[text_utils.py]
        api -->|4. convert| bulbul{{Bulbul TTS}}
        api -->|JSON: transcript,<br/>answer, sources, audio| ui
    end

    subgraph eval["EVAL HARNESS (separate)"]
        suite[suites/indic_hard.yaml] --> runner[run_eval.py]
        runner --> models{{Sarvam models}}
        runner --> reports[(eval/reports/*.json<br/>+ audio/*.wav)]
    end

    classDef sarvam fill:#fde,stroke:#a36;
    class saaras,llm,bulbul,models sarvam;
```

Pink = Sarvam API calls (network). Everything else is local.

---

## 3. End-to-end request lifecycle

What happens, step by step, when a user asks a question:

| # | Where | What happens |
|---|-------|--------------|
| 0 | `ingest.py` (earlier) | Documents are chunked, embedded, and saved to `data/index/`. One-time. |
| 1 | `ui.py` | User records/uploads audio; Streamlit `POST`s the bytes to the API's `/ask`. |
| 2 | `api.py › ask()` | Reads the audio, sends it to **Saaras** → gets `transcript` + `language_code`. |
| 3 | `api.py › ask()` → `rag.py › search()` | Embeds the transcript, cosine-matches it against the index, returns the top-4 passages. |
| 4 | `api.py › ask()` → `_build_messages()` | Wraps the passages + question into a system+user message pair. |
| 5 | `api.py › ask()` | Sends messages to **Sarvam-105B** → gets a grounded answer. |
| 6 | `api.py › ask()` → `text_utils › strip_markup()` | Removes any stray markdown/emoji so TTS won't read "asterisk" aloud. |
| 7 | `api.py › ask()` | Sends clean text to **Bulbul** → gets base64 WAV audio. |
| 8 | `api.py › ask()` | Returns JSON: `transcript`, `language_code`, `answer`, `sources`, `audio_base64`. |
| 9 | `ui.py` | Renders the transcript, the answer text, plays the audio, lists cited sources. |

---

## 4. File-by-file reference

### `app/rag.py` — the local retrieval engine

The only file that knows how to turn documents into something searchable. Pure
local compute; no Sarvam calls.

- **`DEFAULT_MODEL`** — the embedding model id
  (`paraphrase-multilingual-MiniLM-L12-v2`). Multilingual on purpose: a Hindi
  question must match English source text, so both must land in the same vector
  space.

- **`Chunk` (dataclass)** — one retrievable passage. Fields: `text` (the passage),
  `source` (which file it came from), `chunk_id` (its position in that file).
  `source`/`chunk_id` are what let answers cite where they came from.

- **`load_documents(corpus_dir)`** — walks the corpus folder and returns
  `(filename, full_text)` for every `.txt`, `.md`, and `.pdf`. Reads text files
  directly; routes PDFs to `_read_pdf`.

- **`_read_pdf(path)`** — extracts text from a PDF with `pypdf`. Imported lazily
  (inside the function) so a text-only corpus never needs `pypdf` installed.

- **`chunk_text(text, words_per_chunk=180, overlap=40)`** — splits a document
  into overlapping windows of ~180 words, sliding 140 words at a time. The
  40-word overlap means a sentence sitting on a boundary is still findable from
  either chunk. Returns a list of strings.

- **`RagIndex`** — the index object. Holds the embedding model, the list of
  `Chunk`s, and their embedding matrix.
  - **`__init__(model_name)`** — stores config; `_model` starts as `None`
    (not loaded yet), `chunks=[]`, `embeddings=None`.
  - **`model` (property)** — *lazy loader*. The SentenceTransformer is only
    constructed the first time it's actually needed (building or first query),
    because loading it is the slow/heavy step.
  - **`build(corpus_dir)`** — the ingest pipeline: load docs → chunk each →
    embed all chunks (with `normalize_embeddings=True`) → store. Raises if the
    corpus is empty. Returns `self` so you can chain `.build(...).save(...)`.
  - **`save(index_dir)`** — writes two files: `embeddings.npy` (the float matrix)
    and `chunks.json` (the chunk metadata **plus the model name**, so loading
    uses the exact same embedder).
  - **`load(index_dir)` (classmethod)** — the inverse of `save`; rebuilds a
    `RagIndex` from disk **without** loading the model (still lazy).
  - **`search(query, top_k=4)`** — embeds the query (normalized), computes
    similarity as a single dot product against the matrix (a dot product of
    normalized vectors *is* cosine similarity), takes the top-k, and returns
    `[(Chunk, score), ...]`.

### `app/text_utils.py` — the "safe for speech" helpers

Tiny, pure-stdlib (`re` only) so both the API and the eval harness can import it
without pulling in heavy dependencies.

- **`_PATTERNS`** — an ordered list of `(regex, replacement)` pairs covering the
  markdown that commonly leaks from an LLM: code fences, inline code, headings,
  bullets, numbered lists, bold/italics, links, blockquotes, strikethrough.

- **`_EMOJI`** — a regex matching common emoji/pictograph ranges.

- **`strip_markup(text)`** — runs every pattern, removes emoji, tidies leftover
  whitespace, and returns clean prose. This is the **safety net** before TTS:
  even if the LLM ignores the "no markdown" instruction, Bulbul never receives
  asterisks or bullets.

- **`looks_like_markdown(text)`** — a boolean heuristic (does the text contain
  bold/bullets/headings/code?). Not used by the live pipeline; the **eval
  harness** uses it to *detect and flag* markdown leakage as a measurable signal.

### `app/api.py` — the orchestrator (FastAPI)

Wires the four hops together and exposes them over HTTP. This is where all the
Sarvam calls live.

- **Config block** — reads everything overridable from `.env`: `API_KEY`, the
  four model ids, `INDEX_DIR`, and `TOP_K=4`. Defaults are baked in.

- **`SYSTEM_PROMPT`** — the instructions that enforce the project's core rules:
  answer **only** from context (say "I don't know" otherwise — no hallucinating),
  reply in the user's language, and write **plain spoken prose** (no markdown).

- **`_build_messages(question, contexts)`** — formats the retrieved passages into
  a numbered `CONTEXT:` block and pairs it with the question, returning the
  `[system, user]` message list the LLM expects.

- **Module-level setup** — creates the `FastAPI` app, creates the `SarvamAI`
  client once (or `None` if no key), and loads the index once via
  `_try_load_index()`. Done at import so every request reuses them.

- **`_try_load_index()`** — loads the index from disk, returning `None` if it
  hasn't been built yet (the error is surfaced politely per-request instead of
  crashing the server at boot).

- **`health()` → `GET /health`** — a status probe: is there a key? is the index
  loaded? how many chunks? which LLM? Useful to sanity-check setup.

- **`ask(audio)` → `POST /ask`** — the whole pipeline, in four commented steps:
  1. **ASR** — read the upload into a `BytesIO` (with a `.name`, which the SDK
     uses to detect content type), call `speech_to_text.transcribe` → transcript
     + detected language.
  2. **RAG** — `index.search(...)` for the top passages; build both the plain
     `contexts` (for the LLM) and a richer `sources` list (for the UI, with
     scores).
  3. **LLM** — `chat.completions(...)` with the grounding messages, then
     `strip_markup` the answer.
  4. **TTS** — `text_to_speech.convert(...)` in the detected language; join the
     base64 audio chunks.
  Returns everything as JSON.

### `app/ui.py` — the voice front-end (Streamlit)

A thin client. It contains **no** Sarvam logic — it only talks to the API.

- Reads `API_URL` from env (default `http://localhost:8000`).
- Sets up the page, then offers two inputs: `st.audio_input` (record from mic)
  and `st.file_uploader` (upload a file). Whichever is provided becomes
  `audio_file`.
- On **Ask**: POSTs the audio to `/ask`, handles connection/HTTP errors with
  friendly messages, then displays the transcript, detected language, the answer
  text, an audio player for the spoken answer, and an expandable "Cited sources"
  panel.

### `ingest.py` — the index builder (CLI)

The one-time (or whenever-docs-change) offline step.

- **`main()`** — parses `--corpus` and `--index`, then
  `RagIndex().build(corpus).save(index)` and prints how many chunks were indexed.
  Run it before starting the API.

### `eval/run_eval.py` — the model-feedback harness

Runs the test suite against the **live** API and records real outputs. Imports
only `sarvamai`, `pyyaml`, `dotenv`, and `text_utils` — deliberately **not**
`rag.py`, so it needs no PyTorch.

- **`LLM_SYSTEM`** — a compact grounding prompt mirroring the API's intent.

- **`_llm_answer(client, model, question, context)`** — helper that builds the
  messages (optionally injecting `context`) and returns the model's text. Shared
  by the LLM and pipeline cases.

- **`run_case(client, case, out_dir)`** — the dispatcher. It reads `case["model"]`
  and routes to the right Sarvam call:
  | model value | what it runs |
  |---|---|
  | `saaras*` | `transcribe` an audio file → records the transcript |
  | `mayura*` / `sarvam-translate*` | `text.translate` → records `translated_text` |
  | `sarvam-*` | LLM answer → records text + whether it emitted markdown |
  | `bulbul*` | `text_to_speech.convert` → saves a `.wav` to listen to |
  | `pipeline:llm-tts` | LLM → `strip_markup`; logs raw output, markdown flag, cleaned text |
  | `pipeline:asr-llm` | transcribe → feed transcript to LLM; logs both |
  Missing audio files are **skipped** gracefully (recorded as `SKIPPED: ...`),
  not crashed on.

- **`main()`** — loads `.env` (errors clearly if no key), parses the suite YAML,
  runs every case (catching exceptions so one failure doesn't abort the run),
  and writes `results_<timestamp>.json` + `latest.json`. It never fills in
  `severity`/`note` — that's the human's job.

### `eval/suites/indic_hard.yaml` — the test cases

8 hand-written cases, one per known-hard failure mode (code-mix ASR, entities,
numbers, colloquial translation, OTP/currency/acronym TTS, and two cross-model
pipeline cases). Each case has `id`, `model`, `language`, `failure_class`,
`input` (text or an audio path), an `expected`, and empty `actual`/`severity`/
`note` fields filled in after a run. The schema is documented in a comment at the
top of the file.

### `data/corpus/` — the sample knowledge base

Three mock documents (PM-KISAN scheme FAQ, a health-insurance policy, a digital-
payments/EMI FAQ). They're written to contain the exact things the eval probes:
₹ amounts, OTPs, acronyms (IRDAI, UPI, RBI), scheme names, and EMI/"due" wording.

### Config files

- **`requirements.txt`** — dependencies, grouped by purpose. `sentence-transformers`
  is the only heavy one (it pulls PyTorch).
- **`.env.example`** — template for `.env`; documents `SARVAM_API_KEY` and the
  optional model overrides. `.env` itself is gitignored.
- **`.gitignore`** — keeps secrets (`.env`) and generated artifacts
  (`data/index/`, `eval/reports/`) out of version control.

---

## 5. How the files connect (import graph)

```
ingest.py ───────────► app/rag.py ──► sentence-transformers, numpy, pypdf
                                  └──► writes data/index/

app/api.py ──► app/rag.py        (load index, search)
          ├──► app/text_utils.py (strip_markup)
          └──► sarvamai          (ASR, LLM, TTS)

app/ui.py ──HTTP──► app/api.py   (no direct imports; talks over the network)

eval/run_eval.py ──► app/text_utils.py (strip_markup, looks_like_markdown)
                 └──► sarvamai          (all four model types)
                 (note: does NOT import app/rag.py — no PyTorch needed)
```

The clean separation means: the UI can be swapped without touching pipeline
logic; the eval harness runs without the RAG/PyTorch stack; and retrieval can be
tested in isolation from the network calls.

---

## 6. The two data artifacts

- **`data/index/`** (built by `ingest.py`): `embeddings.npy` (the vector matrix)
  + `chunks.json` (passages, sources, and the embedder name). Loaded once by the
  API at startup.
- **`eval/reports/`** (written by `run_eval.py`): `results_<timestamp>.json` and
  `latest.json` (every case with its real `actual`), plus `audio/*.wav` for TTS
  cases. `REPORT.md` is the human-written summary built from these.

---

## 7. Key design decisions (and why)

- **Lazy model loading** — the embedder is heavy, so it's only built when first
  needed. Loading the index from disk is cheap; the first query pays the model
  cost.
- **Normalized embeddings** — by L2-normalizing, cosine similarity becomes a
  plain dot product, so `search` is one fast matrix-vector multiply.
- **`strip_markup` even though we also prompt for plain text** — defense in
  depth. The prompt usually works, but TTS reading "asterisk asterisk" is bad
  enough to warrant a guaranteed cleanup. (The eval's PIPE-001 case measures
  whether markdown ever slips through.)
- **Grounding system prompt** — enforces "answer from context or say you don't
  know," which is what keeps answers honest and citable.
- **`sarvam-105b`, not `sarvam-m`** — the original spec's `sarvam-m` is now
  deprecated in Sarvam's docs; 105B is the current flagship.
- **Harness avoids importing `rag.py`** — so you can run evals with a tiny
  install (no PyTorch). LLM/pipeline cases carry their own `context` instead of
  retrieving.

---

## 8. Where to change things

| I want to… | Edit |
|---|---|
| Add my own documents | drop files in `data/corpus/`, re-run `ingest.py` |
| Use a different LLM (e.g. 30B) | `SARVAM_LLM_MODEL` in `.env` |
| Change the TTS voice | `SARVAM_TTS_SPEAKER` in `.env` |
| Retrieve more/fewer passages | `TOP_K` in `app/api.py` |
| Change chunk size/overlap | args to `chunk_text` in `app/rag.py` |
| Tweak how the answer is written | `SYSTEM_PROMPT` in `app/api.py` |
| Add an eval case | a new entry in `eval/suites/indic_hard.yaml` |
| Preserve code-mixed Latin script in ASR | change `mode="transcribe"` → `"codemix"` in `app/api.py` |
