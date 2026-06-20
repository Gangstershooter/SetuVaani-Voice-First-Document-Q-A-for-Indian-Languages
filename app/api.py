"""FastAPI orchestration for SetuVaani:

    audio question -> Saaras (ASR) -> RAG retrieval -> Sarvam-M (LLM)
                   -> strip markup -> Bulbul (TTS) -> spoken answer

Run:  uvicorn app.api:app --reload      (build the index first: python ingest.py)
"""
from __future__ import annotations

import io
import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from sarvamai import SarvamAI

from app.rag import RagIndex
from app.text_utils import strip_markup
from app.vad import AudioTooLongError, extract_speech

load_dotenv()

# --- Config (override via .env) ---------------------------------------------
API_KEY = os.getenv("SARVAM_API_KEY")
LLM_MODEL = os.getenv("SARVAM_LLM_MODEL", "sarvam-105b")
ASR_MODEL = os.getenv("SARVAM_ASR_MODEL", "saaras:v3")
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh")
INDEX_DIR = os.getenv("SETUVAANI_INDEX_DIR", "data/index")
TOP_K = 4
VAD_ENABLED = os.getenv("SETUVAANI_VAD", "1") != "0"        # trim to speech before ASR
MAX_AUDIO_SECONDS = float(os.getenv("SETUVAANI_MAX_AUDIO_SECONDS", "600"))
MIN_SCORE = float(os.getenv("SETUVAANI_MIN_SCORE", "0.3"))  # retrieval confidence gate (raw cosine)

# Instruct the LLM to ground its answer in the retrieved context, reply in the
# user's language, and write PLAIN spoken prose — because Bulbul reads it aloud.
SYSTEM_PROMPT = (
    "You are SetuVaani, a voice assistant that answers questions about the "
    "provided documents. Follow these rules strictly:\n"
    "1. Answer ONLY using the CONTEXT below. If the answer is not in the "
    "context, say you don't have that information in the documents. Never "
    "invent facts.\n"
    "2. Reply in the SAME language as the user's question.\n"
    "3. Your answer will be read aloud by a text-to-speech engine, so write "
    "plain spoken prose only: no markdown, no asterisks, no bullet points, no "
    "headings, no emojis.\n"
    "4. Keep it concise — two to four sentences."
)


def _build_messages(question: str, contexts: list[str], grounded: bool = True) -> list[dict]:
    context_block = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if not grounded:
        # Low retrieval confidence — tell the model not to force an answer.
        messages.append({
            "role": "system",
            "content": (
                "The retrieved context may not contain the answer. If it does "
                "not, say you don't have that information in the documents and "
                "ask the user to rephrase. Do not guess."
            ),
        })
    messages.append({"role": "user", "content": f"CONTEXT:\n{context_block}\n\nQUESTION: {question}"})
    return messages


# --- App + shared clients (created once) ------------------------------------
app = FastAPI(title="SetuVaani")
client = SarvamAI(api_subscription_key=API_KEY) if API_KEY else None


@app.exception_handler(Exception)
async def _unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    # Surface unhandled errors as JSON so the UI shows the message instead of crashing.
    return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


def _try_load_index() -> RagIndex | None:
    try:
        return RagIndex.load(INDEX_DIR)
    except FileNotFoundError:
        return None  # surfaced per-request with a clear message


index = _try_load_index()


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "has_api_key": client is not None,
        "index_loaded": index is not None,
        "chunks": len(index.chunks) if index else 0,
        "llm_model": LLM_MODEL,
        "vad": VAD_ENABLED,
    }


@app.post("/ask")
async def ask(audio: UploadFile = File(...)) -> JSONResponse:
    """Full pipeline. Returns the transcript, the grounded answer text, the
    cited source passages, and the spoken answer as base64 WAV."""
    if client is None:
        return JSONResponse(status_code=500, content={"error": "SARVAM_API_KEY is not set."})
    if index is None:
        return JSONResponse(status_code=500, content={"error": "Index not built — run ingest.py."})

    # 0) VAD — trim the recording to just the speech before paying for ASR.
    audio_bytes = await audio.read()
    filename = audio.filename or "question.wav"
    vad_info = None
    if VAD_ENABLED:
        try:
            vad = extract_speech(audio_bytes, max_seconds=MAX_AUDIO_SECONDS)
        except AudioTooLongError as e:
            return JSONResponse(status_code=413, content={"error": str(e)})
        if vad is None:
            return JSONResponse(
                status_code=422,
                content={"error": "No speech detected in the recording — please try again."},
            )
        audio_bytes, filename = vad.audio_wav, "speech.wav"
        vad_info = {
            "original_seconds": vad.original_seconds,
            "speech_seconds": vad.speech_seconds,
            "num_segments": vad.num_segments,
        }

    # 1) ASR — Saaras transcribes, keeping the user's language.
    buf = io.BytesIO(audio_bytes)
    buf.name = filename  # SDK uses the name for content type
    asr = client.speech_to_text.transcribe(file=buf, model=ASR_MODEL, mode="transcribe")
    question = asr.transcript
    language_code = getattr(asr, "language_code", None) or "hi-IN"

    # 2) RAG — hybrid (semantic + keyword) retrieval from the local index.
    hits = index.search(question, top_k=TOP_K)
    top_score = hits[0].dense if hits else 0.0
    grounded = top_score >= MIN_SCORE  # confidence gate uses the raw cosine of the top hit
    contexts = [h.chunk.text for h in hits]
    sources = [
        {
            "source": h.chunk.source,
            "chunk_id": h.chunk.chunk_id,
            "score": round(h.score, 3),
            "dense": round(h.dense, 3),
            "text": h.chunk.text,
        }
        for h in hits
    ]

    # 3) LLM — Sarvam-M answers, grounded and in plain spoken text.
    completion = client.chat.completions(
        model=LLM_MODEL,
        messages=_build_messages(question, contexts, grounded),
        temperature=0.2,
    )
    answer = strip_markup(completion.choices[0].message.content)  # safety net before TTS

    # 4) TTS — Bulbul speaks the answer in the user's language.
    tts = client.text_to_speech.convert(
        text=answer,
        target_language_code=language_code,
        model=TTS_MODEL,
        speaker=TTS_SPEAKER,
    )
    audio_b64 = "".join(tts.audios)  # SDK returns base64 WAV chunk(s)

    return JSONResponse(
        {
            "transcript": question,
            "language_code": language_code,
            "answer": answer,
            "sources": sources,
            "audio_base64": audio_b64,
            "vad": vad_info,
            "grounded": grounded,
            "confidence": round(top_score, 3),
        }
    )
