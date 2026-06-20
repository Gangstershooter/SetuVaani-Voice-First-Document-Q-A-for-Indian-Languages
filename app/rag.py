"""RAG core: load a document corpus, split it into chunks, embed the chunks with
a local sentence-transformers model, and run HYBRID search (semantic + keyword).

Everything here runs locally and offline — only the ASR/LLM/TTS hops in
app/api.py call the Sarvam API. The index is built by ingest.py and loaded by
the API at startup.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Multilingual model: questions arrive in Indian languages while the corpus is
# often English, so embeddings must place both in the same space. ~470MB on the
# first download, then cached locally by sentence-transformers.
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Default weight on the dense (semantic) score when fusing with BM25 (keyword).
# 1.0 = pure semantic, 0.0 = pure keyword.
DEFAULT_ALPHA = 0.6

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Light normalization for lexical matching: Unicode NFKC + casefold.

    Script-agnostic; full transliteration (e.g. आवास <-> awas) is a deliberate
    future step, not done here.
    """
    return unicodedata.normalize("NFKC", text).casefold()


def tokenize(text: str) -> list[str]:
    """Word tokens for BM25, after light normalization (handles Indic scripts)."""
    return _TOKEN_RE.findall(normalize_text(text))


@dataclass
class Chunk:
    """One retrievable passage plus where it came from (used for citations)."""

    text: str
    source: str       # corpus filename
    chunk_id: int     # position within that file


@dataclass
class SearchHit:
    """A retrieved chunk with its scores.

    `score` is the fused hybrid score used for ranking and display. `dense` is the
    raw cosine similarity — an absolute measure, used for the confidence gate.
    `bm25` is the raw keyword score, kept for inspection.
    """

    chunk: Chunk
    score: float
    dense: float
    bm25: float


def load_documents(corpus_dir: str | Path) -> list[tuple[str, str]]:
    """Read every .txt/.md/.pdf under corpus_dir as (filename, full_text)."""
    corpus_dir = Path(corpus_dir)
    docs: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.glob("*")):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            docs.append((path.name, path.read_text(encoding="utf-8")))
        elif suffix == ".pdf":
            docs.append((path.name, _read_pdf(path)))
    return docs


def _read_pdf(path: Path) -> str:
    """Extract text from a PDF. pypdf is imported lazily so a txt-only corpus
    doesn't require it to be installed."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def chunk_text(text: str, words_per_chunk: int = 180, overlap: int = 40) -> list[str]:
    """Split text into overlapping word windows. Overlap keeps a sentence that
    straddles a boundary retrievable from either chunk."""
    words = text.split()
    if not words:
        return []
    step = max(1, words_per_chunk - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + words_per_chunk]
        if window:
            chunks.append(" ".join(window))
        if start + words_per_chunk >= len(words):
            break  # last window already reached the end
    return chunks


def _minmax(x: np.ndarray) -> np.ndarray:
    """Scale an array to [0, 1]; all-equal inputs map to all-zeros."""
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class RagIndex:
    """In-memory hybrid index: dense embeddings + a BM25 keyword index.

    Build once (ingest.py), save to disk, then load in the API. Embeddings are
    L2-normalized so a dot product equals cosine similarity. The BM25 index is
    rebuilt from the chunk texts on first use (cheap, so it isn't persisted).
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._bm25 = None  # built lazily from chunk texts
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None

    @property
    def model(self) -> SentenceTransformer:
        # Lazy: constructing the model is the slow, heavy step, so defer it until
        # we actually need to embed (build time, or the first query).
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _bm25_index(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        return self._bm25

    def build(self, corpus_dir: str | Path) -> "RagIndex":
        chunks: list[Chunk] = []
        for fname, text in load_documents(corpus_dir):
            for i, passage in enumerate(chunk_text(text)):
                chunks.append(Chunk(text=passage, source=fname, chunk_id=i))
        if not chunks:
            raise ValueError(f"No .txt/.md/.pdf documents found in {corpus_dir}")
        self.chunks = chunks
        self.embeddings = self.model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        return self

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        meta = {
            "model_name": self.model_name,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (index_dir / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> "RagIndex":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        idx = cls(model_name=meta["model_name"])
        idx.chunks = [Chunk(**c) for c in meta["chunks"]]
        idx.embeddings = np.load(index_dir / "embeddings.npy")
        return idx

    def search(self, query: str, top_k: int = 4, alpha: float = DEFAULT_ALPHA) -> list[SearchHit]:
        """Hybrid retrieval: fuse dense cosine and BM25 keyword scores.

        Each score set is min-max normalized over the corpus, then combined as
        `alpha * dense + (1 - alpha) * bm25`. `alpha=1.0` gives pure semantic
        search (handy for dense-vs-hybrid comparisons).
        """
        if self.embeddings is None or not self.chunks:
            raise RuntimeError("Index is empty — run ingest.py first.")

        q = self.model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        dense = self.embeddings @ q  # cosine, since both sides are normalized
        bm25 = np.asarray(self._bm25_index().get_scores(tokenize(query)), dtype=np.float32)

        combined = alpha * _minmax(dense) + (1.0 - alpha) * _minmax(bm25)
        top = np.argsort(-combined)[:top_k]
        return [
            SearchHit(self.chunks[i], float(combined[i]), float(dense[i]), float(bm25[i]))
            for i in top
        ]
