"""Small text helpers shared by the API and the eval harness.

The important one is `strip_markup`. Sarvam-M can emit markdown (asterisks,
bullets, headings); if that reaches Bulbul (TTS) it gets read aloud literally
("asterisk asterisk ..."). We defend two ways: prompt the LLM for plain prose,
AND strip stray markup here as a safety net before sending text to TTS.
"""
from __future__ import annotations

import re

# The markup we most often see leak out of an LLM answer, with replacements.
_PATTERNS = [
    (re.compile(r"```.*?```", re.DOTALL), " "),     # fenced code blocks
    (re.compile(r"`([^`]*)`"), r"\1"),               # inline code
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),     # ATX headings  ###
    (re.compile(r"^\s*[-*+]\s+", re.M), ""),          # bullet markers
    (re.compile(r"^\s*\d+[.)]\s+", re.M), ""),        # numbered list markers
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),          # **bold**
    (re.compile(r"\*([^*]+)\*"), r"\1"),              # *italics*
    (re.compile(r"__([^_]+)__"), r"\1"),              # __bold__
    (re.compile(r"_([^_]+)_"), r"\1"),                # _italics_
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),    # [text](url) -> text
    (re.compile(r"^\s*>\s?", re.M), ""),              # > blockquote
    (re.compile(r"~~([^~]+)~~"), r"\1"),              # ~~strikethrough~~
]

# Conservative emoji / pictograph ranges; TTS reads these as nothing useful.
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F0FF]",
    flags=re.UNICODE,
)


def strip_markup(text: str) -> str:
    """Return `text` with markdown/emoji removed, safe to feed to TTS."""
    if not text:
        return ""
    out = text
    for pattern, repl in _PATTERNS:
        out = pattern.sub(repl, out)
    out = _EMOJI.sub("", out)
    # Tidy up whitespace the substitutions can leave behind.
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def looks_like_markdown(text: str) -> bool:
    """Heuristic used by the eval harness to flag markdown heading toward TTS."""
    if not text:
        return False
    markers = [
        r"\*\*[^*]+\*\*",        # bold
        r"(?m)^\s*[-*+]\s+",     # bullets
        r"(?m)^\s*#{1,6}\s+",    # headings
        r"`[^`]+`",              # code
        r"(?m)^\s*\d+[.)]\s+",   # numbered list
    ]
    return any(re.search(p, text) for p in markers)
