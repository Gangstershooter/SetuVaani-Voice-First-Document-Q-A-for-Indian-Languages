"""Model-feedback harness.

Run each case in a suite through the relevant Sarvam model against the LIVE API,
capture the REAL output into `actual`, and write a machine-readable JSON report.
`severity` and `note` are left for a human to fill in after inspecting (and, for
TTS, listening to) the outputs.

Usage:
    python eval/run_eval.py --suite eval/suites/indic_hard.yaml --out eval/reports/
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from sarvamai import SarvamAI

# Reuse the exact markup logic the live pipeline uses (so the report reflects
# what TTS would actually receive).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.text_utils import looks_like_markdown, strip_markup  # noqa: E402
from eval.metrics import cer, percentile, wer  # noqa: E402

# Minimal grounding prompt — mirrors the API's intent without the full template.
LLM_SYSTEM = (
    "Answer using only the provided context, in the user's language, in plain "
    "spoken prose with no markdown, bullets, headings, or emojis. Be concise."
)


def _llm_answer(client, model: str, question: str, context: str | None) -> str:
    messages = [{"role": "system", "content": LLM_SYSTEM}]
    if context:
        messages.append({"role": "system", "content": f"CONTEXT:\n{context}"})
    messages.append({"role": "user", "content": question})
    r = client.chat.completions(model=model, messages=messages, temperature=0.2)
    return r.choices[0].message.content


def run_case(client, case: dict, out_dir: Path) -> dict:
    """Execute one case against the live API; return what actually happened."""
    model = case["model"]
    result: dict = {"actual": "", "extra": {}}

    # --- ASR (Saaras) ---
    if model.startswith("saaras"):
        path = Path(case["input"])
        if not path.exists():
            result["actual"] = f"SKIPPED: audio not found at {path}"
            return result
        with open(path, "rb") as f:
            r = client.speech_to_text.transcribe(file=f, model=model, mode="transcribe")
        result["actual"] = r.transcript
        result["extra"]["language_code"] = getattr(r, "language_code", None)
        ref = case.get("expected")
        if ref and r.transcript:
            try:  # WER/CER vs the expected transcript (skipped if jiwer missing)
                result["extra"]["wer"] = round(wer(ref, r.transcript), 3)
                result["extra"]["cer"] = round(cer(ref, r.transcript), 3)
            except Exception:
                pass

    # --- Translation (Sarvam-Translate / Mayura) ---
    elif model.startswith("sarvam-translate") or model.startswith("mayura"):
        kwargs = dict(
            input=case["input"],
            source_language_code=case.get("source_language_code", "auto"),
            target_language_code=case["target_language_code"],
            model=model,
        )
        if case.get("mode"):
            kwargs["mode"] = case["mode"]
        r = client.text.translate(**kwargs)
        result["actual"] = r.translated_text

    # --- LLM (sarvam-105b / sarvam-30b) ---
    elif model.startswith("sarvam-"):
        ans = _llm_answer(client, model, case["input"], case.get("context"))
        result["actual"] = ans
        result["extra"]["emitted_markdown"] = looks_like_markdown(ans)

    # --- TTS (Bulbul) ---
    elif model.startswith("bulbul"):
        r = client.text_to_speech.convert(
            text=case["input"],
            target_language_code=case.get("language", "hi-IN"),
            model=model,
            speaker=case.get("speaker", "shubh"),
        )
        wav = base64.b64decode("".join(r.audios))
        audio_path = out_dir / "audio" / f"{case['id']}.wav"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(wav)
        result["actual"] = f"LISTEN: {audio_path}"

    # --- Pipeline: LLM -> TTS (does markdown leak through?) ---
    elif model == "pipeline:llm-tts":
        raw = _llm_answer(client, case.get("llm_model", "sarvam-105b"),
                          case["input"], case.get("context"))
        cleaned = strip_markup(raw)
        result["actual"] = cleaned
        result["extra"] = {
            "llm_raw_output": raw,
            "llm_emitted_markdown": looks_like_markdown(raw),
            "cleaned_for_tts": cleaned,
        }

    # --- Pipeline: ASR -> LLM (does an ASR slip misroute the query?) ---
    elif model == "pipeline:asr-llm":
        path = Path(case["input"])
        if not path.exists():
            result["actual"] = f"SKIPPED: audio not found at {path}"
            return result
        with open(path, "rb") as f:
            tr = client.speech_to_text.transcribe(
                file=f, model=case.get("asr_model", "saaras:v3"), mode="transcribe")
        ans = _llm_answer(client, case.get("llm_model", "sarvam-105b"),
                          tr.transcript, case.get("context"))
        result["actual"] = ans
        result["extra"] = {"transcript": tr.transcript}

    else:
        result["actual"] = f"SKIPPED: unknown model '{model}'"
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a SetuVaani eval suite against the live Sarvam API.")
    ap.add_argument("--suite", required=True, help="Path to a suite YAML file")
    ap.add_argument("--out", default="eval/reports/", help="Where to write results")
    args = ap.parse_args()

    load_dotenv()
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        raise SystemExit("SARVAM_API_KEY not set (copy .env.example to .env and add your key).")
    client = SarvamAI(api_subscription_key=key)

    suite = yaml.safe_load(Path(args.suite).read_text(encoding="utf-8"))
    cases = suite["cases"] if isinstance(suite, dict) else suite
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for case in cases:
        print(f"running {case['id']} ({case['model']}) …")
        t0 = time.perf_counter()
        try:
            r = run_case(client, case, out_dir)
        except Exception as e:  # capture, never crash the whole run
            r = {"actual": f"ERROR: {type(e).__name__}: {e}", "extra": {}}
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        merged = {**case, "actual": r["actual"], "latency_ms": latency_ms}
        if r.get("extra"):
            merged["extra"] = r["extra"]
        results.append(merged)
        print(f"   actual: {str(r['actual'])[:110]}  ({latency_ms} ms)")

    # Aggregate quantitative metrics across the run.
    latencies = [m["latency_ms"] for m in results if "latency_ms" in m]
    wers = [m["extra"]["wer"] for m in results
            if isinstance(m.get("extra"), dict) and "wer" in m["extra"]]
    metrics: dict = {}
    if latencies:
        metrics["latency_p50_ms"] = round(percentile(latencies, 50), 1)
        metrics["latency_p95_ms"] = round(percentile(latencies, 95), 1)
    if wers:
        metrics["asr_mean_wer"] = round(sum(wers) / len(wers), 3)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {"suite": args.suite, "timestamp": stamp, "metrics": metrics, "results": results}
    (out_dir / f"results_{stamp}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if metrics:
        print("\n--- metrics ---")
        if latencies:
            print(f"latency  p50 {metrics['latency_p50_ms']:.0f} ms   "
                  f"p95 {metrics['latency_p95_ms']:.0f} ms   (n={len(latencies)})")
        if wers:
            print(f"ASR      mean WER {metrics['asr_mean_wer']:.3f}   (n={len(wers)})")

    print(f"\nWrote {len(results)} results -> {out_dir}/results_{stamp}.json (and latest.json)")
    print("Next: inspect outputs, listen to any TTS .wav files, and fill in")
    print("severity + note for the real failures in eval/REPORT.md.")


if __name__ == "__main__":
    main()
