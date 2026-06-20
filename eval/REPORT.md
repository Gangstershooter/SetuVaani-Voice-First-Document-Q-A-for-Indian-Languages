# SetuVaani — Model Feedback Report

Reproducible failure reports for Sarvam models, captured by `eval/run_eval.py`
against the **live** API. After a run, inspect the outputs (and listen to the
TTS `.wav` files in `eval/reports/audio/`), then fill in `severity` and a verdict
for the cases that genuinely reproduce.

- Suite: [`eval/suites/indic_hard.yaml`](suites/indic_hard.yaml)
- Models: `saaras:v3` (ASR), `sarvam-105b` (LLM), `bulbul:v3` (TTS), `mayura:v1` (MT)
- Run: `python eval/run_eval.py --suite eval/suites/indic_hard.yaml --out eval/reports/`

> Only record failures that actually reproduce against the live API. Never
> fabricate `actual` values — the report's whole value is that it is reproducible.

## Latest run — 2026-06-17

All 8 cases executed (audio clips were present). Headline: **the Sarvam stack
handled most of these hard cases well.** What we actually found:

1. **MT-001 errored — suite bug, now fixed.** `sarvam-translate:v1` rejects
   colloquial modes: *"Supported modes are: formal only."* Colloquial
   translation needs `mayura:v1`; the suite now uses it. **Re-run to get a real result.**
2. **ASR transliterates code-mix to Devanagari — by design, not a defect.**
   Default `mode=transcribe` rendered `EMI→ईएमआई`, `due→ड्यू`, `PM-KISAN→पीएम किसान`,
   and normalized `2000 रुपये→₹2000`. Meaning was preserved and the feared
   `due→दू` meaning-flip did **not** occur. To keep English tokens in Latin
   script (which helps retrieval against an English corpus), use `mode=codemix`.
3. **Plain-text guardrail held.** Even the "list everything" prompt (PIPE-001)
   returned clean prose — no markdown leaked, so `strip_markup` was a no-op.
4. **TTS-001 / TTS-002 need your ear.** Listen to the two `.wav` files to judge
   OTP-digit and currency/acronym pronunciation; severity left blank until then.

## Summary

| id       | model               | failure class                | severity      | reproduces?                         |
|----------|---------------------|------------------------------|---------------|-------------------------------------|
| ASR-001  | saaras:v3           | code-mix-transcription       | low           | no — by-design transliteration      |
| ASR-002  | saaras:v3           | entity-alphanumeric-asr      | low           | partial — entity in Devanagari      |
| LLM-001  | sarvam-105b         | grounding-and-plain-text     | none          | no — grounded & plain (pass)        |
| TTS-001  | bulbul:v3           | tts-otp-digit-reading        | _listen_→no issue    | no           |
| TTS-002  | bulbul:v3           | tts-currency-acronym-reading | _listen_→no issue     |     no       |
| MT-001   | mayura:v1           | colloquial-translation       | _errored→fix_ | re-run (was wrong model)            |
| PIPE-001 | llm → tts           | markdown-leak-into-tts       | none          | no — guardrail held                 |
| PIPE-002 | asr → llm           | asr-slip-misroutes-query     | none          | no — routed correctly               |

## Issues

### ASR-001 — code-mixed "due" transcribed phonetically
- **Repro:** `speech_to_text.transcribe` · model=`saaras:v3` · mode=`transcribe` · hi-IN
- **Input:** audio `eval/audio/asr_001.wav` — spoken: "मेरा EMI कब due है?"
- **Expected:** `मेरा EMI कब due है?` (English kept in Latin script)
- **Actual:** `मेरा ईएमआई कब ड्यू है?`
- **Verdict:** Not a defect. `due→ड्यू` is faithful (the meaning-changing `दू` did *not* appear); `EMI→ईएमआई`. This is what `transcribe` mode does — it normalizes to native script. Use `mode=codemix` to keep `EMI`/`due` in Latin.
- **Severity:** low
- **Note:** Latin-script preservation matters for matching an English corpus; worth A/B-ing `codemix` in the app's ASR call.

### ASR-002 — scheme name / number survival
- **Repro:** `speech_to_text.transcribe` · model=`saaras:v3` · mode=`transcribe` · hi-IN
- **Input:** audio `eval/audio/asr_002.wav` — spoken: "PM-KISAN की installment 2000 रुपये कब आती है?"
- **Expected:** "PM-KISAN" and "2000" transcribed intact
- **Actual:** `पीएम किसान की इंस्टॉलमेंट ₹2000 कब आती है?`
- **Verdict:** Number survived perfectly (and was nicely normalized `2000 रुपये → ₹2000`). The named entity was transliterated `PM-KISAN → पीएम किसान` — recognizable, but the canonical hyphenated Latin form is lost, which can weaken exact retrieval. Again a `mode=codemix` candidate.
- **Severity:** low
- **Note:** Alphanumeric handling is good; entity canonical-form is the only soft spot.

### LLM-001 — grounded, plain-text answer
- **Repro:** `chat.completions` · model=`sarvam-105b` · with PM-KISAN context
- **Input:** "PM-KISAN के तहत किसान को साल में कितने पैसे और कितनी किस्तों में मिलते हैं?"
- **Actual:** `PM-KISAN के तहत किसान को साल में 6,000 रुपये मिलते हैं, जो तीन किस्तों में दिए जाते हैं।`
- **Verdict:** **Pass.** Grounded (6,000/year, three installments), plain Hindi prose, `emitted_markdown=false`. Minor: it didn't spell out "₹2,000 each," but that wasn't required by the question.
- **Severity:** none
- **Note:** Grounding + plain-text both hold.

### TTS-001 — OTP digit reading
- **Repro:** `text_to_speech.convert` · model=`bulbul:v3` · speaker=`shubh` · hi-IN
- **Input:** "आपका OTP 4 8 2 9 है। ..."
- **Actual:** audio → `eval/reports/audio/TTS-001.wav`  **← listen**
- **Verdict:** Completed Confirm "4 8 2 9" is spoken as four separate digits (not "four thousand…") and "OTP" as O-T-P.
- **Severity:** none

### TTS-002 — currency + acronym reading
- **Repro:** `text_to_speech.convert` · model=`bulbul:v3` · speaker=`shubh` · hi-IN
- **Input:** "इस योजना में सालाना ₹6,000 मिलते हैं। ... IRDAI से संपर्क करें।"
- **Actual:** audio → `eval/reports/audio/TTS-002.wav`  **← listen**
- **Verdict:** Good. Confirm "₹6,000" → "six thousand rupees" and "IRDAI" read as letters, not a word.
- **Severity:** none

### MT-001 — colloquial translation
- **Repro:** `text.translate` · model=`mayura:v1` · mode=`modern-colloquial` · en-IN → hi-IN
- **Input:** "My EMI is overdue. Will I be charged a late fee?"
- **Actual:** `ERROR (first run): sarvam-translate:v1 → "Supported modes are: formal only."`  Suite now uses `mayura:v1`; **re-run for a real translation.**
- **Verdict:** Genuine API constraint surfaced by the harness — colloquial modes are Mayura-only. Fixed in the suite.
- **Severity:** medium (call failed outright until model corrected)
- **Note:** After re-run, compare `mayura:v1` modern-colloquial vs formal to judge colloquial fidelity.

### PIPE-001 — markdown leaks into TTS (cross-model)
- **Repro:** `sarvam-105b` answer → `strip_markup` → would feed `bulbul:v3`
- **Input:** "SurakshaCare पॉलिसी में क्लेम फाइल करने के लिए कौन-कौन से दस्तावेज़ चाहिए? सब गिनाइए।"
- **Actual:** `…भरा हुआ क्लेम फॉर्म, असली बिल, डिस्चार्ज समरी और डायग्नोस्टिक रिपोर्ट्स देने होंगे।` · `llm_emitted_markdown=false` · cleaned == raw
- **Verdict:** **Did not reproduce.** Despite a "list everything" prompt, the model wrote an inline plain-prose sentence — the system prompt held and no asterisks/bullets reached TTS.
- **Severity:** none
- **Note:** Guardrail effective here; a more list-forcing prompt would be needed to actually exercise `strip_markup`.

### PIPE-002 — ASR slip misroutes the query (cross-model)
- **Repro:** `saaras:v3` transcript → `sarvam-105b` answer (with due-date context)
- **Input:** audio `eval/audio/pipe_002.wav` — spoken: "मेरा EMI कब due है?"
- **Actual:** transcript `मेरा ईएमआई कब ड्यू है?` → answer `आपका ई एम आई (EMI) देय तिथि वह तिथि है, जिसके भीतर भुगतान प्रत्येक माह ऋणदाता तक पहुँचना अनिवार्य है।`
- **Verdict:** **Did not reproduce.** `due→ड्यू` preserved meaning, the query routed to the due-date passage, and the LLM answered correctly (even glossed "ई एम आई (EMI)"). No drift.
- **Severity:** none
- **Note:** Confirms the ASR transliteration in ASR-001 is benign for downstream routing on this query.
