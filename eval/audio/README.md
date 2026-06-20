# Eval audio inputs

The ASR and pipeline cases in `../suites/indic_hard.yaml` need short spoken
audio clips. Record these yourself (phone voice recorder or the Streamlit UI's
mic) and save them here with the exact filenames below. WAV, mono, 16 kHz is
ideal; the demo also accepts telephony-grade 8 kHz.

| file            | say this (Hindi, code-mixed) |
|-----------------|------------------------------|
| `asr_001.wav`   | मेरा EMI कब due है?           |
| `asr_002.wav`   | PM-KISAN की installment 2000 रुपये कब आती है? |
| `pipe_002.wav`  | मेरा EMI कब due है?           |

`run_eval.py` skips any case whose audio file is missing (it records
`SKIPPED: audio not found …` instead of failing), so the text/LLM/TTS cases
still run without these clips.

This folder is for inputs you provide; nothing here is generated.
