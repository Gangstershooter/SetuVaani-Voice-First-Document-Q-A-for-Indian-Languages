"""Streamlit voice UI for SetuVaani.

Start the API first (uvicorn app.api:app --reload), then:
    streamlit run app/ui.py
"""
import base64
import os

import requests
import streamlit as st

API_URL = os.getenv("SETUVAANI_API_URL", "http://localhost:8000")

st.set_page_config(page_title="SetuVaani", page_icon="🪔")
st.title("🪔 SetuVaani")
st.caption("Ask a question out loud about your documents — get a spoken answer in your language.")

# Record from the mic (built into Streamlit) or upload an audio file.
recorded = st.audio_input("Record your question")
uploaded = st.file_uploader("…or upload an audio file", type=["wav", "mp3", "m4a", "ogg"])
audio_file = recorded or uploaded

if audio_file and st.button("Ask", type="primary"):
    with st.spinner("Transcribing, retrieving, answering…"):
        try:
            files = {"audio": (getattr(audio_file, "name", "question.wav"), audio_file.getvalue())}
            resp = requests.post(f"{API_URL}/ask", files=files, timeout=120)
        except requests.RequestException as e:
            st.error(f"Could not reach the API at {API_URL}. Is it running?  ({e})")
            st.stop()

    if resp.status_code != 200:
        try:
            err = resp.json().get("error", resp.text)
        except ValueError:
            err = resp.text or f"HTTP {resp.status_code}"
        st.error(err)
        st.stop()

    data = resp.json()

    st.subheader("You asked")
    st.write(f"**{data['transcript']}**")
    st.caption(f"detected language: {data['language_code']}")
    if data.get("vad"):
        v = data["vad"]
        st.caption(
            f"🎚️ VAD trimmed {v['original_seconds']}s → {v['speech_seconds']}s "
            f"of speech across {v['num_segments']} segment(s)"
        )

    st.subheader("Answer")
    if not data.get("grounded", True):
        st.warning(
            f"⚠️ Low retrieval confidence ({data.get('confidence')}) — "
            "the answer may not be grounded in your documents."
        )
    st.write(data["answer"])
    if data.get("audio_base64"):
        st.audio(base64.b64decode(data["audio_base64"]), format="audio/wav")

    with st.expander("Cited sources"):
        for s in data["sources"]:
            st.markdown(f"**{s['source']}** · chunk {s['chunk_id']} · score {s['score']}")
            st.write(s["text"])
