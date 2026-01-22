import streamlit as st
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHUNK_SECONDS = 4
MODEL_SIZE = "small"

st.set_page_config(page_title="TranscriptAI", layout="centered")
st.title("🎙️ TranscriptAI (Offline Whisper)")
st.write("✅ Record in chunks → Stop → Full transcription at the end")

@st.cache_resource
def load_model():
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

model = load_model()

# session state
if "audio_chunks" not in st.session_state:
    st.session_state.audio_chunks = []

if "is_recording" not in st.session_state:
    st.session_state.is_recording = False

if "final_text" not in st.session_state:
    st.session_state.final_text = ""


def record_one_chunk():
    audio = sd.rec(int(CHUNK_SECONDS * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1,
                   dtype="float32")
    sd.wait()
    return audio.flatten()


col1, col2, col3 = st.columns(3)

with col1:
    if st.button("✅ Start Recording"):
        st.session_state.audio_chunks = []
        st.session_state.final_text = ""
        st.session_state.is_recording = True

with col2:
    if st.button("🛑 Stop & Transcribe"):
        st.session_state.is_recording = False

with col3:
    if st.button("🧹 Clear"):
        st.session_state.audio_chunks = []
        st.session_state.final_text = ""
        st.session_state.is_recording = False
        st.rerun()


# ✅ Recording mode: keep collecting chunks (NO transcription here)
if st.session_state.is_recording:
    st.warning("🎙️ Recording... keep speaking (records every 4 sec)")
    chunk = record_one_chunk()
    st.session_state.audio_chunks.append(chunk)

    st.write(f"✅ Chunks recorded: {len(st.session_state.audio_chunks)}")
    st.rerun()


# ✅ Stop pressed: transcribe everything once
if (not st.session_state.is_recording) and len(st.session_state.audio_chunks) > 0 and st.session_state.final_text == "":
    st.info("⏳ Transcribing full recording...")

    full_audio = np.concatenate(st.session_state.audio_chunks)

    segments, info = model.transcribe(full_audio, language=None, beam_size=5)

    text = ""
    for seg in segments:
        text += seg.text

    st.session_state.final_text = text.strip()

    if st.session_state.final_text:
        st.success("✅ Transcription Completed!")
    else:
        st.warning("⚠️ No speech detected.")

    st.text_area("📝 Transcript Output", st.session_state.final_text, height=350)

else:
    st.text_area("📝 Transcript Output", st.session_state.final_text, height=350)
