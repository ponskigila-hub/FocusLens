"""Local FocusLens video upload demo."""

import os
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import altair as alt
import cv2
import streamlit as st

from scripts.demo_inference import CLASSES, DEFAULT_CHECKPOINT, FRAMES, MIN_FACES, load_model, predict_video


@st.cache_resource(show_spinner=False)
def cached_model(path, modified_ns):
    # The file timestamp invalidates the resource when a checkpoint is replaced.
    return load_model(path)


st.set_page_config(page_title="FocusLens", layout="centered")
st.title("FocusLens")
st.markdown("### Estimasi engagement dari video")
st.write("Unggah klip satu orang berdurasi sekitar 10 detik. Pastikan wajah terlihat dengan jelas.")
st.caption("Video diproses secara lokal. Salinan sementara dihapus setelah analisis.")

upload = st.file_uploader("Klip video", type=["mp4", "avi", "mov", "webm"], max_upload_size=100)
analyze = st.button("Analisis video", type="primary", disabled=upload is None)

if analyze and upload is not None:
    path = Path(os.environ.get("FOCUSLENS_CHECKPOINT", DEFAULT_CHECKPOINT))
    try:
        with st.spinner("Membaca video dan menjalankan model…"):
            model, epoch = cached_model(path, path.stat().st_mtime_ns)
            with TemporaryDirectory(prefix="focuslens-") as temp:
                video = Path(temp) / f"clip{Path(upload.name).suffix.lower()}"
                video.write_bytes(upload.getbuffer())
                result = predict_video(video, model)
    except FileNotFoundError:
        st.error("Checkpoint M2 belum tersedia. Atur FOCUSLENS_CHECKPOINT ke file best.pt hasil training penuh.")
    except (cv2.error, KeyError, OSError, RuntimeError, UnpicklingError, ValueError):
        st.error("Analisis gagal. Periksa checkpoint M2 atau coba unggah ulang klip dengan format yang didukung.")
    else:
        st.divider()
        if result["status"] == "decode_failure":
            st.warning(f"Video tidak bisa dibaca pada {FRAMES} posisi. Coba klip yang lebih panjang atau MP4 lain.")
        elif result["status"] == "insufficient_faces":
            st.warning(
                f"Wajah hanya terdeteksi di {result['detected_faces']} dari {FRAMES} frame. "
                f"Minimal {MIN_FACES} diperlukan untuk menampilkan estimasi."
            )
        else:
            st.subheader(f"Estimasi klip · {CLASSES[result['predicted_class']]}")
            values = [{"Kelas": label, "Skor": score} for label, score in zip(CLASSES, result["scores"])]
            chart = alt.Chart(alt.Data(values=values)).mark_bar(color="#218275", cornerRadiusEnd=3).encode(
                x=alt.X("Skor:Q", title="Skor model", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Kelas:N", title=None, sort=list(CLASSES)),
                tooltip=["Kelas:N", alt.Tooltip("Skor:Q", format=".1%")],
            ).properties(height=160)
            st.altair_chart(chart, width="stretch")
            st.caption("Skor menunjukkan keluaran model untuk tiap kelas. Skor belum dikalibrasi.")
            quality, preprocessing, inference = st.columns(3)
            quality.metric("Frame dengan wajah", f"{result['detected_faces']}/{FRAMES}")
            preprocessing.metric("Preprocessing", f"{result['preprocessing_ms']:.0f} ms")
            inference.metric("Inferensi CPU", f"{result['inference_ms']:.0f} ms")
            st.caption(f"MobileNetV3-Small M2 · epoch {epoch}")

st.divider()
st.caption(
    "Demo penelitian untuk refleksi sukarela. Model sering keliru pada engagement rendah. "
    "Gunakan pengamatan langsung untuk keputusan tentang konsentrasi atau kinerja siswa."
)
