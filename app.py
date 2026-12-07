"""Local FocusLens demo for a fixed classroom camera or one person."""

import os
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import altair as alt
import cv2
import streamlit as st

from scripts.classroom_inference import WINDOW_SECONDS, predict_classroom_video
from scripts.demo_inference import (
    CLASSES, DEFAULT_CHECKPOINT, DISPLAY_CLASSES, FRAMES, MIN_FACES, load_model, predict_video,
)


@st.cache_resource(show_spinner=False)
def cached_model(path, modified_ns):
    # The file timestamp invalidates the resource when a checkpoint is replaced.
    return load_model(path)


def current_model():
    path = Path(os.environ.get("FOCUSLENS_CHECKPOINT", DEFAULT_CHECKPOINT))
    return cached_model(path, path.stat().st_mtime_ns)


def face_visibility(detected_frames):
    return f"{detected_frames / FRAMES:.0%} ({detected_frames}/{FRAMES})"


def classroom_summary(rows, *, live=False):
    if not rows:
        st.info("Tidak ada wajah yang terdeteksi pada jendela video ini.")
        return
    estimated = sum(row["predicted_class"] is not None for row in rows)
    coverage, skipped = st.columns(2)
    coverage.metric("Track dengan estimasi", f"{estimated}/{len(rows)}")
    skipped.metric("Track tanpa estimasi", len(rows) - estimated)
    st.table([
        {"Track": f"#{row['id']}", "Keterlihatan wajah": face_visibility(row["detected_frames"]),
         "Engagement visual": DISPLAY_CLASSES[row["predicted_class"]] if row["predicted_class"] is not None else "—",
         "Status": {"predicted": "Estimasi tersedia", "insufficient_faces": "Frame wajah kurang",
                    "ambiguous_track": "Pelacakan ambigu",
                    "face_not_visible": "Wajah tidak terlihat saat ini"}[row["status"]]}
        for row in rows
    ])
    detail = " pada jendela terakhir yang lengkap" if live else " pada klip ini"
    st.caption(f"Keterlihatan adalah persentase sampel dengan wajah terdeteksi{detail}.")
    if live and any(row["status"] == "face_not_visible" for row in rows):
        st.caption("Estimasi disembunyikan saat wajah terlewat pada sampel terbaru.")


def uploaded_demo(group):
    st.write("Unggah klip sekitar 10 detik dari kamera depan yang menghadap peserta."
             if group else "Unggah klip satu orang sekitar 10 detik dengan wajah yang terlihat jelas.")
    st.caption("Salinan sementara video dihapus setelah analisis.")
    upload = st.file_uploader("Klip video", type=["mp4", "avi", "mov", "webm"], max_upload_size=100)
    if not st.button("Analisis video", type="primary", disabled=upload is None) or upload is None:
        return
    try:
        with st.spinner("Membaca video dan menjalankan model…"):
            model, epoch = current_model()
            with TemporaryDirectory(prefix="focuslens-") as temp:
                video = Path(temp) / f"clip{Path(upload.name).suffix.lower()}"
                video.write_bytes(upload.getbuffer())
                result = (predict_classroom_video if group else predict_video)(video, model)
    except FileNotFoundError:
        st.error("Checkpoint M2 belum tersedia. Atur FOCUSLENS_CHECKPOINT ke file best.pt hasil training penuh.")
    except (cv2.error, KeyError, OSError, RuntimeError, UnpicklingError, ValueError):
        st.error("Analisis gagal. Periksa checkpoint M2 atau coba unggah ulang klip dengan format yang didukung.")
    else:
        st.divider()
        if result is None or result.get("status") == "decode_failure":
            st.warning(f"Video tidak bisa dibaca pada {FRAMES} posisi. Coba klip yang lebih panjang atau MP4 lain.")
        elif group:
            st.image(result["preview"], channels="BGR", caption="Satu frame dengan ID track yang terlihat")
            classroom_summary(result["rows"])
            st.caption(f"Total analisis {result['analysis_ms']:.0f} ms · M2 epoch {epoch}")
        elif result["status"] == "insufficient_faces":
            st.warning(
                f"Keterlihatan wajah {face_visibility(result['detected_faces'])}. "
                f"Minimal {MIN_FACES} diperlukan untuk menampilkan estimasi."
            )
        else:
            selected = result["predicted_class"]
            st.subheader(f"Engagement visual · {DISPLAY_CLASSES[selected]}")
            st.write(f"Menurut model, pola visual di klip ini paling mirip kelas **{CLASSES[selected]}** pada data latih.")
            values = [{"Kelas": label, "Skor": score} for label, score in zip(DISPLAY_CLASSES, result["scores"])]
            chart = alt.Chart(alt.Data(values=values)).mark_bar(color="#218275", cornerRadiusEnd=3).encode(
                x=alt.X("Skor:Q", title="Skor model", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Kelas:N", title=None, sort=list(DISPLAY_CLASSES)),
                tooltip=["Kelas:N", alt.Tooltip("Skor:Q", format=".1%")],
            ).properties(height=160)
            st.altair_chart(chart, width="stretch")
            st.caption("Skor menunjukkan pilihan relatif model. Skor 70% tidak berarti peserta fokus selama 70% waktu.")
            quality, preprocessing, inference = st.columns(3)
            quality.metric("Keterlihatan wajah", face_visibility(result["detected_faces"]))
            preprocessing.metric("Preprocessing", f"{result['preprocessing_ms']:.0f} ms")
            inference.metric("Inferensi CPU", f"{result['inference_ms']:.0f} ms")
            st.caption(f"MobileNetV3-Small M2 · epoch {epoch}")


def camera_demo():
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    from scripts.classroom_camera import ClassroomVideoProcessor

    st.write("Pilih kamera depan yang menghadap peserta. Aplikasi mengambil sampel setiap sekitar 0,7 detik.")
    try:
        model, _ = current_model()
    except (FileNotFoundError, KeyError, OSError, RuntimeError, UnpicklingError, ValueError):
        st.error("Checkpoint M2 belum bisa dibuka. Periksa pengaturan FOCUSLENS_CHECKPOINT.")
        return
    preview_panel, summary_panel = st.columns([3, 2])
    with preview_panel:
        context = webrtc_streamer(
            key="focuslens-classroom-camera", mode=WebRtcMode.SENDRECV, rtc_configuration={"iceServers": []},
            media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}},
                                      "audio": False},
            video_processor_factory=lambda: ClassroomVideoProcessor(model), async_processing=True,
            translations={"start": "Mulai kamera", "stop": "Hentikan kamera", "select_device": "Pilih kamera"},
        )

    @st.fragment(run_every=1)
    def live_summary():
        processor = context.video_processor
        if processor is None or not context.state.playing:
            return
        windows, rows, collected = processor.live.snapshot
        if windows == 0:
            st.info(f"Mengumpulkan {collected}/{FRAMES} frame. Hasil pertama sekitar {WINDOW_SECONDS} detik.")
        else:
            st.subheader(f"Ringkasan jendela {windows}")
            classroom_summary(rows, live=True)

    with summary_panel:
        live_summary()


st.set_page_config(page_title="FocusLens", layout="wide")
st.title("FocusLens")
st.markdown("### Estimasi engagement dari kamera depan")
with st.expander("Apa arti hasil ini?"):
    st.write(
        "Hasil berlaku untuk klip atau jendela video yang ditampilkan. Model membandingkan pola visual "
        "wajah dengan empat kelas yang dianotasi di DAiSEE."
    )
    st.table([{"Label di aplikasi": label, "Kelas DAiSEE": original}
              for label, original in zip(DISPLAY_CLASSES, CLASSES)])
    st.write(
        "Contoh: #2 Tinggi berarti wajah dengan ID sementara #2 paling cocok dengan kelas High "
        "menurut model pada jendela itu. Gunakan hasil sebagai bahan refleksi. "
        "Engagement sebenarnya tetap perlu dikonfirmasi, misalnya dengan bertanya langsung kepada peserta."
    )
    st.caption(
        "Keterlihatan 75% berarti wajah terdeteksi di 12 dari 16 sampel. Ini mengukur cakupan kamera. "
        "Model sering keliru pada dua kelas rendah. Tanda — berarti estimasi tidak tersedia."
    )
mode = st.radio("Sumber video", ("Video kelas", "Kamera langsung", "Satu wajah"), horizontal=True)
if mode == "Kamera langsung":
    camera_demo()
else:
    uploaded_demo(group=mode == "Video kelas")

st.divider()
st.caption(
    "Demo penelitian dengan peserta yang bersedia. ID track sementara mengikuti posisi wajah dalam sesi. "
    "Gunakan pengamatan langsung untuk keputusan tentang konsentrasi atau kinerja siswa."
)
