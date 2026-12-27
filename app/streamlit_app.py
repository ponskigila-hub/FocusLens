"""FocusLens: estimasi Fokus / Bosan / Terdistraksi dari webcam atau video.

streamlit run app/streamlit_app.py
"""
import os
import tempfile
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from focuslens.inference import (CROP_INTERVAL, FRAMES, LIVE_CROPS, LIVE_STEPS, STEP_INTERVAL, STEPS, FaceTracker,
                                 live_signal, load_model, predict)
from focuslens.labels import CLASSES
from focuslens.landmarks import DIM, LANDMARKER, FaceDescriber, summarize
from focuslens.preprocess import DETECTOR, FaceCropper, crop

UPDATE_EVERY = 0.5  # detik antar-prediksi per wajah setelah buffer penuh
BGR = {"Fokus": (143, 157, 42), "Bosan": (106, 196, 233), "Terdistraksi": (81, 111, 231)}
SIGNAL_BGR = (246, 92, 139)

st.set_page_config(page_title="FocusLens", layout="wide")
st.title("FocusLens")
st.caption("Estimasi pola visual **Fokus / Bosan / Terdistraksi** per wajah, dari model yang dilatih pada DAiSEE. "
           "Ini estimasi dari klip pendek, bukan penilaian konsentrasi atau kemampuan mahasiswa.")

checkpoints = sorted({*Path("models").glob("*.pt"), *Path("runs").glob("*/best.pt")}, key=str)
default = os.environ.get("FOCUSLENS_CHECKPOINT")
if default and Path(default) not in checkpoints:
    checkpoints.insert(0, Path(default))
if not checkpoints:
    st.error("Belum ada checkpoint. Letakkan model di `models/` atau set `FOCUSLENS_CHECKPOINT`.")
    st.stop()
if not DETECTOR.exists():
    st.error(f"Detektor wajah tidak ditemukan: `{DETECTOR}`. Lihat README bagian Preprocessing.")
    st.stop()

ckpt = st.sidebar.selectbox("Checkpoint", checkpoints, format_func=str,
                            index=checkpoints.index(Path(default)) if default else 0)
mode = st.sidebar.radio("Input", ["Webcam", "Upload video"])


@st.cache_resource
def get_model(path: str):
    return load_model(Path(path))


@st.cache_resource
def get_describer():
    return FaceDescriber(LANDMARKER)


@st.cache_resource
def get_cropper():
    return FaceCropper(DETECTOR)


model, cfg = get_model(str(ckpt))
fusion = bool(cfg.get("behavior"))  # E6 juga membaca mata, ekspresi, dan gerak kepala
if fusion and not LANDMARKER.exists():
    st.error(f"Model landmark tidak ditemukan: `{LANDMARKER}`. Lihat README bagian Preprocessing.")
    st.stop()
st.sidebar.markdown(f"**Model:** {cfg['exp']} · {cfg['backbone']} · {cfg['temporal']}")


def label_text(probs) -> tuple[str, str]:
    i = int(np.argmax(probs))
    return CLASSES[i], f"{CLASSES[i]} {probs[i]:.0%}"


if mode == "Webcam":
    need = LIVE_CROPS if fusion else FRAMES  # jendela pendek baru diuji untuk E6
    st.markdown(f"Hadap kamera. Estimasi model muncul setelah ±{need * CROP_INTERVAL:.0f} detik, lalu terus diperbarui. "
                "**Menoleh**, **mata tertutup**, dan **wajah tidak terlihat** langsung ditandai.")
    if st.session_state.get("ckpt") != ckpt:  # ganti model: buffer lama tidak cocok
        st.session_state.ckpt = ckpt
        st.session_state.tracker, st.session_state.lock, st.session_state.log = FaceTracker(), threading.Lock(), []
    tracker, lock, log = st.session_state.tracker, st.session_state.lock, st.session_state.log
    cropper, describer = get_cropper(), get_describer() if fusion else None

    def callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = time.monotonic()
        with lock:
            faces = cropper.detect(rgb)
            tracks = tracker.update(faces, [crop(rgb, f["box"], 112) for f in faces], t,
                                    (lambda box: describer(rgb, box)) if fusion else None)
            for tr in tracks:
                signal = live_signal(tr) if fusion else None
                if len(tr["crops"]) >= need and t - tr.get("pred_t", -np.inf) >= UPDATE_EVERY:
                    behavior = summarize(np.stack(list(tr["behavior"])[-LIVE_STEPS:])[None]) if fusion else None
                    tr["probs"], tr["pred_t"] = predict(model, np.stack(list(tr["crops"])[-need:])[None], behavior)[0], t
                    log.append((time.strftime("%H:%M:%S"), tr["id"], *map(float, tr["probs"]), signal))
                x, y, w, h = tr["box"]
                if signal:
                    name, text = None, f"#{tr['id']} {signal}"
                elif tr["probs"] is None:
                    name, text = None, f"#{tr['id']} mengumpulkan {len(tr['crops'])}/{need}"
                else:
                    name, text = label_text(tr["probs"])
                    text = f"#{tr['id']} {text}"
                color = SIGNAL_BGR if signal else BGR.get(name, (200, 200, 200))
                cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                cv2.putText(img, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if not tracks:
                cv2.putText(img, "Wajah tidak terlihat", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, SIGNAL_BGR, 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    webrtc_streamer(key="focuslens", video_frame_callback=callback,
                    media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
                    async_processing=True)

    @st.fragment(run_every=2.0)
    def session_summary():
        with lock:
            df = pd.DataFrame(list(log), columns=["waktu", "wajah", *CLASSES, "sinyal"])
        if df.empty:
            return
        st.subheader("Ringkasan sesi")
        df["estimasi"] = [CLASSES[k] for k in df[list(CLASSES)].to_numpy().argmax(1)]
        status = df["sinyal"].fillna(df["estimasi"])  # saat ada sinyal, estimasi model tidak dihitung
        share = pd.crosstab(df["wajah"], status, normalize="index")
        share = share.reindex(columns=[*CLASSES, *(c for c in share if c not in CLASSES)], fill_value=0)
        st.dataframe(share.style.format("{:.0%}"), width="stretch")
        st.download_button("Unduh riwayat (CSV)", df.to_csv(index=False), "focuslens_sesi.csv", "text/csv")
        if st.button("Mulai sesi baru"):
            with lock:
                log.clear()

    session_summary()

else:
    st.markdown(f"Video dianalisis per jendela {FRAMES * CROP_INTERVAL:.0f} detik (geser 5 detik) "
                "untuk **wajah terbesar** di setiap frame.")
    upload = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    if upload:
        with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as f:
            f.write(upload.read())
        cap = cv2.VideoCapture(f.name)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            cropper, describer = get_cropper(), get_describer() if fusion else None
            crops, steps, i = [], [], 0  # wajah terbesar pada laju CNN dan pada laju fitur perilaku
            with st.spinner("Menganalisis wajah…"):
                while cap.grab():
                    t = i / fps
                    need_crop, need_step = t >= len(crops) * CROP_INTERVAL, fusion and t >= len(steps) * STEP_INTERVAL
                    if need_crop or need_step:
                        rgb = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                        big = max(cropper.detect(rgb), key=lambda f: f["box"][2] * f["box"][3], default=None)
                        if need_crop:
                            crops.append(crop(rgb, big["box"], 112) if big else None)
                        if need_step:
                            steps.append(describer(rgb, big["box"]) if big else np.full(DIM, np.nan, np.float32))
                    i += 1
        finally:  # video pengguna selalu dihapus, juga saat gagal dibaca
            cap.release()
            os.unlink(f.name)

        windows, behavior = [], []
        for s in range(0, max(len(crops) - FRAMES + 1, 0), FRAMES // 2):
            win = crops[s:s + FRAMES]
            seen = [j for j, c in enumerate(win) if c is not None]
            if len(seen) >= FRAMES // 2:  # sama dengan syarat preprocessing: minimal 8 dari 16 wajah
                start = s * CROP_INTERVAL
                clip = np.stack([win[min(seen, key=lambda k: abs(k - j))] for j in range(FRAMES)])
                windows.append((start, start + FRAMES * CROP_INTERVAL, clip))
                if fusion:
                    k = round(start / STEP_INTERVAL)
                    behavior.append(summarize(np.stack(steps[k:k + STEPS])[None])[0])
        if not windows:
            st.warning(f"Tidak ada jendela {FRAMES * CROP_INTERVAL:.0f} detik dengan wajah yang cukup terdeteksi.")
        else:
            probs = predict(model, np.stack([w[2] for w in windows]), np.stack(behavior) if fusion else None)
            df = pd.DataFrame(probs, columns=CLASSES)
            df.insert(0, "mulai (s)", [round(w[0], 1) for w in windows])
            df.insert(1, "selesai (s)", [round(w[1], 1) for w in windows])
            df.insert(2, "estimasi", [CLASSES[k] for k in probs.argmax(1)])
            counts = df["estimasi"].value_counts()
            cols = st.columns(len(CLASSES))
            for c, name in zip(cols, CLASSES):
                c.metric(f"{name} (% jendela)", f"{counts.get(name, 0) / len(df):.0%}")
            if len(df) > 1:
                st.line_chart(df.set_index("mulai (s)")[list(CLASSES)], color=["#%02X%02X%02X" % BGR[c][::-1] for c in CLASSES])
            else:  # satu jendela: garis tidak terlihat, tampilkan probabilitas sebagai batang
                st.bar_chart(df[list(CLASSES)].T.rename(columns={0: "probabilitas"}))
            st.dataframe(df.style.format({c: "{:.0%}" for c in CLASSES}), width="stretch")
