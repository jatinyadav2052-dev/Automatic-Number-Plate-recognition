# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Local Streamlit interface for the project's image and video ANPR pipeline."""

import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import cv2
import pandas as pd
import streamlit as st

from src.detect_plate import MODEL_PATH, ROOT, decode_image, inference_device
from src.ocr_plate import annotate_image, make_reader, recognize_image
from src.train_detector import setup_local_caches


TITLE = "Automatic Number Plate Recognition System"
TEMP = ROOT / "output" / "install-temp"
VIDEO_SECONDS = 24
SAMPLE_INTERVAL = 2
MAX_SAMPLES = 12
MAX_PREVIEWS = 6
COLUMNS = ["Recognized plate", "Detection confidence", "OCR confidence", "Status", "Frame"]

# The theme defines the palette. CSS adds the banner and surfaces for named sections.
PAGE_STYLE = """
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 80rem;
    padding-inline: clamp(1rem, 3vw, 2.5rem);
}
.st-key-hero {
    background: linear-gradient(115deg, #14283F 35%, #1A405E);
    border-radius: 1rem;
    border-left: 5px solid #0891B2;
    padding: clamp(1.5rem, 4vw, 3rem);
    box-shadow: 0 10px 24px #14283F1A;
}
.st-key-hero h1 {
    color: #FFFFFF;
    font-size: clamp(1.95rem, 4vw, 3.2rem);
    line-height: 1.15;
    padding: 0;
}
.st-key-hero p { color: #D7E8F6; font-size: 1.05rem; }
.st-key-upload_card, .st-key-image_results, .st-key-video_results, .st-key-results_panel {
    background: #FFFFFF;
    border: 1px solid #D5E2EC;
    border-radius: 1rem;
    padding: clamp(1rem, 2.5vw, 1.75rem);
    box-shadow: 0 4px 16px #14283F0D;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
    background: #EAF4FC;
    border: 1px dashed #90B8D0;
}
.st-key-upload_card [data-testid="stButton"] { max-width: 20rem; }
.st-key-upload_card button[data-testid="stBaseButton-primary"]:enabled p {
    color: #FFFFFF;
    font-size: 1.2rem;
    font-weight: 700;
}
.st-key-input_mode [role="radiogroup"] > label {
    flex: 1;
    margin: 0;
    padding: 0.55rem 0.65rem;
    border: 1px solid #45647F;
    border-radius: 0.65rem;
    background: #203952;
}
.st-key-input_mode [role="radiogroup"] > label:has(input:checked) { border-color: #67E8F9; }
.st-key-detector_metric {
    background: #203952;
    border-radius: 0.75rem;
}
.st-key-detector_metric [data-testid="stMetricValue"] { color: #67E8F9; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #D7E8F6; }
.st-key-image_results img, .st-key-video_results img { border-radius: 0.65rem; }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_models():
    setup_local_caches()
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("The trained detector is missing. Run setup_models.py as described in README.md.")
    device = inference_device()
    detector = YOLO(str(MODEL_PATH))
    reader = make_reader(gpu=device != "cpu")
    return detector, reader, device, Lock()


def process_frame(image, confidence, frame_number=None):
    detector, reader, device, lock = load_models()
    # Cached models are shared across sessions. Run one inference call at a time.
    with lock:
        plates = recognize_image(detector, reader, image, confidence, device)
    rows = [
        (text, round(box[4], 4), round(score, 4) if score is not None else None,
         "Text recognized" if text else "OCR unreadable", frame_number)
        for box, _, _, text, score in plates
    ]
    if not rows:
        rows.append(("", None, None, "No plate detected", frame_number))
    return annotate_image(image, plates), plates, rows


def preview_size(image):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= 960:
        return image
    scale = 960 / longest
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def process_video(data, confidence, update_progress):
    rows, previews = [], []
    sampled = 0
    TEMP.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TEMP, prefix="anpr-video-") as directory:
        # OpenCV opens videos from a file. Release the handle before cleanup on Windows.
        path = Path(directory) / "upload.mp4"
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("OpenCV could not read this MP4. Try a playable H.264 or MPEG-4 video.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("OpenCV could not read the frame rate. Try a different MP4.")
            # A short clip can end before the time limit.
            end = math.ceil(VIDEO_SECONDS * fps)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if math.isfinite(count) and count > 0:
                end = min(end, int(count))
            step = max(1, round(SAMPLE_INTERVAL * fps))
            indexes = range(0, end, step)[:MAX_SAMPLES]
            for index in indexes:
                if index and not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                annotated, _, frame_rows = process_frame(frame, confidence, index + 1)
                rows.extend(frame_rows)
                if len(previews) < MAX_PREVIEWS:
                    previews.append((index + 1, preview_size(annotated)))
                sampled += 1
                update_progress(sampled / len(indexes), f"Processed sample {sampled} of {len(indexes)}")
        finally:
            capture.release()
    if not sampled:
        raise ValueError("OpenCV could not decode any frames in this MP4.")
    return rows, previews, sampled, len(indexes)


def show_results(rows, video):
    st.subheader("Recognition results")
    table = pd.DataFrame(rows, columns=COLUMNS)
    if not video:
        table = table.drop(columns="Frame")
    if table["Status"].eq("No plate detected").all():
        st.warning("No license plate detected at the selected confidence threshold.")
    elif table["Status"].eq("OCR unreadable").any():
        st.warning("Some plates were detected but their text could not be read.")
    else:
        st.success("Plate text recognized.")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Detection confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "OCR confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
        },
    )
    st.caption("Confidence describes how strongly each model favors its result. OCR accuracy requires verified transcriptions.")
    st.download_button(
        "Download CSV", table.to_csv(index=False).encode("utf-8"),
        file_name="anpr_results.csv", mime="text/csv", on_click="ignore", icon=":material/download:",
    )


def show_image_result(result):
    original, annotated = st.columns(2)
    original.image(result["original"], caption="Original image", channels="BGR", width="stretch")
    annotated.image(result["annotated"], caption="Annotated detection", channels="BGR", width="stretch")
    plates = result["plates"]
    if plates:
        st.subheader("Plate crops")
        for start in range(0, len(plates), 3):
            columns = st.columns(min(3, len(plates)))
            for column, (box, crop, _, text, score) in zip(columns, plates[start:start + 3]):
                with column.container(border=True):
                    st.markdown(f"**:green[{text}]**" if text else "**:orange[Unreadable plate]**")
                    st.image(crop, channels="BGR", width="stretch")
                    ocr_confidence = f"{score:.1%}" if score is not None else "unavailable"
                    st.caption(f"Detection {box[4]:.1%} · OCR {ocr_confidence}")


def main():
    setup_local_caches()
    st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="expanded")
    st.html(PAGE_STYLE)
    with st.sidebar:
        st.header("Recognition settings")
        mode = st.radio("Input type", ["Image", "Video"], horizontal=True, key="input_mode")
        confidence = st.slider("Detection confidence threshold", 0.01, 1.00, 0.25, 0.01)
        st.divider()
        st.subheader("About the project")
        st.caption("YOLOv8n · 416 px input · one plate class")
        st.caption("EasyOCR · English Gen2 and CRAFT")
        with st.container(key="detector_metric"):
            st.metric("Detector test mAP50", "96.65%", border=True)
        st.caption("1,203 held-out images · IoU 0.50")

    with st.container(key="hero", gap="small"):
        st.title(TITLE, anchor=False)
        st.markdown("Powered by YOLOv8n, OpenCV and EasyOCR")
    video = mode == "Video"
    upload_card = st.container(key="upload_card")
    with upload_card:
        upload_title = "Upload an MP4 video" if video else "Upload a vehicle image"
        st.subheader(upload_title)
        if video:
            st.caption(f"Samples roughly every {SAMPLE_INTERVAL} seconds from the first {VIDEO_SECONDS} seconds, "
                       f"up to {MAX_SAMPLES} frames. The CSV uses one-based frame numbers.")
        file = st.file_uploader(
            upload_title, label_visibility="collapsed",
            type=["mp4"] if video else ["jpg", "jpeg", "png"],
            max_upload_size=50 if video else 10,
            key="video_upload" if video else "image_upload",
        )
    key = (mode, file.file_id, confidence) if file is not None else None
    if st.session_state.get("result_key") != key:
        st.session_state.pop("result", None)
    if upload_card.button("Analyze Video" if video else "Detect Number Plate", type="primary",
                          disabled=file is None, width="stretch", icon=":material/search:"):
        st.session_state.pop("result", None)
        started = perf_counter()
        progress = st.progress(0, text="Preparing video") if video else None
        try:
            data = file.getvalue()
            with st.spinner("Running plate detection and OCR…"):
                if video:
                    rows, previews, sampled, planned = process_video(data, confidence, progress.progress)
                    result = {"rows": rows, "previews": previews, "sampled": sampled, "planned": planned}
                else:
                    image = decode_image(data)
                    annotated, plates, rows = process_frame(image, confidence)
                    result = {"rows": rows, "original": image, "annotated": annotated, "plates": plates}
            result["seconds"] = perf_counter() - started
            st.session_state.result = result
            st.session_state.result_key = key
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
        except Exception:
            logging.exception("ANPR processing failed")
            st.error("Processing failed. See the Streamlit terminal for details.")
        finally:
            if progress is not None:
                progress.empty()

    result = st.session_state.get("result")
    if result is None:
        return
    st.caption(f"Processing time {result['seconds']:.2f} seconds")
    if video:
        with st.container(key="video_results"):
            st.subheader("Sampled video frames")
            st.caption(f"Processed {result['sampled']} of {result['planned']} planned samples. "
                       f"Showing {len(result['previews'])} frames.")
            columns = st.columns(min(3, len(result["previews"])))
            for index, (frame_number, image) in enumerate(result["previews"]):
                columns[index % len(columns)].image(image, caption=f"Frame {frame_number}", channels="BGR", width="stretch")
    else:
        with st.container(key="image_results"):
            show_image_result(result)
    with st.container(key="results_panel"):
        show_results(result["rows"], video)


if __name__ == "__main__":
    main()
