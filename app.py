import json
from typing import Dict
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.config import DEFAULT_MODEL_PATH, EVAL_METRICS_PATH, REPORTS_DIR
from src.data.labels import EMOTION_HEX_COLORS, EMOTION_NAMES
from src.vision.face_detector import FaceDetector, draw_face_box
from src.vision.predictor import EmotionPredictor, FacePrediction
from src.vision.webcam import ProbabilitySmoother, open_camera, process_camera_frame

st.set_page_config(
    page_title="Emotion Detection Using AI & ML",
    page_icon="🎭",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> EmotionPredictor:
    return EmotionPredictor(checkpoint_path=DEFAULT_MODEL_PATH)


@st.cache_resource
def load_detector(min_neighbors: int = 5) -> FaceDetector:
    return FaceDetector(min_neighbors=min_neighbors)


def render_probability_chart(probabilities: Dict[str, float]) -> plt.Figure:
    emotions = list(probabilities.keys())
    scores = [probabilities[name] * 100.0 for name in emotions]
    colors = [EMOTION_HEX_COLORS.get(name, "#2d6cdf") for name in emotions]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(emotions, scores, color=colors)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, score in zip(bars, scores):
        ax.text(
            score + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}%",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    return fig


def render_prediction_card(idx: int, result: FacePrediction) -> None:
    st.subheader(f"Face #{idx + 1}")
    col_a, col_b = st.columns(2)
    col_a.metric("Predicted Emotion", result.emotion)
    col_b.metric("Confidence Score", f"{result.confidence * 100:.1f}%")
    fig = render_probability_chart(result.probabilities)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_sidebar() -> dict:
    st.sidebar.title("Detection Settings")
    min_neighbors = st.sidebar.slider(
        "Face detector sensitivity (minNeighbors)",
        min_value=3,
        max_value=10,
        value=5,
        help="Higher values reduce false face detections; lower values detect more faces.",
    )
    camera_index = st.sidebar.number_input(
        "Webcam index", min_value=0, max_value=5, value=0, step=1
    )
    fallback_full = st.sidebar.checkbox(
        "Predict full image if no face box found",
        value=True,
        help="Useful for tightly cropped 48x48 facial images.",
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Supported Emotions")
    for emotion in EMOTION_NAMES:
        color = EMOTION_HEX_COLORS[emotion]
        st.sidebar.markdown(
            f"<span style='color:{color};font-weight:600;'>●</span> {emotion}",
            unsafe_allow_html=True,
        )
    return {
        "min_neighbors": min_neighbors,
        "camera_index": int(camera_index),
        "fallback_full": fallback_full,
    }


def render_upload_tab(
    predictor: EmotionPredictor, detector: FaceDetector, fallback_full: bool
) -> None:
    uploaded = st.file_uploader(
        "Upload a facial image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
    )
    if uploaded is None:
        st.info("Upload a photo containing one or more faces to classify emotions.")
        return

    pil_img = Image.open(uploaded).convert("RGB")
    rgb_img = np.array(pil_img)
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

    annotated_bgr, predictions = predictor.predict_image(bgr_img, detector=detector)
    if not predictions and fallback_full:
        h, w = bgr_img.shape[:2]
        fallback_result = predictor.predict_face_details(bgr_img, box=(0, 0, w, h))
        draw_face_box(
            annotated_bgr,
            (0, 0, w, h),
            fallback_result.emotion,
            fallback_result.confidence,
        )
        predictions = [fallback_result]
        st.warning("No frontal face box detected; running prediction on full image.")
    elif predictions:
        st.success(f"Detected {len(predictions)} face(s) in uploaded image.")

    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Detected Faces & Predictions", width="stretch")

    with right_col:
        if not predictions:
            st.warning("No faces detected. Try lowering detector sensitivity in the sidebar.")
        else:
            for idx, result in enumerate(predictions):
                render_prediction_card(idx, result)


def render_webcam_tab(
    predictor: EmotionPredictor, detector: FaceDetector, camera_index: int
) -> None:
    mode = st.radio(
        "Webcam mode",
        ["Real-Time OpenCV Stream", "Browser Camera Snapshot"],
        horizontal=True,
    )

    if mode == "Browser Camera Snapshot":
        snapshot = st.camera_input("Take a snapshot from your webcam")
        if snapshot is not None:
            rgb_img = np.array(Image.open(snapshot).convert("RGB"))
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            annotated_bgr, predictions = predictor.predict_image(bgr_img, detector=detector)
            col_img, col_res = st.columns([1.2, 1.0])
            col_img.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            with col_res:
                if not predictions:
                    st.warning("No face detected in the captured snapshot.")
                else:
                    for idx, result in enumerate(predictions):
                        render_prediction_card(idx, result)
        return

    run_live = st.checkbox("Start Live Webcam Stream", value=False)
    frame_placeholder = st.empty()
    if not run_live:
        st.info("Enable 'Start Live Webcam Stream' to run real-time emotion detection.")
        return

    smoother = ProbabilitySmoother(window_size=5)
    try:
        cap = open_camera(camera_index)
    except RuntimeError as exc:
        st.error(f"{exc}. Switch to 'Browser Camera Snapshot' or check webcam permissions.")
        return

    try:
        while run_live:
            ok, frame = cap.read()
            if not ok:
                st.warning("Stopped receiving frames from the webcam.")
                break
            annotated = process_camera_frame(
                frame, detector, predictor=predictor, smoother=smoother, mirror=True
            )
            frame_placeholder.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch"
            )
    finally:
        cap.release()


def render_metrics_tab() -> None:
    if EVAL_METRICS_PATH.exists():
        metrics = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        c2.metric("Best Val Accuracy", f"{metrics['best_val_accuracy'] * 100:.2f}%")
        c3.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        c4.metric("Test Samples", f"{metrics['test_samples']:,}")

        st.subheader("Per-Class Test Performance")
        class_df = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
        class_df.index.name = "Emotion"
        st.dataframe(class_df, width="stretch")
    else:
        st.info("Run `python -m src.training.evaluate` to generate test metrics.")

    chart_pairs = [
        ("Training & Validation Curves", REPORTS_DIR / "training_curves.png"),
        ("Test Confusion Matrix", REPORTS_DIR / "confusion_matrix.png"),
        ("FER-2013 Class Distribution", REPORTS_DIR / "class_distribution.png"),
        ("Sample FER-2013 Faces", REPORTS_DIR / "sample_faces.png"),
    ]
    col_left, col_right = st.columns(2)
    for idx, (title, path) in enumerate(chart_pairs):
        if path.exists():
            target_col = col_left if idx % 2 == 0 else col_right
            target_col.subheader(title)
            target_col.image(str(path), width="stretch")


def main() -> None:
    st.title("Emotion Detection Using AI & Machine Learning")
    st.caption(
        "Facial emotion classification across 7 classes (FER-2013 CNN + OpenCV Haar Cascade)."
    )

    settings = render_sidebar()
    predictor = load_predictor()
    detector = load_detector(min_neighbors=settings["min_neighbors"])

    tab_upload, tab_webcam, tab_metrics = st.tabs(
        ["Image Upload", "Live Webcam", "Model Metrics"]
    )
    with tab_upload:
        render_upload_tab(predictor, detector, fallback_full=settings["fallback_full"])
    with tab_webcam:
        render_webcam_tab(
            predictor, detector, camera_index=settings["camera_index"]
        )
    with tab_metrics:
        render_metrics_tab()


if __name__ == "__main__":
    main()
