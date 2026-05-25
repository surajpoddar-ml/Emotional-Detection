from typing import Dict
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

from src.config import DEFAULT_MODEL_PATH
from src.data.labels import EMOTION_HEX_COLORS, EMOTION_NAMES
from src.vision.face_detector import FaceDetector
from src.vision.predictor import EmotionPredictor, FacePrediction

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
        predictions = [fallback_result]
        st.warning("No frontal face box detected; running prediction on full image.")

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
        st.info("Live webcam detection module ready.")
    with tab_metrics:
        st.info("Training and evaluation charts ready.")


if __name__ == "__main__":
    main()
