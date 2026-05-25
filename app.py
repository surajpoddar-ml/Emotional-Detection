import cv2
import streamlit as st

from src.config import DEFAULT_MODEL_PATH
from src.data.labels import EMOTION_HEX_COLORS, EMOTION_NAMES
from src.vision.face_detector import FaceDetector
from src.vision.predictor import EmotionPredictor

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
    st.sidebar.markdown("---")
    st.sidebar.subheader("Supported Emotions")
    for emotion in EMOTION_NAMES:
        color = EMOTION_HEX_COLORS[emotion]
        st.sidebar.markdown(
            f"<span style='color:{color};font-weight:600;'>●</span> {emotion}",
            unsafe_allow_html=True,
        )
    return {"min_neighbors": min_neighbors, "camera_index": int(camera_index)}


def main() -> None:
    st.title("Emotion Detection Using AI & Machine Learning")
    st.caption(
        "Facial emotion classification across 7 classes (FER-2013 CNN + OpenCV Haar Cascade)."
    )

    settings = render_sidebar()
    _predictor = load_predictor()
    _detector = load_detector(min_neighbors=settings["min_neighbors"])

    tab_upload, tab_webcam, tab_metrics = st.tabs(
        ["Image Upload", "Live Webcam", "Model Metrics"]
    )
    with tab_upload:
        st.info("Image upload prediction module ready.")
    with tab_webcam:
        st.info("Live webcam detection module ready.")
    with tab_metrics:
        st.info("Training and evaluation charts ready.")


if __name__ == "__main__":
    main()
