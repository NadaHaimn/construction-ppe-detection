"""Streamlit web app for Construction PPE Detection (YOLO11n)."""

from pathlib import Path
import io

import numpy as np
import requests
import streamlit as st
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
CUSTOM_WEIGHTS = BASE_DIR / "weights" / "best.pt"
SAMPLE_IMAGE_URL = "https://ultralytics.com/assets/ppe-inference-im0.png"

st.set_page_config(
    page_title="Construction PPE Detection (YOLO11)",
    page_icon="🦺",
    layout="wide",
)


@st.cache_resource
def load_yolo_model():
    if CUSTOM_WEIGHTS.exists():
        return YOLO(str(CUSTOM_WEIGHTS)), "Fine-tuned PPE YOLO11n (`weights/best.pt`)"
    return YOLO("yolo11n.pt"), "Base pretrained `yolo11n.pt` (add `weights/best.pt` for 11 PPE classes)"


st.title("🦺 Construction PPE Compliance Detector")
st.write(
    "Detect personal protective equipment (**helmet, vest, gloves, boots, goggles**) and safety violations (**no_helmet, no_gloves, no_boots, no_goggle**) using **YOLO11n**."
)

model, model_info = load_yolo_model()
st.caption(f"**Active Model:** {model_info}")

with st.sidebar:
    st.header("Inference Settings")
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
    iou_thresh = st.slider("NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05)
    use_sample = st.checkbox("Use sample construction site image", value=False)

uploaded = st.file_uploader("Upload a construction site image", type=["jpg", "jpeg", "png", "webp"])

image = None
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
elif use_sample:
    try:
        resp = requests.get(SAMPLE_IMAGE_URL, timeout=10)
        resp.raise_for_status()
        image = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as exc:
        st.error(f"Could not fetch sample image: {exc}")

if image is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input Image")
        st.image(image, use_container_width=True)

    with st.spinner("Running YOLO11 inference..."):
        results = model.predict(np.array(image), conf=conf_thresh, iou=iou_thresh, verbose=False)
        res = results[0]
        annotated_bgr = res.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]

    with col2:
        st.subheader("Detections")
        st.image(annotated_rgb, use_container_width=True)

    names = res.names
    counts: dict[str, int] = {}
    violations = 0
    for box in res.boxes:
        cls_name = names[int(box.cls[0])]
        counts[cls_name] = counts.get(cls_name, 0) + 1
        if cls_name.startswith("no_"):
            violations += 1

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Detections", sum(counts.values()))
    m2.metric("Detected Classes", len(counts))
    m3.metric("PPE Violations", violations)

    if counts:
        st.write("**Breakdown:**", counts)
else:
    st.info("Upload an image above or check **Use sample construction site image** in the sidebar to test the detector.")
