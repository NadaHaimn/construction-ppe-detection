# 🦺 Construction PPE Detection (YOLO11n + TFLite)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NadaHaimn/construction-ppe-detection/blob/main/PPE_construction.ipynb)

Fine-tuning **YOLO11n** to detect personal protective equipment (PPE) on construction sites, including violation classes that flag missing safety gear, with **TensorFlow Lite** edge video decoding (OpenCV + NMS) and a **Streamlit** web app.

| Component | File |
| --- | --- |
| Training & Export Notebook | [`PPE_construction.ipynb`](PPE_construction.ipynb) |
| Streamlit Web Demo | [`app.py`](app.py) |
| TFLite Video Inference CLI | [`infer_tflite.py`](infer_tflite.py) |
| Streamlit Dependencies | [`requirements.txt`](requirements.txt) + [`packages.txt`](packages.txt) |
| TFLite CLI Dependencies | [`requirements-tflite.txt`](requirements-tflite.txt) |

## Classes (11)

| ID | Class | Category |
| --- | --- | --- |
| 0–4 | `helmet`, `gloves`, `vest`, `boots`, `goggles` | Compliant PPE (green boxes) |
| 5–6 | `none`, `Person` | Background / Worker |
| 7–10 | `no_helmet`, `no_goggle`, `no_gloves`, `no_boots` | Safety Violations (red boxes) |

## Quick Start

### 1. Run the Streamlit Web App
```bash
pip install -r requirements.txt
streamlit run app.py
```
Place your fine-tuned weights at `weights/best.pt` (optional — falls back to pretrained `yolo11n.pt` if absent).

### 2. Run Standalone TFLite Video Inference
```bash
pip install -r requirements-tflite.txt
python infer_tflite.py --model weights/best_float32.tflite --video video.mp4 --output output_video_tflite.mp4
```
