# Construction PPE Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NadaHaimn/construction-ppe-detection/blob/main/PPE_construction.ipynb)

Fine-tuning **YOLO11n** to detect personal protective equipment (PPE) on construction sites, including violation classes that flag missing safety gear, with **TensorFlow Lite** export, OpenCV NMS video decoding, and a **Streamlit** web interface.

| | |
| --- | --- |
| Notebook | [`PPE_construction.ipynb`](PPE_construction.ipynb) |
| TFLite Video Inference | [`infer_tflite.py`](infer_tflite.py) |
| Streamlit Web Demo | [`app.py`](app.py) |
| Model | `yolo11n.pt`, fine-tuned |
| Dataset | Ultralytics `construction-ppe` (11 classes) |
| Tools | Ultralytics, PyTorch, TensorFlow Lite, OpenCV, Streamlit |

## Classes

| ID | Class | Category |
| --- | --- | --- |
| 0 | `helmet` | Compliant PPE |
| 1 | `gloves` | Compliant PPE |
| 2 | `vest` | Compliant PPE |
| 3 | `boots` | Compliant PPE |
| 4 | `goggles` | Compliant PPE |
| 5 | `none` | Background / None |
| 6 | `Person` | Worker |
| 7 | `no_helmet` | Safety Violation |
| 8 | `no_goggle` | Safety Violation |
| 9 | `no_gloves` | Safety Violation |
| 10 | `no_boots` | Safety Violation |

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Web App
Place your fine-tuned weights at `weights/best.pt` (optional — falls back to pretrained `yolo11n.pt` if absent), then launch:
```bash
streamlit run app.py
```

### 3. Run Standalone TFLite Video Inference
```bash
python infer_tflite.py --model weights/best_float32.tflite --video video.mp4 --output output_video_tflite.mp4
```

`infer_tflite.py` (and Cell 11 of `PPE_construction.ipynb`) properly transposes the YOLO11 TFLite `(1, 15, 8400)` output tensor, extracts class scores, applies `cv2.dnn.NMSBoxes`, and draws green boxes for compliant PPE and red boxes for `no_*` violations.
