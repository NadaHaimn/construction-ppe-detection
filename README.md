# Construction PPE Detection

Fine-tuning YOLO11n to detect personal protective equipment on construction sites, including the violation classes that flag missing gear.

The notebook in this repository trains a YOLO11n model with Ultralytics on the `construction-ppe` dataset, exports it to TensorFlow Lite, and runs inference on video.

| | |
| --- | --- |
| Notebook | [`PPE_construction.ipynb`](PPE_construction.ipynb) |
| Model | `yolo11n.pt`, fine-tuned |
| Dataset | Ultralytics `construction-ppe` |
| Tools | Ultralytics, PyTorch, TensorFlow Lite, OpenCV |

## Classes

The dataset config defines 11 classes, in this order:

| ID | Class |
| --- | --- |
| 0 | helmet |
| 1 | gloves |
| 2 | vest |
| 3 | boots |
| 4 | goggles |
| 5 | none |
| 6 | Person |
| 7 | no_helmet |
| 8 | no_goggle |
| 9 | no_gloves |
| 10 | no_boots |

## Dataset

The notebook downloads `construction-ppe.zip` from the Ultralytics assets release and unzips it into a local `construction-ppe/` folder with `images/train`, `images/val` and `images/test` splits. It then writes a data config pointing at that folder:

```yaml
path: /content/construction-ppe
train: images/train
val: images/val
test: images/test
```

followed by the 11 class names above.

## Training

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.train(data="construction-ppe.yaml", epochs=5, imgsz=640)
```

Five epochs at 640 px, starting from the pretrained `yolo11n.pt` weights. The run in the notebook was trained on CPU.

## TFLite export

The fine-tuned weights are exported with:

```python
modelp = YOLO("runs/detect/train/weights/best.pt")
modelp.export(format="tflite")
```

which writes `best_float32.tflite` under `weights/best_saved_model/`, built for a 640x640 input.

## Video inference

The notebook has two video paths.

**Ultralytics.** Load `best.pt` and predict over a video file, with display and saving switched on:

```python
model = YOLO("runs/detect/train/weights/best.pt")
results = model.predict(source="video.mp4", show=True, save=True)
```

This walks the clip frame by frame and draws the detected classes on each frame.

**OpenCV plus TFLite.** A second cell loads `best_float32.tflite` through `tf.lite.Interpreter`, opens the video with `cv2.VideoCapture`, and loops over frames to decode the YOLO output by hand. As saved in the notebook that cell stops with `ValueError: too many values to unpack (expected 6)`, so the output decoding is unfinished. The Ultralytics path above is the working route.

## Running it yourself

1. Install Ultralytics and open the notebook in a Python environment with a GPU if you have one.
2. Download and unzip the dataset, then point `path` in `construction-ppe.yaml` at wherever you unpacked it.
3. Run the training cell. Five epochs is the setting in the notebook; raise it for a real model.
4. Run the validation cell if you want metrics for your own training run.
5. Export to TFLite, or predict directly with the PyTorch weights.

The notebook was written for Google Colab, so several paths are Colab-specific: `/content/construction-ppe` for the dataset, `/content/video.mp4` for the video, and a Google Drive path for the exported model in the TFLite cell. Change those to your own locations.
