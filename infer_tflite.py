"""Standalone TFLite video/image inference for Construction PPE Detection (YOLO11n)."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

CLASS_NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "none",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
]


def decode_yolo_tflite(raw_output: np.ndarray, frame_w: int, frame_h: int, in_w: int, in_h: int, conf_thresh: float, iou_thresh: float):
    """Decode YOLO11 TFLite output of shape (1, 4+C, N) or (1, N, 4+C) with NMS."""
    raw = raw_output[0]
    preds = raw.T if raw.shape[0] < raw.shape[1] else raw

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(preds)), cls_ids]

    mask = confs >= conf_thresh
    boxes_xywh, cls_ids, confs = boxes_xywh[mask], cls_ids[mask], confs[mask]
    if len(boxes_xywh) == 0:
        return []

    scale_x = frame_w if boxes_xywh[:, 0].max() <= 1.5 else (frame_w / in_w)
    scale_y = frame_h if boxes_xywh[:, 1].max() <= 1.5 else (frame_h / in_h)

    nms_boxes, nms_scores, nms_cls = [], [], []
    for (xc, yc, bw, bh), cid, conf in zip(boxes_xywh, cls_ids, confs):
        x1 = int((xc - bw / 2) * scale_x)
        y1 = int((yc - bh / 2) * scale_y)
        nms_boxes.append([x1, y1, int(bw * scale_x), int(bh * scale_y)])
        nms_scores.append(float(conf))
        nms_cls.append(int(cid))

    indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_thresh, iou_thresh)
    detections = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            detections.append((nms_boxes[idx], nms_cls[idx], nms_scores[idx]))
    return detections


def run_video(model_path: Path, video_path: Path, output_path: Path, conf: float = 0.30, iou: float = 0.45):
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_h, in_w = int(in_det["shape"][1]), int(in_det["shape"][2])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames += 1

        img = cv2.resize(frame, (in_w, in_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        interpreter.set_tensor(in_det["index"], np.expand_dims(img, axis=0))
        interpreter.invoke()

        raw_out = interpreter.get_tensor(out_det["index"])
        for (x1, y1, w_px, h_px), cid, score in decode_yolo_tflite(raw_out, width, height, in_w, in_h, conf, iou):
            label = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"Class {cid}"
            color = (0, 0, 255) if label.startswith("no_") else (0, 220, 100)
            cv2.rectangle(frame, (x1, y1), (x1 + w_px, y1 + h_px), color, 2)
            cv2.putText(frame, f"{label} {score:.2f}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        writer.write(frame)

    cap.release()
    writer.release()
    print(f"Processed {frames} frames -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO11 TFLite PPE detection on a video.")
    parser.add_argument("--model", type=Path, required=True, help="Path to best_float32.tflite")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video")
    parser.add_argument("--output", type=Path, default=Path("output_video_tflite.mp4"), help="Path to output video")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()
    run_video(args.model, args.video, args.output, args.conf, args.iou)
