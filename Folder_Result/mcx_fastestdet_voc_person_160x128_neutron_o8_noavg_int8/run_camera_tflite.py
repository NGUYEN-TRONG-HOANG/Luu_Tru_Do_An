import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


INPUT_H = 128
INPUT_W = 160

GRID_H = 16
GRID_W = 20

MODEL_OUT_CH = 8
TARGET_CH = 6


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dequantize_output(y_q, scale, zero_point):
    return (y_q.astype(np.float32) - zero_point) * scale


def preprocess_frame(frame_bgr, input_scale, input_zero_point):
    """
    Model preprocessing:
      - OpenCV frame is BGR
      - resize to 160x128
      - input_float = BGR - 128

    If input scale = 1.0 and zero_point = 0:
      input_int8 = pixel_uint8 - 128
    """
    resized = cv2.resize(
        frame_bgr,
        (INPUT_W, INPUT_H),
        interpolation=cv2.INTER_LINEAR
    )

    x_float = resized.astype(np.float32) - 128.0

    x_q = np.round(x_float / input_scale + input_zero_point)
    x_q = np.clip(x_q, -128, 127).astype(np.int8)

    return x_q[None, ...]


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, iou_thresh=0.45, max_det=20):
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
    keep = []

    while boxes and len(keep) < max_det:
        cur = boxes.pop(0)
        keep.append(cur)

        boxes = [
            b for b in boxes
            if iou(cur, b) < iou_thresh
        ]

    return keep


def decode_prediction(pred, conf_thresh=0.35):
    """
    pred shape:
      [16, 20, 8]

    Use only channels 0..5:
      ch0: objectness logit
      ch1: tx
      ch2: ty
      ch3: tw
      ch4: th
      ch5: person/class logit, optional/ignored

    ch6, ch7 are dummy channels for Neutron alignment.
    """
    pred = pred[..., :TARGET_CH]

    boxes = []

    for gy in range(GRID_H):
        for gx in range(GRID_W):
            d = pred[gy, gx]

            obj = float(sigmoid(d[0]))

            if obj < conf_thresh:
                continue

            x_off = float(np.tanh(d[1]))
            y_off = float(np.tanh(d[2]))

            bw = float(sigmoid(d[3]))
            bh = float(sigmoid(d[4]))

            cx = (gx + x_off) / GRID_W
            cy = (gy + y_off) / GRID_H

            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0

            x1 = float(np.clip(x1, 0.0, 1.0))
            y1 = float(np.clip(y1, 0.0, 1.0))
            x2 = float(np.clip(x2, 0.0, 1.0))
            y2 = float(np.clip(y2, 0.0, 1.0))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2, obj])

    return boxes


class BoxStabilizer:
    def __init__(
        self,
        iou_match_thresh=0.30,
        ema_alpha=0.72,
        max_lost_frames=6,
        min_hits_to_show=2,
        score_decay=0.90,
    ):
        self.iou_match_thresh = iou_match_thresh
        self.ema_alpha = ema_alpha
        self.max_lost_frames = max_lost_frames
        self.min_hits_to_show = min_hits_to_show
        self.score_decay = score_decay

        self.tracks = []
        self.next_id = 0

    def update(self, detections):
        """
        detections:
            list of [x1, y1, x2, y2, score]
            normalized coordinates
        """
        updated_tracks = []
        used_det = set()

        # Match old tracks with current detections
        for track in self.tracks:
            best_iou = 0.0
            best_j = -1

            for j, det in enumerate(detections):
                if j in used_det:
                    continue

                cur_iou = iou(track["box"], det)

                if cur_iou > best_iou:
                    best_iou = cur_iou
                    best_j = j

            if best_iou >= self.iou_match_thresh and best_j >= 0:
                det = detections[best_j]
                used_det.add(best_j)

                old_box = np.array(track["box"][:4], dtype=np.float32)
                new_box = np.array(det[:4], dtype=np.float32)

                smooth_box = (
                    self.ema_alpha * old_box
                    + (1.0 - self.ema_alpha) * new_box
                )

                smooth_score = (
                    self.ema_alpha * track["score"]
                    + (1.0 - self.ema_alpha) * det[4]
                )

                track["box"] = [
                    float(smooth_box[0]),
                    float(smooth_box[1]),
                    float(smooth_box[2]),
                    float(smooth_box[3]),
                    float(smooth_score),
                ]

                track["score"] = float(smooth_score)
                track["lost"] = 0
                track["hits"] += 1

                updated_tracks.append(track)

            else:
                # Keep box for several frames if detection disappears
                track["lost"] += 1

                if track["lost"] <= self.max_lost_frames:
                    track["score"] *= self.score_decay
                    track["box"][4] = track["score"]
                    updated_tracks.append(track)

        # Create new tracks
        for j, det in enumerate(detections):
            if j in used_det:
                continue

            new_track = {
                "id": self.next_id,
                "box": det.copy(),
                "score": float(det[4]),
                "lost": 0,
                "hits": 1,
            }

            self.next_id += 1
            updated_tracks.append(new_track)

        self.tracks = updated_tracks

        stable_boxes = []

        for track in self.tracks:
            if track["hits"] >= self.min_hits_to_show:
                stable_boxes.append(track["box"])

        return stable_boxes


def draw_boxes(frame, boxes):
    h, w = frame.shape[:2]

    for box in boxes:
        x1, y1, x2, y2, score = box

        px1 = int(x1 * w)
        py1 = int(y1 * h)
        px2 = int(x2 * w)
        py2 = int(y2 * h)

        px1 = max(0, min(w - 1, px1))
        py1 = max(0, min(h - 1, py1))
        px2 = max(0, min(w - 1, px2))
        py2 = max(0, min(h - 1, py2))

        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)

        label = f"person {score:.2f}"

        cv2.putText(
            frame,
            label,
            (px1, max(0, py1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return frame


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="mcx_fastestdet_voc_person_160x128_neutron_o8_noavg_int8.tflite",
        help="Path to int8 TFLite model",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold",
    )

    parser.add_argument(
        "--nms",
        type=float,
        default=0.45,
        help="NMS IoU threshold",
    )

    parser.add_argument(
        "--max-det",
        type=int,
        default=20,
        help="Maximum detections after NMS",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Camera capture width",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Camera capture height",
    )

    parser.add_argument(
        "--ema",
        type=float,
        default=0.72,
        help="EMA smoothing alpha. Higher = smoother but slower response.",
    )

    parser.add_argument(
        "--lost",
        type=int,
        default=6,
        help="Keep box for N frames after detection is lost.",
    )

    parser.add_argument(
        "--min-hits",
        type=int,
        default=2,
        help="Show track only after N successful hits.",
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("Loading model:", model_path)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    print("Input details:")
    print("  shape:", input_details["shape"])
    print("  dtype:", input_details["dtype"])
    print("  quant:", input_scale, input_zero_point)

    print("Output details:")
    print("  shape:", output_details["shape"])
    print("  dtype:", output_details["dtype"])
    print("  quant:", output_scale, output_zero_point)

    assert input_details["dtype"] == np.int8, "Model input must be int8"
    assert output_details["dtype"] == np.int8, "Model output must be int8"

    assert list(input_details["shape"]) == [1, INPUT_H, INPUT_W, 3], (
        f"Unexpected input shape: {input_details['shape']}"
    )

    assert list(output_details["shape"]) == [1, GRID_H, GRID_W, MODEL_OUT_CH], (
        f"Unexpected output shape: {output_details['shape']}"
    )

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    stabilizer = BoxStabilizer(
        iou_match_thresh=0.30,
        ema_alpha=args.ema,
        max_lost_frames=args.lost,
        min_hits_to_show=args.min_hits,
        score_decay=0.90,
    )

    fps_smooth = 0.0
    frame_count = 0

    print("Press 'q' to quit.")
    print("Press '+' to increase confidence threshold.")
    print("Press '-' to decrease confidence threshold.")
    print(f"Initial conf = {args.conf:.2f}")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read camera frame.")
            break

        t0 = time.time()

        x_q = preprocess_frame(
            frame,
            input_scale=input_scale,
            input_zero_point=input_zero_point,
        )

        interpreter.set_tensor(input_details["index"], x_q)
        interpreter.invoke()

        y_q = interpreter.get_tensor(output_details["index"])

        pred = dequantize_output(
            y_q,
            scale=output_scale,
            zero_point=output_zero_point,
        )[0]

        raw_boxes = decode_prediction(pred, conf_thresh=args.conf)
        raw_boxes = nms(raw_boxes, iou_thresh=args.nms, max_det=args.max_det)

        boxes = stabilizer.update(raw_boxes)

        t1 = time.time()

        infer_time_ms = (t1 - t0) * 1000.0
        fps = 1000.0 / max(infer_time_ms, 1e-6)

        if frame_count == 0:
            fps_smooth = fps
        else:
            fps_smooth = 0.9 * fps_smooth + 0.1 * fps

        frame_count += 1

        vis = draw_boxes(frame.copy(), boxes)

        info1 = f"FPS: {fps_smooth:.1f} | Time: {infer_time_ms:.1f} ms"
        info2 = f"conf={args.conf:.2f}, raw={len(raw_boxes)}, stable={len(boxes)}"
        info3 = f"EMA={args.ema:.2f}, lost={args.lost}, min_hits={args.min_hits}"

        cv2.putText(
            vis,
            info1,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            info2,
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            info3,
            (10, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("MCX FastestDet Person INT8 TFLite Smooth", vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("+") or key == ord("="):
            args.conf = min(0.95, args.conf + 0.05)
            print("conf:", args.conf)

        if key == ord("-") or key == ord("_"):
            args.conf = max(0.05, args.conf - 0.05)
            print("conf:", args.conf)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()