# run_patch_tflite_camera.py

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import time
import numpy as np
import cv2
import tensorflow as tf


# ============================================================
# Model constants
# ============================================================
INPUT_H = 128
INPUT_W = 160

PREFIX_PATCH_H = 66
PREFIX_PATCH_W = 82

PREFIX_OUT_H = 33
PREFIX_OUT_W = 41

STEM_H = 64
STEM_W = 80
STEM_C = 18

GRID_H = 16
GRID_W = 20
OUT_CH = 6


# 2x2 patch plan verified in notebook
PATCH_PLAN = [
    {
        "name": "patch_00",
        "iy0": 0, "iy1": 66, "ix0": 0, "ix1": 82,
        "ly0": 0, "ly1": 32, "lx0": 0, "lx1": 40,
        "oy0": 0, "oy1": 32, "ox0": 0, "ox1": 40,
    },
    {
        "name": "patch_01",
        "iy0": 0, "iy1": 66, "ix0": 78, "ix1": 160,
        "ly0": 0, "ly1": 32, "lx0": 1, "lx1": 41,
        "oy0": 0, "oy1": 32, "ox0": 40, "ox1": 80,
    },
    {
        "name": "patch_10",
        "iy0": 62, "iy1": 128, "ix0": 0, "ix1": 82,
        "ly0": 1, "ly1": 33, "lx0": 0, "lx1": 40,
        "oy0": 32, "oy1": 64, "ox0": 0, "ox1": 40,
    },
    {
        "name": "patch_11",
        "iy0": 62, "iy1": 128, "ix0": 78, "ix1": 160,
        "ly0": 1, "ly1": 33, "lx0": 1, "lx1": 41,
        "oy0": 32, "oy1": 64, "ox0": 40, "ox1": 80,
    },
]


# ============================================================
# TFLite helpers
# ============================================================
def make_interpreter(path: str):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


def input_detail(interp):
    return interp.get_input_details()[0]


def output_detail(interp):
    return interp.get_output_details()[0]


def quant_params(detail):
    scale, zp = detail["quantization"]
    return float(scale), int(zp)


def quantize_float_to_int8(x_float, scale, zp):
    q = np.round(x_float / scale + zp)
    q = np.clip(q, -128, 127)
    return q.astype(np.int8)


def dequantize_int8_to_float(x_int8, scale, zp):
    return (x_int8.astype(np.float32) - zp) * scale


def requantize_int8(x_int8, src_scale, src_zp, dst_scale, dst_zp):
    real = dequantize_int8_to_float(x_int8, src_scale, src_zp)
    return quantize_float_to_int8(real, dst_scale, dst_zp)


def run_tflite(interp, x_int8):
    in_d = input_detail(interp)
    out_d = output_detail(interp)

    expected_shape = tuple(in_d["shape"].tolist())
    if x_int8.shape != expected_shape:
        raise ValueError(
            f"Input shape mismatch: got {x_int8.shape}, expected {expected_shape}"
        )

    if x_int8.dtype != np.int8:
        raise ValueError(f"Input dtype must be int8, got {x_int8.dtype}")

    interp.set_tensor(in_d["index"], x_int8)
    interp.invoke()

    return interp.get_tensor(out_d["index"])


def print_model_io(name, interp):
    in_d = input_detail(interp)
    out_d = output_detail(interp)

    print(f"\n{name}")
    print(" input :", in_d["shape"], in_d["dtype"], "quant =", in_d["quantization"])
    print(" output:", out_d["shape"], out_d["dtype"], "quant =", out_d["quantization"])


# ============================================================
# Preprocess camera frame
# ============================================================
def preprocess_frame_bgr_minus_128(frame_bgr):
    """
    OpenCV camera frame is BGR.

    Training preprocessing:
      RGB image -> resize 128x160 -> BGR -> subtract 128

    With OpenCV:
      BGR frame -> resize 160x128 -> subtract 128

    Output:
      float32 [1,128,160,3]
    """
    resized = cv2.resize(
        frame_bgr,
        (INPUT_W, INPUT_H),
        interpolation=cv2.INTER_LINEAR
    )

    x = resized.astype(np.float32) - 128.0
    return x[None, ...]


# ============================================================
# Patch-based TFLite pipeline
# ============================================================
def run_split_patch_pipeline(x_full_float, prefix_interp, suffix_interp):
    """
    Input:
      x_full_float: [1,128,160,3], BGR - 128, float32

    Runtime:
      quantize full image to int8
      crop 4 patches [1,66,82,3]
      run prefix_patch_model 4 times
      stitch valid int8 stem features
      run suffix_model once

    Output:
      y_float: [1,16,20,6], dequantized float logits
    """
    prefix_in = input_detail(prefix_interp)
    prefix_out = output_detail(prefix_interp)
    suffix_in = input_detail(suffix_interp)
    suffix_out = output_detail(suffix_interp)

    prefix_in_scale, prefix_in_zp = quant_params(prefix_in)
    prefix_out_scale, prefix_out_zp = quant_params(prefix_out)

    suffix_in_scale, suffix_in_zp = quant_params(suffix_in)
    suffix_out_scale, suffix_out_zp = quant_params(suffix_out)

    x_full_int8 = quantize_float_to_int8(
        x_full_float,
        prefix_in_scale,
        prefix_in_zp,
    )

    stitched_stem = np.full(
        (1, STEM_H, STEM_W, STEM_C),
        fill_value=suffix_in_zp,
        dtype=np.int8,
    )

    boundary_same = (
        abs(prefix_out_scale - suffix_in_scale) < 1e-12
        and prefix_out_zp == suffix_in_zp
    )

    for r in PATCH_PLAN:
        patch = x_full_int8[
            :,
            r["iy0"]:r["iy1"],
            r["ix0"]:r["ix1"],
            :
        ]

        if patch.shape != (1, PREFIX_PATCH_H, PREFIX_PATCH_W, 3):
            pad_h = PREFIX_PATCH_H - patch.shape[1]
            pad_w = PREFIX_PATCH_W - patch.shape[2]

            if pad_h < 0 or pad_w < 0:
                raise ValueError(f"Patch larger than prefix input: {patch.shape}")

            patch = np.pad(
                patch,
                ((0, 0), (0, pad_h), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=prefix_in_zp,
            ).astype(np.int8)

        stem_patch = run_tflite(prefix_interp, patch)

        if stem_patch.shape != (1, PREFIX_OUT_H, PREFIX_OUT_W, STEM_C):
            raise ValueError(f"Unexpected prefix output shape: {stem_patch.shape}")

        valid = stem_patch[
            :,
            r["ly0"]:r["ly1"],
            r["lx0"]:r["lx1"],
            :
        ]

        if not boundary_same:
            valid = requantize_int8(
                valid,
                src_scale=prefix_out_scale,
                src_zp=prefix_out_zp,
                dst_scale=suffix_in_scale,
                dst_zp=suffix_in_zp,
            )

        stitched_stem[
            :,
            r["oy0"]:r["oy1"],
            r["ox0"]:r["ox1"],
            :
        ] = valid

    y_int8 = run_tflite(suffix_interp, stitched_stem)

    y_float = dequantize_int8_to_float(
        y_int8,
        suffix_out_scale,
        suffix_out_zp,
    )

    return y_float


# ============================================================
# Decode + NMS
# ============================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def iou_xyxy(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []

    order = np.argsort(scores)[::-1]
    keep = []

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)

        rest = []
        for j in order[1:]:
            j = int(j)
            if iou_xyxy(boxes[i], boxes[j]) <= iou_thresh:
                rest.append(j)

        order = np.asarray(rest, dtype=np.int64)

    return keep


def decode_pred(pred, conf_thresh=0.45, nms_iou=0.45):
    """
    pred shape:
      [1,16,20,6] or [16,20,6]

    channels:
      0 objectness logit
      1 tx -> tanh
      2 ty -> tanh
      3 tw -> sigmoid
      4 th -> sigmoid
      5 class logit ignored for single-class model
    """
    if pred.ndim == 4:
        pred = pred[0]

    boxes = []
    scores = []
    cells = []

    for gy in range(GRID_H):
        for gx in range(GRID_W):
            d = pred[gy, gx]

            score = float(sigmoid(d[0]))
            if score < conf_thresh:
                continue

            tx = float(np.tanh(d[1]))
            ty = float(np.tanh(d[2]))
            bw = float(sigmoid(d[3]))
            bh = float(sigmoid(d[4]))

            cx = (gx + tx) / GRID_W
            cy = (gy + ty) / GRID_H

            x1 = float(np.clip(cx - bw / 2.0, 0.0, 1.0))
            y1 = float(np.clip(cy - bh / 2.0, 0.0, 1.0))
            x2 = float(np.clip(cx + bw / 2.0, 0.0, 1.0))
            y2 = float(np.clip(cy + bh / 2.0, 0.0, 1.0))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            scores.append(score)
            cells.append((gy, gx))

    keep = nms(boxes, scores, nms_iou)

    boxes = [boxes[i] for i in keep]
    scores = [scores[i] for i in keep]
    cells = [cells[i] for i in keep]

    return boxes, scores, cells


# ============================================================
# Draw boxes
# ============================================================
def draw_boxes(frame_bgr, boxes, scores):
    h, w = frame_bgr.shape[:2]

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box

        x1 = int(round(x1 * w))
        y1 = int(round(y1 * h))
        x2 = int(round(x2 * w))
        y2 = int(round(y2 * h))

        cv2.rectangle(
            frame_bgr,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

        label = f"person {score:.2f}"

        cv2.putText(
            frame_bgr,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return frame_bgr


# ============================================================
# Main camera loop
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prefix",
        required=True,
        help="prefix_patch_model_66x82_int8.tflite",
    )

    parser.add_argument(
        "--suffix",
        required=True,
        help="suffix_model_stem_64x80_int8.tflite",
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="camera index, usually 0",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="confidence threshold",
    )

    parser.add_argument(
        "--nms",
        type=float,
        default=0.45,
        help="NMS IoU threshold",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="camera capture width",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="camera capture height",
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
        help="mirror webcam preview",
    )

    parser.add_argument(
        "--save",
        default=None,
        help="optional output video path, e.g. out.avi",
    )

    args = parser.parse_args()

    prefix_interp = make_interpreter(args.prefix)
    suffix_interp = make_interpreter(args.suffix)

    print_model_io("Prefix patch model", prefix_interp)
    print_model_io("Suffix model", suffix_interp)

    prefix_out_scale, prefix_out_zp = quant_params(output_detail(prefix_interp))
    suffix_in_scale, suffix_in_zp = quant_params(input_detail(suffix_interp))

    print("\nBoundary quantization:")
    print(" prefix output:", prefix_out_scale, prefix_out_zp)
    print(" suffix input :", suffix_in_scale, suffix_in_zp)

    if abs(prefix_out_scale - suffix_in_scale) < 1e-12 and prefix_out_zp == suffix_in_zp:
        print(" OK: direct int8 stitching")
    else:
        print(" WARNING: boundary differs, script will requantize before suffix")

    # Open camera
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nCamera opened: index={args.camera}, size={actual_w}x{actual_h}")

    writer = None
    if args.save is not None:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            args.save,
            fourcc,
            20.0,
            (actual_w, actual_h),
        )

    print("\nCamera started. Press 'q' to quit.")

    # FPS meters
    fps_e2e_smooth = None
    fps_infer_smooth = None
    fps_cam_smooth = None

    prev_loop_time = time.perf_counter()

    frame_count = 0
    fps_report_t0 = time.perf_counter()

    while True:
        loop_t0 = time.perf_counter()

        # ------------------------------------------------------------
        # 1. Camera read timing
        # ------------------------------------------------------------
        cam_t0 = time.perf_counter()
        ret, frame = cap.read()
        cam_t1 = time.perf_counter()

        if not ret:
            print("Failed to read frame.")
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        # ------------------------------------------------------------
        # 2. Inference timing
        # ------------------------------------------------------------
        infer_t0 = time.perf_counter()

        x = preprocess_frame_bgr_minus_128(frame)

        y = run_split_patch_pipeline(
            x,
            prefix_interp,
            suffix_interp,
        )

        boxes, scores, cells = decode_pred(
            y,
            conf_thresh=args.conf,
            nms_iou=args.nms,
        )

        infer_t1 = time.perf_counter()

        # ------------------------------------------------------------
        # 3. Draw
        # ------------------------------------------------------------
        vis = frame.copy()
        vis = draw_boxes(vis, boxes, scores)

        # ------------------------------------------------------------
        # 4. FPS calculation
        # ------------------------------------------------------------
        cam_dt = cam_t1 - cam_t0
        infer_dt = infer_t1 - infer_t0

        now = time.perf_counter()
        e2e_dt = now - prev_loop_time
        prev_loop_time = now

        cam_fps = 1.0 / max(cam_dt, 1e-9)
        infer_fps = 1.0 / max(infer_dt, 1e-9)
        e2e_fps = 1.0 / max(e2e_dt, 1e-9)

        alpha = 0.10

        if fps_cam_smooth is None:
            fps_cam_smooth = cam_fps
            fps_infer_smooth = infer_fps
            fps_e2e_smooth = e2e_fps
        else:
            fps_cam_smooth = (1 - alpha) * fps_cam_smooth + alpha * cam_fps
            fps_infer_smooth = (1 - alpha) * fps_infer_smooth + alpha * infer_fps
            fps_e2e_smooth = (1 - alpha) * fps_e2e_smooth + alpha * e2e_fps

        # ------------------------------------------------------------
        # 5. Overlay
        # ------------------------------------------------------------
        text1 = f"E2E FPS: {fps_e2e_smooth:.1f} | Infer FPS: {fps_infer_smooth:.1f}"
        text2 = f"Infer: {infer_dt * 1000:.1f} ms | det: {len(boxes)} | conf: {args.conf:.2f}"

        cv2.putText(
            vis,
            text1,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            text2,
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # ------------------------------------------------------------
        # 6. Display / save
        # ------------------------------------------------------------
        cv2.imshow("Patch-based TFLite camera", vis)

        if writer is not None:
            writer.write(vis)

        key = cv2.waitKey(1) & 0xFF

        loop_t1 = time.perf_counter()
        true_loop_dt = loop_t1 - loop_t0

        # ------------------------------------------------------------
        # 7. Print average FPS every 2 seconds
        # ------------------------------------------------------------
        frame_count += 1
        report_now = time.perf_counter()

        if report_now - fps_report_t0 >= 2.0:
            avg_fps = frame_count / (report_now - fps_report_t0)

            print(
                f"AVG E2E FPS: {avg_fps:.2f} | "
                f"Smooth E2E: {fps_e2e_smooth:.2f} | "
                f"Smooth Infer FPS: {fps_infer_smooth:.2f} | "
                f"Infer: {infer_dt * 1000:.2f} ms | "
                f"Loop: {true_loop_dt * 1000:.2f} ms | "
                f"Det: {len(boxes)}"
            )

            frame_count = 0
            fps_report_t0 = report_now

        if key == ord("q"):
            break

    cap.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()