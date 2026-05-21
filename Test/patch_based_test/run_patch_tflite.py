# run_patch_tflite.py

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except Exception as e:
    raise RuntimeError(
        "TensorFlow is required for this script. Install with: pip install tensorflow"
    ) from e


# ============================================================
# Model / patch constants from notebook
# ============================================================
INPUT_H = 128
INPUT_W = 160
INPUT_C = 3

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
    interp = Interpreter(model_path=path)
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

    expected = tuple(in_d["shape"].tolist())
    if x_int8.shape != expected:
        raise ValueError(f"Input shape mismatch: got {x_int8.shape}, expected {expected}")

    if x_int8.dtype != np.int8:
        raise ValueError(f"Input dtype must be int8, got {x_int8.dtype}")

    interp.set_tensor(in_d["index"], x_int8)
    interp.invoke()
    return interp.get_tensor(out_d["index"])


def print_model_io(name, interp):
    in_d = input_detail(interp)
    out_d = output_detail(interp)

    print(f"\n{name}")
    print("  input :", in_d["shape"], in_d["dtype"], "quant =", in_d["quantization"])
    print("  output:", out_d["shape"], out_d["dtype"], "quant =", out_d["quantization"])


# ============================================================
# Preprocess
# ============================================================
def preprocess_image_bgr_minus_128(image_path: str):
    """
    Same logic as training:
      RGB image -> resize 160x128 -> BGR -> subtract 128

    Output float32:
      [1,128,160,3], BGR - 128
    """
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((INPUT_W, INPUT_H), Image.BILINEAR)

    arr_rgb = np.asarray(img_resized).astype(np.float32)
    arr_bgr = arr_rgb[..., ::-1]
    arr = arr_bgr - 128.0

    return arr[None, ...].astype(np.float32), img


# ============================================================
# Patch-based split pipeline
# ============================================================
def run_split_patch_pipeline(
    x_full_float,
    prefix_interp,
    suffix_interp,
    verbose=False,
):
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
        patch = x_full_int8[:, r["iy0"]:r["iy1"], r["ix0"]:r["ix1"], :]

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

        valid = stem_patch[:, r["ly0"]:r["ly1"], r["lx0"]:r["lx1"], :]

        if not boundary_same:
            valid = requantize_int8(
                valid,
                src_scale=prefix_out_scale,
                src_zp=prefix_out_zp,
                dst_scale=suffix_in_scale,
                dst_zp=suffix_in_zp,
            )

        stitched_stem[:, r["oy0"]:r["oy1"], r["ox0"]:r["ox1"], :] = valid

        if verbose:
            print(
                f"{r['name']}: "
                f"input crop y={r['iy0']}:{r['iy1']} x={r['ix0']}:{r['ix1']} -> "
                f"valid y={r['ly0']}:{r['ly1']} x={r['lx0']}:{r['lx1']} -> "
                f"stem y={r['oy0']}:{r['oy1']} x={r['ox0']}:{r['ox1']}"
            )

    y_int8 = run_tflite(suffix_interp, stitched_stem)
    y_float = dequantize_int8_to_float(y_int8, suffix_out_scale, suffix_out_zp)

    return stitched_stem, y_int8, y_float


def run_full_tflite(x_full_float, full_interp):
    in_d = input_detail(full_interp)
    out_d = output_detail(full_interp)

    in_scale, in_zp = quant_params(in_d)
    out_scale, out_zp = quant_params(out_d)

    x_int8 = quantize_float_to_int8(x_full_float, in_scale, in_zp)
    y_int8 = run_tflite(full_interp, x_int8)
    y_float = dequantize_int8_to_float(y_int8, out_scale, out_zp)

    return y_int8, y_float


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
    if not boxes:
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
    pred: [1,16,20,6] or [16,20,6], float logits.

    channels:
      0 objectness logit
      1 tx -> tanh
      2 ty -> tanh
      3 tw -> sigmoid
      4 th -> sigmoid
      5 class logit, ignored for single-class model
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
# Visualization
# ============================================================
def draw_boxes(original_img, boxes, scores, out_path):
    img = original_img.copy()
    W, H = img.size
    draw = ImageDraw.Draw(img)

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box

        xy = [
            int(round(x1 * W)),
            int(round(y1 * H)),
            int(round(x2 * W)),
            int(round(y2 * H)),
        ]

        draw.rectangle(xy, outline="red", width=max(2, W // 250))
        draw.text((xy[0], max(0, xy[1] - 14)), f"person {score:.2f}", fill="red")

    img.save(out_path)
    print("Saved result:", out_path)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--prefix", required=True, help="prefix_patch_model_66x82_int8.tflite")
    parser.add_argument("--suffix", required=True, help="suffix_model_stem_64x80_int8.tflite")
    parser.add_argument("--image", required=True, help="input image path")
    parser.add_argument("--out", default="result_patch.jpg", help="output image path")

    parser.add_argument("--full", default=None, help="optional original full int8 TFLite for comparison")

    parser.add_argument("--conf", type=float, default=0.45, help="confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    prefix_interp = make_interpreter(args.prefix)
    suffix_interp = make_interpreter(args.suffix)

    print_model_io("Prefix patch model", prefix_interp)
    print_model_io("Suffix model", suffix_interp)

    prefix_out_scale, prefix_out_zp = quant_params(output_detail(prefix_interp))
    suffix_in_scale, suffix_in_zp = quant_params(input_detail(suffix_interp))

    print("\nBoundary quantization:")
    print("  prefix output:", prefix_out_scale, prefix_out_zp)
    print("  suffix input :", suffix_in_scale, suffix_in_zp)

    if abs(prefix_out_scale - suffix_in_scale) < 1e-12 and prefix_out_zp == suffix_in_zp:
        print("  OK: direct int8 stitching")
    else:
        print("  WARNING: boundary differs, script will requantize valid regions before stitching")

    x_float, original_img = preprocess_image_bgr_minus_128(args.image)

    stitched, y_int8, y_float = run_split_patch_pipeline(
        x_float,
        prefix_interp,
        suffix_interp,
        verbose=args.verbose,
    )

    boxes, scores, cells = decode_pred(y_float, conf_thresh=args.conf, nms_iou=args.nms)

    print("\nSplit patch TFLite detections:")
    print("  count:", len(boxes))

    for i, (b, s, c) in enumerate(zip(boxes, scores, cells)):
        print(
            f"  #{i}: cell={c}, score={s:.4f}, "
            f"box=[{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]"
        )

    draw_boxes(original_img, boxes, scores, args.out)

    summary = {
        "image": args.image,
        "prefix": args.prefix,
        "suffix": args.suffix,
        "conf": args.conf,
        "nms": args.nms,
        "split_patch": {
            "detections": [
                {
                    "cell": [int(c[0]), int(c[1])],
                    "score": float(s),
                    "box_xyxy_norm": [float(v) for v in b],
                }
                for b, s, c in zip(boxes, scores, cells)
            ],
        },
    }

    if args.full is not None:
        full_interp = make_interpreter(args.full)
        print_model_io("Original full model", full_interp)

        _, y_full_float = run_full_tflite(x_float, full_interp)

        diff = np.abs(y_full_float - y_float)
        print("\nCompare split patch vs full TFLite:")
        print("  max abs diff :", float(diff.max()))
        print("  mean abs diff:", float(diff.mean()))

        full_boxes, full_scores, full_cells = decode_pred(
            y_full_float,
            conf_thresh=args.conf,
            nms_iou=args.nms,
        )

        print("\nFull TFLite detections:")
        print("  count:", len(full_boxes))

        for i, (b, s, c) in enumerate(zip(full_boxes, full_scores, full_cells)):
            print(
                f"  #{i}: cell={c}, score={s:.4f}, "
                f"box=[{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}]"
            )

        summary["full_tflite_compare"] = {
            "max_abs_diff_dequant": float(diff.max()),
            "mean_abs_diff_dequant": float(diff.mean()),
            "detections": [
                {
                    "cell": [int(c[0]), int(c[1])],
                    "score": float(s),
                    "box_xyxy_norm": [float(v) for v in b],
                }
                for b, s, c in zip(full_boxes, full_scores, full_cells)
            ],
        }

    summary_path = str(Path(args.out).with_suffix(".json"))
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()