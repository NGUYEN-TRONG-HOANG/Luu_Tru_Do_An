import argparse
import time
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# TFLite import
# ============================================================
def load_tflite_interpreter(model_path: str):
    """
    Ưu tiên dùng tensorflow.lite.Interpreter.
    Nếu máy chỉ cài tflite_runtime thì dùng fallback.
    """
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=model_path)
        return interpreter
    except Exception as e_tf:
        print("[WARN] Cannot import/use tensorflow.lite.Interpreter:", e_tf)

    try:
        from tflite_runtime.interpreter import Interpreter
        interpreter = Interpreter(model_path=model_path)
        return interpreter
    except Exception as e_rt:
        raise RuntimeError(
            "Cannot load TFLite interpreter. Install one of:\n"
            "  pip install tensorflow\n"
            "or\n"
            "  pip install tflite-runtime\n"
        ) from e_rt


# ============================================================
# Math helpers
# ============================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def nms_xyxy(boxes, scores, iou_threshold=0.5):
    """
    Pure NumPy NMS.

    boxes: [N, 4] in xyxy pixel coordinates
    scores: [N]
    """
    if len(boxes) == 0:
        return []

    boxes = boxes.astype(np.float32)
    scores = scores.astype(np.float32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-9)

        remain = np.where(iou <= iou_threshold)[0]
        order = order[remain + 1]

    return keep


# ============================================================
# Preprocess / Postprocess
# ============================================================
def preprocess_bgr_frame(frame_bgr, input_detail):
    """
    Model gốc của bạn dùng:
    - BGR
    - resize trực tiếp về 256x192
    - NCHW
    - float32 / 255.0

    Script cũng hỗ trợ nếu TFLite input là NHWC.
    """
    input_shape = input_detail["shape"].tolist()
    input_dtype = input_detail["dtype"]

    # Detect layout
    if input_shape == [1, 3, 192, 256]:
        layout = "NCHW"
        input_h = 192
        input_w = 256
    elif input_shape == [1, 192, 256, 3]:
        layout = "NHWC"
        input_h = 192
        input_w = 256
    else:
        raise ValueError(f"Unsupported TFLite input shape: {input_shape}")

    resized = cv2.resize(frame_bgr, (input_w, input_h), interpolation=cv2.INTER_LINEAR)

    if layout == "NCHW":
        x = resized.transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0
    else:
        x = resized[None, ...].astype(np.float32) / 255.0

    # Quantize input if model input is int8/uint8
    if input_dtype in [np.int8, np.uint8]:
        scale, zero_point = input_detail["quantization"]

        if scale == 0:
            raise RuntimeError("Input quantization scale is 0.")

        xq = np.round(x / scale + zero_point)
        qinfo = np.iinfo(input_dtype)
        xq = np.clip(xq, qinfo.min, qinfo.max).astype(input_dtype)
        return xq

    return x.astype(input_dtype)


def dequantize_output(output, output_detail):
    """
    Nếu output là int8/uint8 thì dequantize về float32.
    Nếu output là float32 thì giữ nguyên.
    """
    output_dtype = output_detail["dtype"]

    if output_dtype in [np.int8, np.uint8]:
        scale, zero_point = output_detail["quantization"]

        if scale == 0:
            raise RuntimeError("Output quantization scale is 0.")

        return (output.astype(np.float32) - zero_point) * scale

    return output.astype(np.float32)


def decode_fastestdet_output(
    output,
    frame_width,
    frame_height,
    conf_threshold=0.25,
    nms_threshold=0.50,
):
    """
    Decode FastestDet output.

    Expected:
    - NCHW: [1, 6, 12, 16]
    hoặc
    - NHWC: [1, 12, 16, 6]

    Channel:
    - 0   : objectness
    - 1-4 : bbox regression
    - 5   : person class score
    """

    # Remove batch dimension
    if output.ndim == 4:
        output = output[0]

    # Convert to HWC
    if output.shape == (6, 12, 16):
        pred = output.transpose(1, 2, 0)  # [12, 16, 6]
    elif output.shape == (12, 16, 6):
        pred = output
    else:
        raise ValueError(f"Unsupported output shape after batch removed: {output.shape}")

    grid_h, grid_w, channels = pred.shape

    if channels != 6:
        raise ValueError(f"Expected 6 output channels, got {channels}")

    pobj = pred[..., 0]
    preg = pred[..., 1:5]
    pcls = pred[..., 5]

    # FastestDet confidence
    # Repo gốc: score = pobj^0.6 * max_class_prob^0.4
    # Với 1 class: max_class_prob = pcls
    pobj = np.clip(pobj, 0.0, 1.0)
    pcls = np.clip(pcls, 0.0, 1.0)
    scores_map = np.power(pobj, 0.6) * np.power(pcls, 0.4)

    boxes = []
    scores = []

    for gy in range(grid_h):
        for gx in range(grid_w):
            score = scores_map[gy, gx]

            if score < conf_threshold:
                continue

            tx = preg[gy, gx, 0]
            ty = preg[gy, gx, 1]
            tw = preg[gy, gx, 2]
            th = preg[gy, gx, 3]

            # Theo handle_preds() gốc:
            # bw  = sigmoid(tw)
            # bh  = sigmoid(th)
            # bcx = (tanh(tx) + gx) / W
            # bcy = (tanh(ty) + gy) / H
            bw = sigmoid(tw)
            bh = sigmoid(th)
            bcx = (np.tanh(tx) + gx) / grid_w
            bcy = (np.tanh(ty) + gy) / grid_h

            x1 = bcx - 0.5 * bw
            y1 = bcy - 0.5 * bh
            x2 = bcx + 0.5 * bw
            y2 = bcy + 0.5 * bh

            # Clip normalized coordinates
            x1 = np.clip(x1, 0.0, 1.0)
            y1 = np.clip(y1, 0.0, 1.0)
            x2 = np.clip(x2, 0.0, 1.0)
            y2 = np.clip(y2, 0.0, 1.0)

            # Map normalized box to original camera frame
            box = [
                x1 * frame_width,
                y1 * frame_height,
                x2 * frame_width,
                y2 * frame_height,
            ]

            boxes.append(box)
            scores.append(float(score))

    if len(boxes) == 0:
        return []

    boxes = np.array(boxes, dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)

    keep = nms_xyxy(boxes, scores, iou_threshold=nms_threshold)

    detections = []

    for idx in keep:
        x1, y1, x2, y2 = boxes[idx]

        detections.append(
            {
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "score": float(scores[idx]),
                "class_id": 0,
                "class_name": "person",
            }
        )

    return detections


# ============================================================
# Visualization
# ============================================================
def draw_detections(frame, detections, fps=None):
    h, w = frame.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        score = det["score"]

        x1 = int(np.clip(round(x1), 0, w - 1))
        y1 = int(np.clip(round(y1), 0, h - 1))
        x2 = int(np.clip(round(x2), 0, w - 1))
        y2 = int(np.clip(round(y2), 0, h - 1))

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"person {score:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


# ============================================================
# Main camera loop
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="FastestDet_person_256x192_int8.tflite",
        help="Path to FastestDet TFLite model.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index. Usually 0 for laptop webcam.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--nms",
        type=float,
        default=0.50,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--cam_width",
        type=int,
        default=640,
        help="Requested camera width.",
    )
    parser.add_argument(
        "--cam_height",
        type=int,
        default=480,
        help="Requested camera height.",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror webcam display horizontally.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="",
        help="Optional output video path, e.g. output.mp4",
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("Loading TFLite model:", model_path)
    interpreter = load_tflite_interpreter(str(model_path))
    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    print("\nTFLite input:")
    print("name :", input_detail["name"])
    print("shape:", input_detail["shape"])
    print("dtype:", input_detail["dtype"])
    print("quant:", input_detail["quantization"])

    print("\nTFLite output:")
    print("name :", output_detail["name"])
    print("shape:", output_detail["shape"])
    print("dtype:", output_detail["dtype"])
    print("quant:", output_detail["quantization"])

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)

    writer = None

    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps_out = 20.0
        save_path = args.save

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = cv2.VideoWriter(save_path, fourcc, fps_out, (actual_w, actual_h))
        print("Saving video to:", save_path)

    print("\nPress 'q' to quit.")

    fps = 0.0
    last_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame.")
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        frame_h, frame_w = frame.shape[:2]

        # Preprocess
        input_tensor = preprocess_bgr_frame(frame, input_detail)

        # Inference
        t0 = time.time()
        interpreter.set_tensor(input_detail["index"], input_tensor)
        interpreter.invoke()
        raw_output = interpreter.get_tensor(output_detail["index"])
        infer_time = time.time() - t0

        output_float = dequantize_output(raw_output, output_detail)

        # Decode
        detections = decode_fastestdet_output(
            output_float,
            frame_width=frame_w,
            frame_height=frame_h,
            conf_threshold=args.conf,
            nms_threshold=args.nms,
        )

        # FPS smoothing
        now = time.time()
        dt = now - last_time
        last_time = now

        if dt > 0:
            instant_fps = 1.0 / dt
            fps = 0.9 * fps + 0.1 * instant_fps if fps > 0 else instant_fps

        vis = frame.copy()
        vis = draw_detections(vis, detections, fps=fps)

        cv2.putText(
            vis,
            f"Infer: {infer_time * 1000:.1f} ms | Persons: {len(detections)}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("FastestDet Person Detection - TFLite", vis)

        if writer is not None:
            writer.write(vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()