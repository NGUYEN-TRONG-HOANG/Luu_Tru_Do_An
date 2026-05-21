import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np

# Try TensorFlow first, fallback to tflite_runtime
try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except Exception:
    from tflite_runtime.interpreter import Interpreter


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def nms_xyxy(
    boxes: List[List[float]],
    scores: List[float],
    iou_thresh: float = 0.45
) -> List[int]:
    if len(boxes) == 0:
        return []

    boxes_np = np.asarray(boxes, dtype=np.float32)
    scores_np = np.asarray(scores, dtype=np.float32)

    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    x2 = boxes_np[:, 2]
    y2 = boxes_np[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores_np.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union

        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return keep


class MCXFastestDetTFLite:
    def __init__(self, model_path: str):
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

        self.input_index = self.input_details["index"]
        self.output_index = self.output_details["index"]

        self.input_shape = tuple(self.input_details["shape"])   # (1, H, W, 3)
        self.output_shape = tuple(self.output_details["shape"]) # (1, GH, GW, C)

        self.in_h = int(self.input_shape[1])
        self.in_w = int(self.input_shape[2])

        self.grid_h = int(self.output_shape[1])
        self.grid_w = int(self.output_shape[2])
        self.out_ch = int(self.output_shape[3])

        self.input_dtype = self.input_details["dtype"]
        self.output_dtype = self.output_details["dtype"]

        self.input_scale, self.input_zp = self.input_details["quantization"]
        self.output_scale, self.output_zp = self.output_details["quantization"]

        print("=== Model info ===")
        print("Input shape :", self.input_shape)
        print("Input dtype :", self.input_dtype, "quant:", self.input_details["quantization"])
        print("Output shape:", self.output_shape)
        print("Output dtype:", self.output_dtype, "quant:", self.output_details["quantization"])

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        frame_bgr: original OpenCV image in BGR
        returns tensor with shape [1, H, W, 3]
        """
        img = cv2.resize(frame_bgr, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32)

        # Model expects BGR and centered around 0 via minus 128
        img = img - 128.0

        if self.input_dtype == np.int8:
            if self.input_scale > 0:
                img = np.round(img / self.input_scale + self.input_zp)
            img = np.clip(img, -128, 127).astype(np.int8)
        elif self.input_dtype == np.float32:
            img = img.astype(np.float32)
        else:
            raise TypeError(f"Unsupported input dtype: {self.input_dtype}")

        img = np.expand_dims(img, axis=0)
        return img

    def infer_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        x = self.preprocess(frame_bgr)
        self.interpreter.set_tensor(self.input_index, x)
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.output_index)[0]

        if self.output_dtype == np.int8:
            y = (y.astype(np.float32) - self.output_zp) * self.output_scale
        else:
            y = y.astype(np.float32)

        return y

    def decode(
        self,
        raw_pred: np.ndarray,
        orig_w: int,
        orig_h: int,
        conf_thresh: float = 0.25,
        nms_iou: float = 0.45,
    ) -> List[Tuple[List[int], float]]:
        """
        returns list of ([x1,y1,x2,y2], score)
        """
        boxes = []
        scores = []

        for gy in range(self.grid_h):
            for gx in range(self.grid_w):
                d = raw_pred[gy, gx]

                obj = float(sigmoid(d[0]))
                if obj < conf_thresh:
                    continue

                # decode raw head
                x_off = float(np.tanh(d[1]))
                y_off = float(np.tanh(d[2]))
                bw = float(sigmoid(d[3]))
                bh = float(sigmoid(d[4]))

                cx = (gx + x_off) / self.grid_w
                cy = (gy + y_off) / self.grid_h

                x1 = max(0.0, cx - bw / 2.0)
                y1 = max(0.0, cy - bh / 2.0)
                x2 = min(1.0, cx + bw / 2.0)
                y2 = min(1.0, cy + bh / 2.0)

                # to original image size
                px1 = int(round(x1 * orig_w))
                py1 = int(round(y1 * orig_h))
                px2 = int(round(x2 * orig_w))
                py2 = int(round(y2 * orig_h))

                boxes.append([px1, py1, px2, py2])
                scores.append(obj)

        keep = nms_xyxy(boxes, scores, iou_thresh=nms_iou)

        results = []
        for i in keep:
            results.append((boxes[i], scores[i]))
        return results

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        nms_iou: float = 0.45,
    ) -> List[Tuple[List[int], float]]:
        h, w = frame_bgr.shape[:2]
        raw = self.infer_raw(frame_bgr)
        return self.decode(raw, w, h, conf_thresh=conf_thresh, nms_iou=nms_iou)


def draw_detections(
    frame: np.ndarray,
    detections: List[Tuple[List[int], float]]
) -> np.ndarray:
    out = frame.copy()
    for box, score in detections:
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            f"person {score:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
    return out


def run_on_image(
    detector: MCXFastestDetTFLite,
    image_path: str,
    out_path: str,
    conf_thresh: float,
    nms_iou: float
):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    detections = detector.detect(frame, conf_thresh=conf_thresh, nms_iou=nms_iou)
    vis = draw_detections(frame, detections)

    print(f"Detections: {len(detections)}")
    for i, (box, score) in enumerate(detections):
        print(f"[{i}] box={box}, score={score:.4f}")

    cv2.imwrite(out_path, vis)
    print(f"Saved: {out_path}")

    cv2.imshow("MCX FastestDet", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_video(
    detector: MCXFastestDetTFLite,
    video_source,
    out_path: str,
    conf_thresh: float,
    nms_iou: float,
    display: bool = True
):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {video_source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame, conf_thresh=conf_thresh, nms_iou=nms_iou)
        vis = draw_detections(frame, detections)

        # FPS overlay optional
        cv2.putText(
            vis,
            f"Detections: {len(detections)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
            cv2.LINE_AA
        )

        if writer is not None:
            writer.write(vis)

        if display:
            cv2.imshow("MCX FastestDet", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved video: {out_path}")
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to .tflite model")
    parser.add_argument("--image", type=str, default=None, help="Path to image")
    parser.add_argument("--video", type=str, default=None, help="Path to video")
    parser.add_argument("--webcam", action="store_true", help="Use webcam")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam index")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--output", type=str, default="output.mp4", help="Output file")
    parser.add_argument("--no-display", action="store_true", help="Do not show window")
    return parser.parse_args()


def main():
    args = parse_args()

    detector = MCXFastestDetTFLite(args.model)

    if args.image:
        out_path = args.output
        if out_path.lower().endswith(".mp4"):
            out_path = os.path.splitext(out_path)[0] + ".jpg"
        run_on_image(
            detector,
            image_path=args.image,
            out_path=out_path,
            conf_thresh=args.conf,
            nms_iou=args.nms
        )
    elif args.video:
        run_on_video(
            detector,
            video_source=args.video,
            out_path=args.output,
            conf_thresh=args.conf,
            nms_iou=args.nms,
            display=not args.no_display
        )
    elif args.webcam:
        run_on_video(
            detector,
            video_source=args.camera_id,
            out_path="",
            conf_thresh=args.conf,
            nms_iou=args.nms,
            display=True
        )
    else:
        raise ValueError("Use one of: --image, --video, or --webcam")


if __name__ == "__main__":
    main()