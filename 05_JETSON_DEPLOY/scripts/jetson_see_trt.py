"""
Standalone TensorRT FP16 Inference & Preprocessing Module for NVIDIA Jetson Nano
================================================================================
- Zero dependency on `ultralytics` or `torch` (runs cleanly on JetPack 4.6 Python 3.6–3.8!).
- Uses EXACT same IMX219 lens shading removal + fisheye 160deg undistortion LUT as training.
- Works identically with YOLOv5nu, YOLOv8n, and YOLO11n static ONNX->TRT FP16 engines
  (auto-detects input imgsz and output shape [1, 4+nc, N]).
- Includes SignTemporalFilter (temporal voting debounce + stricter red-light protection)
  and end-to-end latency/FPS benchmarking for Technical Paper logging.

Usage on Jetson Nano:
    # 1. Benchmark real FPS (Preprocess + TRT Inference + NMS):
    python3 jetson_see_trt.py --engine yolov8n_see_416_opset12_fp16.engine --benchmark 200

    # 2. Run on a single raw or preprocessed test image:
    python3 jetson_see_trt.py --engine yolov8n_see_416_opset12_fp16.engine --image test.jpg --raw --save out.jpg
"""

import argparse
from collections import Counter, deque
import json
import os
import time
import cv2
import numpy as np


DEFAULT_CLASSES = [
    "sign_stop",         # 0
    "sign_speed_limit",  # 1
    "sign_turn_left",    # 2
    "sign_turn_right",   # 3
    "sign_go_straight",  # 4
    "sign_no_entry",     # 5
    "sign_pedestrian",   # 6
    "tl_red",            # 7
    "tl_yellow",         # 8
    "tl_green",          # 9
]


class ImagePreprocessor:
    """Fast LUT-based IMX219 pink-shading removal + 160deg fisheye undistortion (<1 ms on Jetson)."""

    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.w, self.h = self.cfg["image_size"]

        sh = self.cfg["shading"]
        self.shading_enabled = sh.get("enabled", True)
        if self.shading_enabled:
            yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
            cx, cy = (self.w - 1) / 2.0, (self.h - 1) / 2.0
            u = (xx - cx) / cx
            v = (yy - cy) / cy
            r2 = (u * u + v * v) / 2.0
            cr, cb = sh["coeff_r"], sh["coeff_b"]
            mg = float(sh.get("max_gain", 3.0))
            pr = np.clip(1.0 + cr[0] * r2 + cr[1] * (r2 ** 2) + cr[2] * (r2 ** 3), 1.0 / mg, mg)
            pb = np.clip(1.0 + cb[0] * r2 + cb[1] * (r2 ** 2) + cb[2] * (r2 ** 3), 1.0 / mg, mg)
            self.inv_r = (1.0 / pr).astype(np.float32)
            self.inv_b = (1.0 / pb).astype(np.float32)

        ud = self.cfg["undistort"]
        self.undistort_enabled = ud.get("enabled", True)
        if self.undistort_enabled:
            K = np.array(
                [[ud["fx"], 0.0, ud["cx"]], [0.0, ud["fy"], ud["cy"]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            D = np.array(ud["dist_coeffs"], dtype=np.float64)
            alpha = float(ud.get("alpha", 0.65))
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (self.w, self.h), alpha, (self.w, self.h))
            self.map1, self.map2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (self.w, self.h), cv2.CV_16SC2)

    def process(self, bgr: np.ndarray) -> np.ndarray:
        if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
            bgr = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        out = bgr
        if self.shading_enabled:
            f = out.astype(np.float32)
            f[:, :, 2] *= self.inv_r
            f[:, :, 0] *= self.inv_b
            out = np.clip(f, 0, 255).astype(np.uint8)
        if self.undistort_enabled:
            out = cv2.remap(out, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out


def letterbox(bgr: np.ndarray, new_shape: int = 416, color=(114, 114, 114)):
    """Ultralytics-compatible letterbox resize preserving aspect ratio."""
    h, w = bgr.shape[:2]
    r = min(float(new_shape) / h, float(new_shape) / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0
    if (w, h) != new_unpad:
        bgr = cv2.resize(bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, r, (dw, dh)


def nms_boxes(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45):
    """Fast pure-NumPy Non-Maximum Suppression."""
    if len(boxes_xyxy) == 0:
        return []
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


class SeeDetectorTRT:
    """TensorRT FP16 detector for YOLOv5nu / YOLOv8n / YOLO11n on Jetson Nano."""

    def __init__(
        self,
        engine_path: str,
        classes_path: str = "",
        preprocess_cfg: str = "",
        conf_thresh: float = 0.35,
        red_light_conf: float = 0.25,
        iou_thresh: float = 0.45,
    ):
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt

        self.cuda = cuda
        self.trt = trt
        self.conf_thresh = conf_thresh
        self.red_light_conf = red_light_conf
        self.iou_thresh = iou_thresh

        if classes_path and os.path.exists(classes_path):
            with open(classes_path, "r", encoding="utf-8") as f:
                self.classes = [ln.strip() for ln in f if ln.strip()]
        else:
            self.classes = list(DEFAULT_CLASSES)

        self.preprocessor = ImagePreprocessor(preprocess_cfg) if (preprocess_cfg and os.path.exists(preprocess_cfg)) else None

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine: {}".format(engine_path))
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Allocate host/device buffers (compatible with TRT 8.x bindings AND TRT 10.x tensor API)
        self.use_v3 = hasattr(self.engine, "num_io_tensors") and hasattr(self.context, "execute_async_v3")
        self.bindings = []
        if self.use_v3:
            self.in_name = self.engine.get_tensor_name(0)
            self.out_name = self.engine.get_tensor_name(1)
            self.in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
            self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
            in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.in_name))
            out_dtype = trt.nptype(self.engine.get_tensor_dtype(self.out_name))
        else:
            self.in_shape = tuple(self.engine.get_binding_shape(0))
            self.out_shape = tuple(self.engine.get_binding_shape(1))
            in_dtype = trt.nptype(self.engine.get_binding_dtype(0))
            out_dtype = trt.nptype(self.engine.get_binding_dtype(1))

        self.imgsz = int(self.in_shape[2])
        self.h_input = cuda.pagelocked_empty(int(np.prod(self.in_shape)), dtype=in_dtype)
        self.h_output = cuda.pagelocked_empty(int(np.prod(self.out_shape)), dtype=out_dtype)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.bindings = [int(self.d_input), int(self.d_output)]

    def infer_raw_tensor(self, blob: np.ndarray) -> np.ndarray:
        np.copyto(self.h_input, blob.ravel())
        self.cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        if self.use_v3:
            self.context.set_tensor_address(self.in_name, int(self.d_input))
            self.context.set_tensor_address(self.out_name, int(self.d_output))
            self.context.execute_async_v3(stream_handle=self.stream.handle)
        else:
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        self.cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        return self.h_output.reshape(self.out_shape)

    def decode(self, raw_out: np.ndarray, ratio: float, pad, orig_hw):
        """Decode Ultralytics YOLOv5u/v8/v11 output [1, 4+nc, N] into list of detections."""
        pred = raw_out[0]
        # Transpose [4+nc, N] -> [N, 4+nc]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        # Apply lower confidence threshold specifically for tl_red (class 7) for safety!
        min_thr = np.where(cls_ids == 7, self.red_light_conf, self.conf_thresh)
        keep_mask = confs >= min_thr
        if not np.any(keep_mask):
            return []

        boxes_xywh = boxes_xywh[keep_mask]
        confs = confs[keep_mask]
        cls_ids = cls_ids[keep_mask]

        # Convert cx,cy,w,h -> x1,y1,x2,y2 in original image coordinates
        dw, dh = pad
        h0, w0 = orig_hw
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw / 2.0 - dw) / ratio, 0.0, w0)
        y1 = np.clip((cy - bh / 2.0 - dh) / ratio, 0.0, h0)
        x2 = np.clip((cx + bw / 2.0 - dw) / ratio, 0.0, w0)
        y2 = np.clip((cy + bh / 2.0 - dh) / ratio, 0.0, h0)
        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # Class-aware NMS (offset by class_id * 4096)
        offsets = cls_ids.astype(np.float32)[:, None] * 4096.0
        keep_idx = nms_boxes(xyxy + offsets, confs, self.iou_thresh)

        dets = []
        for k in keep_idx:
            cid = int(cls_ids[k])
            dets.append({
                "class_id": cid,
                "class_name": self.classes[cid] if cid < len(self.classes) else str(cid),
                "conf": float(confs[k]),
                "bbox": [float(xyxy[k, 0]), float(xyxy[k, 1]), float(xyxy[k, 2]), float(xyxy[k, 3])],
                "w": float(xyxy[k, 2] - xyxy[k, 0]),
                "h": float(xyxy[k, 3] - xyxy[k, 1]),
            })
        return dets

    def detect(self, bgr: np.ndarray, apply_preprocess: bool = True):
        t0 = time.perf_counter()
        if apply_preprocess and self.preprocessor is not None:
            img = self.preprocessor.process(bgr)
        else:
            img = bgr
        orig_hw = img.shape[:2]
        lb, ratio, pad = letterbox(img, self.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=self.h_input.dtype)
        t1 = time.perf_counter()

        raw_out = self.infer_raw_tensor(blob)
        t2 = time.perf_counter()

        dets = self.decode(raw_out, ratio, pad, orig_hw)
        t3 = time.perf_counter()

        timing_ms = {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }
        return dets, img, timing_ms


class SignTemporalFilter:
    """
    Temporal voting filter to prevent single-frame false triggers on JetRacer Smart City.
    Triggers a confirmed signal only when seen >= min_hits times inside the last `window` frames
    and its height exceeds `min_trigger_h` (close enough to act!).
    """

    def __init__(self, window: int = 5, min_hits: int = 3, min_trigger_h: float = 18.0):
        self.history = deque(maxlen=window)
        self.min_hits = min_hits
        self.min_trigger_h = min_trigger_h

    def update(self, detections):
        frame_classes = set()
        for d in detections:
            # Red traffic light (class 7) triggers immediately even at smaller distant height!
            req_h = 10.0 if d["class_id"] == 7 else self.min_trigger_h
            if d["h"] >= req_h:
                frame_classes.add(d["class_name"])
        self.history.append(frame_classes)

        counts = Counter()
        for s in self.history:
            for cname in s:
                counts[cname] += 1

        confirmed = []
        for cname, cnt in counts.items():
            req = 2 if cname == "tl_red" else self.min_hits
            if cnt >= req:
                confirmed.append(cname)
        return confirmed


def main():
    cfg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    parser = argparse.ArgumentParser(description="Jetson Nano TensorRT FP16 SEE detector & benchmark")
    parser.add_argument("--engine", type=str, required=True, help="Path to *_fp16.engine")
    parser.add_argument("--config", type=str, default=os.path.join(cfg_dir, "preprocess_config.json"), help="Path to preprocess_config.json")
    parser.add_argument("--classes", type=str, default=os.path.join(cfg_dir, "classes.txt"), help="Path to classes.txt")
    parser.add_argument("--image", type=str, default="", help="Optional test image path")
    parser.add_argument("--raw", action="store_true", help="Apply shading + fisheye undistort (for raw CSI frames)")
    parser.add_argument("--save", type=str, default="", help="Save annotated image to this path")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--benchmark", type=int, default=0, help="Run N benchmark iterations and print FPS/latency")
    args = parser.parse_args()

    det = SeeDetectorTRT(
        engine_path=args.engine,
        classes_path=args.classes,
        preprocess_cfg=args.config,
        conf_thresh=args.conf,
    )
    print("[INFO] Loaded engine={} | input={} | output={}".format(args.engine, det.in_shape, det.out_shape))

    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise FileNotFoundError("Cannot read image: {}".format(args.image))
        dets, clean_img, t_ms = det.detect(bgr, apply_preprocess=args.raw)
        print("Detections ({}):".format(len(dets)))
        for d in dets:
            print("  {class_name} ({conf:.2f}) bbox={[round(x,1) for x in d['bbox']]}".format(**d))
        print("Timing: preprocess={preprocess_ms:.2f}ms | infer={infer_ms:.2f}ms | post={postprocess_ms:.2f}ms | total={total_ms:.2f}ms".format(**t_ms))
        if args.save:
            vis = clean_img.copy()
            for d in dets:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, "{} {:.2f}".format(d["class_name"], d["conf"]), (x1, max(12, y1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imwrite(args.save, vis)
            print("Saved preview:", args.save)

    if args.benchmark > 0:
        dummy = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        for _ in range(20):
            det.detect(dummy, apply_preprocess=True)
        pre_l, inf_l, post_l, tot_l = [], [], [], []
        for _ in range(args.benchmark):
            _, _, t_ms = det.detect(dummy, apply_preprocess=True)
            pre_l.append(t_ms["preprocess_ms"])
            inf_l.append(t_ms["infer_ms"])
            post_l.append(t_ms["postprocess_ms"])
            tot_l.append(t_ms["total_ms"])
        mean_tot = float(np.mean(tot_l))
        print("\n=== JETSON NANO END-TO-END BENCHMARK ({} iters, imgsz={}) ===".format(args.benchmark, det.imgsz))
        print("  Preprocess (Shading + Undistort + Letterbox): {:.2f} ms".format(np.mean(pre_l)))
        print("  TensorRT FP16 GPU Inference                 : {:.2f} ms (p95={:.2f} ms)".format(np.mean(inf_l), np.percentile(inf_l, 95)))
        print("  Postprocess (Decode + NMS)                  : {:.2f} ms".format(np.mean(post_l)))
        print("  TOTAL END-TO-END                            : {:.2f} ms  ->  {:.1f} FPS".format(mean_tot, 1000.0 / mean_tot))


if __name__ == "__main__":
    main()
