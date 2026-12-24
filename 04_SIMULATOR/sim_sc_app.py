# -*- coding: utf-8 -*-
"""Smart City Dual-Model ONNX Simulator + Web UI (JetRacer FA2026 - Bai 1 SEE).

Ket hop dong thoi 2 mo hinh ONNX that tren anh sa ban `Sa_ban_SC.jpg`:
  1. Model 1 (Bam mat duong): `lane_road_only_fast.onnx` / `lane_road_only_resse.onnx`
     tu repo Speed_Track -> xuat mask `Ch0` (drivable_road) -> BEV + Pure Pursuit.
  2. Model 2 (Nhan dien bien bao SEE): `yolov5nu_see_416_opset12.onnx`,
     `yolov8n_see_416_opset12.onnx`, `yolo11n_see_416_opset12.onnx` (tu Colab)
     -> suy dien truc tiep tren anh camera gia lap 320x240 co chieu 3D bien bao that.

Chay truc tiep bang OpenCV `cv2.dnn` (tu dong dung `onnxruntime` neu co, khong bat buoc cai them).
Mo trinh duyet tai: http://127.0.0.1:8768
"""

from __future__ import print_function

import argparse
import base64
import json
import math
import os
import sys
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import urlparse

import cv2
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SIM_DIR)
SPEED_DIR = os.path.join(ROOT_DIR, 'Speed_Track')
if SPEED_DIR not in sys.path:
    sys.path.insert(0, SPEED_DIR)

from src.jetracer_baseline.control.driver import servo_output_for  # noqa: E402
from src.jetracer_baseline.perception.lane_cnn import (  # noqa: E402
    IN_H,
    IN_W,
    PROC_H,
    PROC_W,
    SEG_H,
    SEG_W,
    _build_warp,
)

DEFAULT_MAP = os.path.join(ROOT_DIR, '00_docs_and_maps', 'Sa_ban_SC.jpg')
DEFAULT_LANE_DIR = os.path.join(SPEED_DIR, 'models')
DEFAULT_SEE_DIR = os.path.join(ROOT_DIR, '01_SEE', 'models')
DEFAULT_CLEAN_DIR = os.path.join(ROOT_DIR, '01_SEE', 'data', 'clean', 'images')
DEFAULT_HTML = os.path.join(SIM_DIR, 'sim_sc_app.html')

ROI_TOP = 0.34
ROI_Y0 = int(PROC_H * ROI_TOP)  # 81
WARP_SRC = [[0.00, 0.92], [1.00, 0.92], [0.66, 0.42], [0.33, 0.42]]
WARP_DST_MARGIN = 0.32
M_BEV_STD = _build_warp(PROC_W, PROC_H, WARP_SRC, WARP_DST_MARGIN)

SEE_CLASSES = [
    'sign_stop',         # 0
    'sign_speed_limit',  # 1
    'sign_turn_left',    # 2
    'sign_turn_right',   # 3
    'sign_go_straight',  # 4
    'sign_no_entry',     # 5
    'sign_pedestrian',   # 6
    'tl_red',            # 7
    'tl_yellow',         # 8
    'tl_green',          # 9
]

SIGN_COLORS_BGR = {
    2: (246, 130, 59),   # turn_left blue
    3: (212, 182, 6),    # turn_right cyan
    4: (94, 197, 34),    # go_straight green
    5: (80, 72, 236),    # no_entry red
}

SIGN_SHORT = {
    2: 'TURN_LEFT',
    3: 'TURN_RIGHT',
    4: 'GO_STRAIGHT',
    5: 'NO_ENTRY',
}

# Real close-up sign crops from dataset_see_clean for photorealistic 3D billboard projection
SPRITE_SPECS = {
    4: ('201007_frame_000044.jpg', (212, 16, 35, 54)),   # sign_go_straight
    2: ('201007_frame_000102.jpg', (199, 24, 32, 47)),   # sign_turn_left
    3: ('201007_frame_000162.jpg', (276, 23, 33, 57)),   # sign_turn_right
    5: ('201007_frame_000120.jpg', (233, 39, 25, 34)),   # sign_no_entry
}


# =============================================================================
# 1. DUAL ONNX BACKENDS (cv2.dnn + optional onnxruntime)
# =============================================================================

class LaneOnnxRunner(object):
    """Chay model LaneNetTiny / LaneRoadOnly (.onnx) bang onnxruntime hoac cv2.dnn."""

    def __init__(self, onnx_path):
        self.path = onnx_path
        self.backend = 'cv2.dnn'
        self._ort = None
        self._net = None
        try:
            import onnxruntime as ort
            self._ort = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            self._in_name = self._ort.get_inputs()[0].name
            self.backend = 'onnxruntime'
        except Exception:
            self._net = cv2.dnn.readNetFromONNX(onnx_path)
            self.backend = 'cv2.dnn'

    def infer(self, cam_bgr):
        roi = cam_bgr[ROI_Y0:, :]
        blob = cv2.dnn.blobFromImage(roi, 1.0, (IN_W, IN_H), (0.0, 0.0, 0.0), swapRB=False, crop=False)
        t0 = time.perf_counter()
        if self._ort is not None:
            outs = self._ort.run(None, {self._in_name: blob})
            seg = outs[0]
        else:
            self._net.setInput(blob)
            seg = self._net.forward()
        ms = (time.perf_counter() - t0) * 1000.0
        if seg.size == 3 * SEG_H * SEG_W:
            return seg.reshape(3, SEG_H, SEG_W)[0], ms
        if seg.size == 2 * SEG_H * SEG_W:
            return seg.reshape(2, SEG_H, SEG_W)[0], ms
        return seg.reshape(SEG_H, SEG_W), ms


class SeeYoloOnnxRunner(object):
    """Chay model YOLO SEE (.onnx) tu Colab (yolov5nu / yolov8n / yolo11n) bang cv2.dnn / ort."""

    def __init__(self, onnx_path, imgsz=416):
        self.path = onnx_path
        self.imgsz = int(imgsz)
        self.backend = 'cv2.dnn'
        self._ort = None
        self._net = None
        try:
            import onnxruntime as ort
            self._ort = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            self._in_name = self._ort.get_inputs()[0].name
            in_shape = self._ort.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0:
                self.imgsz = int(in_shape[2])
            self.backend = 'onnxruntime'
        except Exception:
            self._net = cv2.dnn.readNetFromONNX(onnx_path)
            self.backend = 'cv2.dnn'

    def detect(self, cam_bgr, conf_thresh=0.40, iou_thresh=0.45):
        h, w = cam_bgr.shape[:2]
        sz = self.imgsz
        r = min(float(sz) / h, float(sz) / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (sz - nw) / 2.0, (sz - nh) / 2.0
        resized = cv2.resize(cam_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        lb = cv2.copyMakeBorder(
            resized,
            int(round(dh - 0.1)), int(round(dh + 0.1)),
            int(round(dw - 0.1)), int(round(dw + 0.1)),
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        blob = cv2.dnn.blobFromImage(lb, 1.0 / 255.0, (sz, sz), swapRB=True, crop=False)

        t0 = time.perf_counter()
        if self._ort is not None:
            raw = self._ort.run(None, {self._in_name: blob})[0]
        else:
            self._net.setInput(blob)
            raw = self._net.forward()
        ms = (time.perf_counter() - t0) * 1000.0

        pred = raw[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # (3549, 4+nc)

        scores = pred[:, 4:]
        cids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(cids)), cids]
        keep = confs >= float(conf_thresh)
        if not np.any(keep):
            return [], ms

        boxes = pred[keep, :4]
        confs = confs[keep]
        cids = cids[keep]

        x1 = np.clip((boxes[:, 0] - boxes[:, 2] * 0.5 - dw) / r, 0.0, w)
        y1 = np.clip((boxes[:, 1] - boxes[:, 3] * 0.5 - dh) / r, 0.0, h)
        x2 = np.clip((boxes[:, 0] + boxes[:, 2] * 0.5 - dw) / r, 0.0, w)
        y2 = np.clip((boxes[:, 1] + boxes[:, 3] * 0.5 - dh) / r, 0.0, h)

        xywh_list = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(xywh_list, confs.tolist(), float(conf_thresh), float(iou_thresh))
        dets = []
        if len(idxs) > 0:
            for i in np.array(idxs).ravel():
                cid = int(cids[i])
                bw = float(x2[i] - x1[i])
                bh = float(y2[i] - y1[i])
                dets.append({
                    'class_id': cid,
                    'class_name': SEE_CLASSES[cid] if cid < len(SEE_CLASSES) else str(cid),
                    'conf': round(float(confs[i]), 3),
                    'bbox': [round(float(x1[i]), 1), round(float(y1[i]), 1), round(float(x2[i]), 1), round(float(y2[i]), 1)],
                    'cx': round(float((x1[i] + x2[i]) * 0.5), 1),
                    'cy': round(float((y1[i] + y2[i]) * 0.5), 1),
                    'w': round(bw, 1),
                    'h': round(bh, 1),
                })
        dets.sort(key=lambda d: -d['h'])
        return dets, ms


# =============================================================================
# 2. SMART CITY WORLD & 3D BILLBOARD SIGN CAMERA RENDERER
# =============================================================================

def _make_procedural_sign_sprite(cid, sz=64):
    """Fallback sprite neu khong co dataset_see_clean/images."""
    img = np.full((sz, sz, 3), (225, 225, 225), dtype=np.uint8)
    c = sz // 2
    rad = int(sz * 0.44)
    if cid == 5:
        cv2.circle(img, (c, c), rad, (42, 34, 158), -1)
        cv2.rectangle(img, (int(sz * 0.20), int(sz * 0.43)), (int(sz * 0.80), int(sz * 0.57)), (235, 235, 235), -1)
    else:
        cv2.circle(img, (c, c), rad, (162, 102, 52), -1)
        if cid == 4:
            cv2.arrowedLine(img, (c, int(sz * 0.78)), (c, int(sz * 0.18)), (238, 238, 238), 5, tipLength=0.35)
        elif cid == 2:
            cv2.line(img, (int(sz * 0.58), int(sz * 0.78)), (int(sz * 0.58), int(sz * 0.34)), (238, 238, 238), 5)
            cv2.arrowedLine(img, (int(sz * 0.58), int(sz * 0.34)), (int(sz * 0.22), int(sz * 0.34)), (238, 238, 238), 5, tipLength=0.45)
        elif cid == 3:
            cv2.line(img, (int(sz * 0.42), int(sz * 0.78)), (int(sz * 0.42), int(sz * 0.34)), (238, 238, 238), 5)
            cv2.arrowedLine(img, (int(sz * 0.42), int(sz * 0.34)), (int(sz * 0.78), int(sz * 0.34)), (238, 238, 238), 5, tipLength=0.45)
    yy, xx = np.mgrid[0:sz, 0:sz]
    r = np.hypot((xx - (sz - 1) / 2.0) / (sz * 0.47), (yy - (sz - 1) / 2.0) / (sz * 0.47))
    alpha = np.clip((1.0 - r) * 8.0, 0.0, 1.0).astype(np.float32)
    return img, alpha


class SmartCityWorld(object):
    """Ban do Smart City `Sa_ban_SC.jpg` (1024x576) + renderer camera 3D voi bien bao that."""

    MAP_W = 1024
    MAP_H = 576

    # Be rong lan trung binh tren Sa_ban_SC (1024x576) ~ 104 px <-> 158 px trong BEV 320x240
    SCALE_X = 104.0 / 158.0
    SCALE_Y = 104.0 / 115.0
    CAM_NEAR_OFFSET = 18.0
    HORIZON_Y = 82

    # Diem xuat phat theo dung anh hanh trinh nguoi dung (goc duoi phai, huong len tren)
    START_X = 906.0
    START_Y = 485.0
    START_THETA = -math.pi * 0.5
    FINISH_X = 115.0
    FINISH_Y = 470.0

    def __init__(self, map_path=DEFAULT_MAP, clean_dir=DEFAULT_CLEAN_DIR):
        self.map_path = os.path.abspath(map_path)
        raw_full = cv2.imread(self.map_path)
        if raw_full is None:
            raise IOError('Khong doc duoc anh sa ban Smart City: %s' % self.map_path)
        self.raw_bgr = cv2.resize(raw_full, (self.MAP_W, self.MAP_H), interpolation=cv2.INTER_AREA)
        self.h, self.w = self.raw_bgr.shape[:2]

        b, g, r = self.raw_bgr[:, :, 0], self.raw_bgr[:, :, 1], self.raw_bgr[:, :, 2]
        is_red = (r > 140) & (g < 85) & (b < 85)
        is_green = (g > 110) & (r < 85) & (b < 105)
        is_white = (r > 180) & (g > 180) & (b > 180)
        ry, rx = np.where(is_red)
        in_box = np.zeros((self.h, self.w), dtype=bool)
        in_box[ry.min():ry.max() + 1, rx.min():rx.max() + 1] = True
        is_crosswalk = in_box & is_white
        is_black = in_box & (~is_red) & (~is_green) & (~is_white)

        road_gt = (is_black | is_crosswalk).astype(np.uint8) * 255
        road_gt = cv2.morphologyEx(road_gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        road_gt[is_green | is_red | (~in_box)] = 0
        self.road_gt = road_gt
        self.road_dist = cv2.distanceTransform(self.road_gt, cv2.DIST_L2, 5)
        self.red_gt = (is_red | (~in_box) | is_green).astype(np.uint8) * 255
        self.crosswalk_gt = is_crosswalk.astype(np.uint8) * 255

        # Canvas camera gia lap khop dai mau thuc te JetRacer CSI + LaneRoadOnly-Fast
        rng = np.random.RandomState(42)
        grain = rng.normal(0.0, 2.8, (self.h, self.w, 1)).astype(np.float32)
        canvas = np.full((self.h, self.w, 3), (232.0, 230.0, 226.0), dtype=np.float32)  # tuong trang ngoai
        canvas[in_box & is_green] = (218.0, 224.0, 214.0)  # dao trong sang hon mat duong (giong san Speed Track de Ch0 cat sach dao!)
        canvas[is_black] = (60.0, 62.0, 58.0)              # mat duong den xam xanh
        canvas[is_crosswalk] = (218.0, 220.0, 218.0)       # vach ngua van trang
        canvas[is_red] = (68.0, 76.0, 168.0)               # vien cam-do
        canvas = np.clip(canvas + grain, 0.0, 255.0).astype(np.uint8)
        self.cam_canvas = cv2.GaussianBlur(canvas, (3, 3), 0.4)

        # Nen phong lap phia tren duong chan troi (tuong trang cao + tran phong xam)
        self._bg_top = np.zeros((self.HORIZON_Y, PROC_W, 3), dtype=np.uint8)
        for y in range(0, 42):
            self._bg_top[y, :] = (128, 132, 130)
        for y in range(42, self.HORIZON_Y):
            t = (y - 42) / float(max(1, self.HORIZON_Y - 42))
            v = int(228 - 10 * t)
            self._bg_top[y, :] = (v, v, v - 2)

        # Nap sprite mat bien bao that tu dataset_see_clean/images
        self.sprites = {}
        for cid, (fn, box) in SPRITE_SPECS.items():
            p = os.path.join(clean_dir, fn)
            if os.path.isfile(p):
                im = cv2.imread(p)
                x, y, w, h = box
                crop = cv2.resize(im[y:y + h, x:x + w], (64, 64), interpolation=cv2.INTER_CUBIC)
                yy, xx = np.mgrid[0:64, 0:64]
                rad = np.hypot((xx - 31.5) / 30.0, (yy - 31.5) / 30.0)
                alpha = np.clip((1.0 - rad) * 8.0, 0.0, 1.0).astype(np.float32)
                self.sprites[cid] = (crop, alpha)
            else:
                self.sprites[cid] = _make_procedural_sign_sprite(cid, 64)

        yy, xx = np.mgrid[0:64, 0:64]
        rad = np.hypot((xx - 31.5) / 30.0, (yy - 31.5) / 30.0)
        self.back_sprite = (
            np.full((64, 64, 3), (222, 224, 224), dtype=np.uint8),
            np.clip((1.0 - rad) * 8.0, 0.0, 1.0).astype(np.float32),
        )

        # Checkpoints doc theo dung hanh trinh nguoi dung (de do % hoan thanh)
        self.checkpoints = [
            (906, 350, 'Qua bien Di thang #1'),
            (906, 150, 'Den goc Tren-Phai (Re trai #2)'),
            (720,  88, 'Vao nhanh tren'),
            (507,  88, 'Qua bien Di thang #3'),
            (220,  88, 'Den goc Tren-Trai (Re trai #4)'),
            (100, 180, 'Xuong nhanh trai'),
            (100, 287, 'Thay Cam nguoc chieu #5 -> Re trai vao nhanh giua'),
            (280, 287, 'Di giua (huong toi bien Re phai #6)'),
            (465, 345, 'Re phai #6 xuong truc giua'),
            (465, 465, 'Re phai #7 vao nhanh duoi'),
            (280, 470, 'Nhanh duoi huong ve dich'),
            (130, 470, 'HOAN THANH HANH TRINH!'),
        ]

        self.signs = self.preset_dataset_route()

    @staticmethod
    def preset_dataset_route():
        """Dung 7 vi tri & loai bien bao theo anh hanh trinh nguoi dung da ve."""
        return [
            {'id': 1, 'class_id': 4, 'class_name': 'sign_go_straight', 'x': 954.0, 'y': 315.0, 'facing':  math.pi * 0.5},
            {'id': 2, 'class_id': 2, 'class_name': 'sign_turn_left',   'x': 945.0, 'y':  52.0, 'facing':  math.pi * 0.5},
            {'id': 3, 'class_id': 4, 'class_name': 'sign_go_straight', 'x': 582.0, 'y':  46.0, 'facing':  0.0},
            {'id': 4, 'class_id': 2, 'class_name': 'sign_turn_left',   'x':  60.0, 'y':  54.0, 'facing':  0.0},
            {'id': 5, 'class_id': 5, 'class_name': 'sign_no_entry',    'x':  62.0, 'y': 415.0, 'facing': -math.pi * 0.5},
            {'id': 6, 'class_id': 3, 'class_name': 'sign_turn_right',  'x': 404.0, 'y': 340.0, 'facing':  math.pi},
            {'id': 7, 'class_id': 3, 'class_name': 'sign_turn_right',  'x': 408.0, 'y': 425.0, 'facing': -math.pi * 0.5},
        ]

    @staticmethod
    def preset_outer_loop():
        """Kich ban 2: Chay vong ngoai nguoc chieu kim dong ho (4 bien re trai + 2 di thang)."""
        return [
            {'id': 1, 'class_id': 4, 'class_name': 'sign_go_straight', 'x': 954.0, 'y': 315.0, 'facing':  math.pi * 0.5},
            {'id': 2, 'class_id': 2, 'class_name': 'sign_turn_left',   'x': 945.0, 'y':  52.0, 'facing':  math.pi * 0.5},
            {'id': 3, 'class_id': 4, 'class_name': 'sign_go_straight', 'x': 582.0, 'y':  46.0, 'facing':  0.0},
            {'id': 4, 'class_id': 2, 'class_name': 'sign_turn_left',   'x':  60.0, 'y':  54.0, 'facing':  0.0},
            {'id': 5, 'class_id': 4, 'class_name': 'sign_go_straight', 'x':  56.0, 'y': 330.0, 'facing': -math.pi * 0.5},
            {'id': 6, 'class_id': 2, 'class_name': 'sign_turn_left',   'x':  60.0, 'y': 506.0, 'facing': -math.pi * 0.5},
            {'id': 7, 'class_id': 4, 'class_name': 'sign_go_straight', 'x': 580.0, 'y': 508.0, 'facing':  math.pi},
            {'id': 8, 'class_id': 2, 'class_name': 'sign_turn_left',   'x': 948.0, 'y': 505.0, 'facing':  math.pi},
        ]

    def set_signs(self, sign_list):
        cleaned = []
        for idx, s in enumerate(sign_list or []):
            cid = int(s.get('class_id', 4))
            if cid not in (2, 3, 4, 5):
                cid = 4
            cleaned.append({
                'id': int(s.get('id', idx + 1)),
                'class_id': cid,
                'class_name': SEE_CLASSES[cid],
                'x': round(float(s.get('x', 500.0)), 1),
                'y': round(float(s.get('y', 280.0)), 1),
                'facing': round(float(s.get('facing', 0.0)), 4),
            })
        self.signs = cleaned

    def _bev_to_map_matrix(self, car_x, car_y, car_theta, cam_near_offset=None):
        near = self.CAM_NEAR_OFFSET if cam_near_offset is None else float(cam_near_offset)
        c, s = math.cos(car_theta), math.sin(car_theta)
        sx, sy = self.SCALE_X, self.SCALE_Y
        return np.array([
            [-s * sx, -c * sy, car_x + c * (PROC_H * sy + near) + s * (PROC_W * 0.5 * sx)],
            [ c * sx, -s * sy, car_y + s * (PROC_H * sy + near) - c * (PROC_W * 0.5 * sx)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def render_camera(self, car_x, car_y, car_theta, cam_near_offset=None, glare=0.0, shadow=0.0):
        """Render frame camera 320x240 + 3D bien bao that + GT road mask + FOV/BEV poly."""
        A_bev2map = self._bev_to_map_matrix(car_x, car_y, car_theta, cam_near_offset)
        H_cam2map = A_bev2map.dot(M_BEV_STD)
        H_map2cam = np.linalg.inv(H_cam2map)

        cam = cv2.warpPerspective(
            self.cam_canvas, H_cam2map, (PROC_W, PROC_H),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 230, 226),
        )
        gt_cam = cv2.warpPerspective(
            self.road_gt, H_cam2map, (PROC_W, PROC_H),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        cam[:self.HORIZON_Y, :] = self._bg_top
        gt_cam[:self.HORIZON_Y, :] = 0

        # Chieu 3D cac bien bao tu xa -> gan (painter's algorithm)
        c, s = math.cos(car_theta), math.sin(car_theta)
        vis_signs = []
        for sg in self.signs:
            dx = sg['x'] - car_x
            dy = sg['y'] - car_y
            fwd = dx * c + dy * s
            if fwd < 16.0 or fwd > 560.0:
                continue
            p = H_map2cam.dot(np.array([sg['x'], sg['y'], 1.0]))
            if abs(p[2]) < 1e-6:
                continue
            ux, uy = float(p[0] / p[2]), float(p[1] / p[2])
            if ux < -45.0 or ux > PROC_W + 45.0:
                continue
            vis_signs.append((fwd, ux, uy, sg))

        vis_signs.sort(key=lambda t: -t[0])
        for fwd, ux, uy, sg in vis_signs:
            face_h = int(round(3900.0 / max(fwd, 36.0)))
            if face_h < 6 or face_h > 92:
                continue
            to_car_x, to_car_y = car_x - sg['x'], car_y - sg['y']
            nrm = max(1e-6, math.hypot(to_car_x, to_car_y))
            dot = (to_car_x / nrm) * math.cos(sg['facing']) + (to_car_y / nrm) * math.sin(sg['facing'])

            base_w = face_h / 1.38
            vis_w = max(3, int(round(base_w * max(0.18, abs(dot)))))
            base_y = int(round(min(PROC_H - 1, max(self.HORIZON_Y + 2, uy))))
            pole_h = max(3, int(round(face_h * 0.44)))
            pad_w = max(4, int(round(face_h * 0.48)))
            pad_h = max(2, int(round(face_h * 0.12)))

            # De xop trang + que go
            cv2.rectangle(cam, (int(ux - pad_w / 2), base_y - pad_h // 2),
                          (int(ux + pad_w / 2), base_y + pad_h // 2 + 1), (228, 230, 228), -1)
            sw = max(1, int(round(face_h * 0.09)))
            cv2.rectangle(cam, (int(ux - sw / 2), base_y - pole_h), (int(ux + sw / 2), base_y), (145, 178, 198), -1)

            sp_bgr, sp_a = self.sprites[sg['class_id']] if dot >= 0.22 else self.back_sprite
            sp_r = cv2.resize(sp_bgr, (vis_w, face_h), interpolation=cv2.INTER_AREA)
            al_r = cv2.resize(sp_a, (vis_w, face_h), interpolation=cv2.INTER_AREA)[:, :, None]

            fx1, fy1 = int(round(ux - vis_w / 2.0)), int(round(base_y - pole_h - face_h))
            fx2, fy2 = fx1 + vis_w, fy1 + face_h
            cx1, cy1 = max(0, fx1), max(0, fy1)
            cx2, cy2 = min(PROC_W, fx2), min(PROC_H, fy2)
            if cx2 > cx1 and cy2 > cy1:
                sx1, sy1 = cx1 - fx1, cy1 - fy1
                sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
                roi = cam[cy1:cy2, cx1:cx2].astype(np.float32)
                fg = sp_r[sy1:sy2, sx1:sx2].astype(np.float32)
                a = al_r[sy1:sy2, sx1:sx2]
                cam[cy1:cy2, cx1:cx2] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)

        # Gia lap bong do / choi den tran (stress-test ca 2 model)
        if shadow > 0.01 or glare > 0.01:
            f = cam.astype(np.float32)
            if shadow > 0.01:
                xs = np.linspace(0.0, 1.0, PROC_W, dtype=np.float32)[None, :, None]
                grad = (1.0 - 0.50 * float(shadow)) + (0.50 * float(shadow)) * xs
                f *= grad
            if glare > 0.01:
                yy, xx = np.mgrid[0:PROC_H, 0:PROC_W].astype(np.float32)
                blob = np.exp(-(((xx - PROC_W * 0.55) / 48.0) ** 2 + ((yy - PROC_H * 0.58) / 30.0) ** 2))
                f += blob[:, :, None] * (110.0 * float(glare))
            cam = np.clip(f, 0.0, 255.0).astype(np.uint8)

        cam_roi_pts = np.float32([
            [0.0, PROC_H - 1.0], [PROC_W - 1.0, PROC_H - 1.0],
            [PROC_W - 1.0, PROC_H * 0.44], [0.0, PROC_H * 0.44],
        ]).reshape(-1, 1, 2)
        fov_poly = cv2.perspectiveTransform(cam_roi_pts, H_cam2map).reshape(-1, 2)

        bev_pts = np.float32([[p[0] * PROC_W, p[1] * PROC_H] for p in WARP_SRC]).reshape(-1, 1, 2)
        bev_poly = cv2.perspectiveTransform(bev_pts, H_cam2map).reshape(-1, 2)
        return cam, gt_cam, fov_poly, bev_poly, A_bev2map

    def check_car_footprint(self, car_x, car_y, car_theta, car_len, car_wid):
        c, s = math.cos(car_theta), math.sin(car_theta)
        hl, hw = car_len * 0.5, car_wid * 0.5
        corners = []
        min_clear = 999.0
        on_road_all = True
        in_red_any = False
        for dx, dy in ((hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)):
            px = car_x + c * dx - s * dy
            py = car_y + s * dx + c * dy
            corners.append([round(px, 1), round(py, 1)])
            ix, iy = int(round(px)), int(round(py))
            if ix < 0 or ix >= self.w or iy < 0 or iy >= self.h:
                on_road_all = False
                in_red_any = True
                min_clear = min(min_clear, -10.0)
            else:
                d = float(self.road_dist[iy, ix])
                if d <= 0.5:
                    on_road_all = False
                if self.red_gt[iy, ix] > 0:
                    in_red_any = True
                min_clear = min(min_clear, d)
        return {
            'corners': corners,
            'on_road_all': bool(on_road_all),
            'in_red_any': bool(in_red_any),
            'min_clearance_px': round(min_clear, 1),
        }


# =============================================================================
# 3. DUAL-MODEL FUSION CONTROLLER (MODEL 1 LANE BEV + MODEL 2 YOLO SEE FSM)
# =============================================================================

class SmartCityDualController(object):
    """Hop nhat Model 1 (LaneNetTiny BEV) + Model 2 (YOLO SEE) de lai Smart City khong hardcode."""

    def __init__(self):
        self._seg_to_proc = np.array([
            [PROC_W / float(SEG_W), 0.0, 0.0],
            [0.0, (PROC_H - ROI_Y0) / float(SEG_H), float(ROI_Y0)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.M_seg = M_BEV_STD.dot(self._seg_to_proc)
        valid = cv2.warpPerspective(
            np.ones((SEG_H, SEG_W), np.uint8), self.M_seg,
            (PROC_W, PROC_H), flags=cv2.INTER_NEAREST,
        )
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.bev_visible = cv2.erode(valid, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        self.reset()

    def reset(self):
        self._prev_steer = 0.0
        self._throttle = 0.0
        self.fsm_state = 'LANE_FOLLOW'      # LANE_FOLLOW | TURN_LEFT | TURN_RIGHT
        self.latched_sign = None            # sign_go_straight | sign_turn_left | sign_turn_right | sign_no_entry
        self.latched_max_h = 0.0
        self.latched_missing_t = 0.0
        self.latched_miss_dist_px = 0.0
        self.latched_seen_t = 0.0
        self.turn_yaw_rad = 0.0
        self.turn_elapsed_s = 0.0
        self.turn_dir = 0                   # -1 = LEFT, +1 = RIGHT
        self.turn_cooldown_s = 0.0
        self.sign_votes = deque(maxlen=6)
        self.event_log = []
        self.signs_obeyed = []
        self.debug_road_bev = None
        self.debug_bev_pts = []
        self.debug_target = None
        self.debug_open = {'left': 0.0, 'fwd': 0.0, 'right': 0.0}

    def _log(self, sim_t, msg):
        self.event_log.append({'t': round(sim_t, 2), 'msg': msg})
        if len(self.event_log) > 40:
            self.event_log = self.event_log[-40:]

    def _extract_ego_road(self, road_bev):
        # Lap khe vach ngua van trang trong BEV
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(road_bev, cv2.MORPH_CLOSE, k_close)
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        if n_cc <= 1:
            return None
        half = PROC_W // 2
        near = lbl[PROC_H - 40:PROC_H, half - 44:half + 44].ravel()
        near = near[near > 0]
        if len(near) >= 40:
            cid = int(np.bincount(near).argmax())
        else:
            wide = lbl[PROC_H - 72:PROC_H, :]
            cnt = np.bincount(wide.ravel())
            cnt[0] = 0
            if cnt.max() < 80:
                return None
            cid = int(cnt.argmax())
        ego = (lbl == cid).astype(np.uint8)
        cnts = cv2.findContours(ego, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if cnts:
            cv2.drawContours(ego, cnts, -1, 1, cv2.FILLED)
        return ego

    def _measure_bev_openings(self, ego_road):
        """Do do mo cua duong phia TRUOC, ben TRAI va ben PHAI tu mask Model 1 BEV."""
        if ego_road is None:
            return {'left': 0.0, 'fwd': 0.0, 'right': 0.0, 'fwd_depth': 0.0}
        half = PROC_W // 2
        # Chieu sau duong trong phia truoc xe (cot giua)
        col_mid = ego_road[:, half - 18:half + 18].mean(axis=1) > 0.45
        fwd_depth = 0.0
        for y in range(PROC_H - 1, -1, -1):
            if col_mid[y]:
                fwd_depth = float(PROC_H - y)
            elif fwd_depth > 15.0:
                break
        # Ty le mo canh TRAI / PHAI o vung trung - gan (y in [60..215])
        band_l = ego_road[60:215, 10:98]
        vis_l = self.bev_visible[60:215, 10:98]
        band_r = ego_road[60:215, PROC_W - 98:PROC_W - 10]
        vis_r = self.bev_visible[60:215, PROC_W - 98:PROC_W - 10]
        band_f = ego_road[15:115, half - 45:half + 45]
        vis_f = self.bev_visible[15:115, half - 45:half + 45]

        left_open = float(np.sum(band_l & vis_l)) / max(1.0, float(np.sum(vis_l)))
        right_open = float(np.sum(band_r & vis_r)) / max(1.0, float(np.sum(vis_r)))
        fwd_open = float(np.sum(band_f & vis_f)) / max(1.0, float(np.sum(vis_f)))
        return {'left': left_open, 'fwd': fwd_open, 'right': right_open, 'fwd_depth': fwd_depth}

    def _trace_lane_path(self, ego_road, half_lane_px=80.0, force_straight=False, bias_dir=0):
        """Truc giua do dai cung tu BEV Model 1, co ho tro giu thang qua nga tu hoac lech nhanh re."""
        work = ego_road.copy()
        if force_straight:
            # Cat bo nhanh re ngang hai ben de Pure Pursuit di thang muot qua nga ba / nga tu!
            margin_x = int(max(55, PROC_W * 0.5 - half_lane_px * 1.08))
            work[:, :margin_x] = 0
            work[:, PROC_W - margin_x:] = 0

        outside = self.bev_visible & (work == 0)
        if np.count_nonzero(outside) < 20:
            return [(PROC_W * 0.5, float(PROC_H - 4 - k * 10)) for k in range(18)], None

        dist = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 5)
        dist_in = np.where(work > 0, dist, -1.0)
        half = PROC_W * 0.5
        y_start = PROC_H - 12
        row_xs = np.flatnonzero(work[y_start, :] > 0)
        if len(row_xs) == 0:
            ys_all, xs_all = np.nonzero(work)
            if len(ys_all) == 0:
                return [], dist
            idx = int(np.argmin((xs_all - half) ** 2 + (ys_all - PROC_H) ** 2))
            cur_x, cur_y = float(xs_all[idx]), float(ys_all[idx])
        else:
            vals = dist_in[y_start, row_xs]
            if vals.max() > half_lane_px + 6.0:
                score = np.abs(vals - half_lane_px) + 0.20 * np.abs(row_xs - half)
                cur_x = float(row_xs[int(np.argmin(score))])
            else:
                cur_x = float(row_xs[int(np.argmax(vals))])
            cur_y = float(y_start)

        path = [(cur_x, cur_y)]
        heading = -math.pi * 0.5
        ds = 10.0
        rel_angles = np.linspace(-1.30, 1.30, 27)
        for _ in range(22):
            best_sc, best_pt, best_ang = -1e9, None, heading
            for da in rel_angles:
                ang = heading + da
                nx = cur_x + ds * math.cos(ang)
                ny = cur_y + ds * math.sin(ang)
                ix, iy = int(round(nx)), int(round(ny))
                if ix < 4 or ix >= PROC_W - 4 or iy < 4 or iy >= PROC_H - 4:
                    continue
                if work[iy, ix] == 0:
                    continue
                d_wall = float(dist[iy, ix])
                c_sc = d_wall if d_wall <= half_lane_px else (half_lane_px - 0.85 * (d_wall - half_lane_px))
                bias_bonus = 18.0 * bias_dir * math.cos(ang) if bias_dir != 0 else 0.0
                center_pen = 0.08 * abs(nx - half) if force_straight else 0.0
                sc = c_sc + bias_bonus - 14.0 * (da * da) - center_pen - (35.0 if ny > cur_y + 2.0 else 0.0)
                if sc > best_sc:
                    best_sc, best_pt, best_ang = sc, (nx, ny), ang
            if best_pt is None:
                break
            heading = 0.35 * heading + 0.65 * best_ang
            cur_x, cur_y = best_pt
            path.append((cur_x, cur_y))
            if cur_y <= 16.0:
                break
        return path, dist

    def _update_sign_fsm(self, yolo_dets, openings, dt, sim_t, params, ran_yolo):
        """Cap nhat bo loc thoi gian (Temporal Voting) & quyet dinh re/di thang theo bien bao."""
        if self.turn_cooldown_s > 0.0:
            self.turn_cooldown_s = max(0.0, self.turn_cooldown_s - dt)

        latch_h = float(params.get('sign_latch_h', 17.0))
        exec_h = float(params.get('sign_exec_h', 30.0))

        # Chon bien gan nhat (cao nhat) trong cac bien dat nguong kich thuoc
        primary = None
        if yolo_dets:
            big = [d for d in yolo_dets if d['h'] >= latch_h]
            if big:
                primary = max(big, key=lambda d: d['h'])

        if ran_yolo:
            self.sign_votes.append(primary['class_name'] if primary else None)

        # Kiem tra xem bien dang latch con xuat hien o frame nay khong
        latched_now = None
        if self.latched_sign is not None and yolo_dets:
            same = [d for d in yolo_dets if d['class_name'] == self.latched_sign]
            if same:
                latched_now = max(same, key=lambda d: d['h'])

        if self.fsm_state in ('TURN_LEFT', 'TURN_RIGHT'):
            # Khi da xoay > 50 deg huong vao nhanh moi: cho phep Model 2 pre-latch bien bao sat phia truoc (vd bien #7 sau cua #6)
            if self.turn_yaw_rad >= math.radians(50.0):
                if self.latched_sign is None:
                    cnt = Counter(v for v in self.sign_votes if v is not None)
                    if cnt:
                        winner, hits = cnt.most_common(1)[0]
                        if hits >= 2:
                            self.latched_sign = winner
                            self.latched_max_h = primary['h'] if (primary and primary['class_name'] == winner) else latch_h
                            self.latched_missing_t = 0.0
                            self.latched_miss_dist_px = 0.0
                            self.latched_seen_t = 0.0
                            self._log(sim_t, 'Pre-latch sau cua: %s (h=%.0fpx)' % (winner, self.latched_max_h))
                else:
                    v_est = max(12.0, abs(self._throttle) * float(params.get('speed_px_per_s', 260.0)))
                    if latched_now is not None:
                        self.latched_max_h = max(self.latched_max_h, latched_now['h'])
                        self.latched_missing_t = 0.0
                        self.latched_miss_dist_px = 0.0
                    else:
                        self.latched_missing_t += dt
                        self.latched_miss_dist_px += v_est * dt
            return

        if self.fsm_state == 'LANE_FOLLOW':
            # 1. Nhan & khoa bien bao moi (vote >= 2 trong 6 lan chay YOLO gan nhat)
            if self.turn_cooldown_s <= 0.0:
                cnt = Counter(v for v in self.sign_votes if v is not None)
                if cnt:
                    winner, hits = cnt.most_common(1)[0]
                    if hits >= 2 and winner != self.latched_sign:
                        # Uu tien bien gan hon (neu dang giu go_straight nhung den gan turn_left thi ghi de)
                        can_override = (
                            self.latched_sign is None
                            or (self.latched_sign == 'sign_go_straight' and latched_now is None)
                            or (primary is not None and primary['class_name'] == winner and primary['h'] >= self.latched_max_h * 0.9)
                        )
                        if can_override:
                            if self.latched_sign == 'sign_go_straight' and self.latched_max_h >= exec_h * 0.80 and self.latched_missing_t >= 0.15:
                                self.signs_obeyed.append({'t': round(sim_t, 2), 'sign': 'sign_go_straight', 'action': 'GO_STRAIGHT'})
                                self._log(sim_t, 'Hoan thanh di thang qua bien sign_go_straight')
                            self.latched_sign = winner
                            self.latched_max_h = primary['h'] if (primary and primary['class_name'] == winner) else latch_h
                            self.latched_missing_t = 0.0
                            self.latched_miss_dist_px = 0.0
                            self.latched_seen_t = 0.0
                            self._log(sim_t, 'Khoa bien: %s (h=%.0fpx)' % (winner, self.latched_max_h))

            # 2. Theo doi bien dang khoa & kich hoat hanh vi tai giao lo
            if self.latched_sign is not None:
                self.latched_seen_t += dt
                v_est = max(12.0, abs(self._throttle) * float(params.get('speed_px_per_s', 260.0)))
                if latched_now is not None:
                    self.latched_max_h = max(self.latched_max_h, latched_now['h'])
                    self.latched_missing_t = 0.0
                    self.latched_miss_dist_px = 0.0
                else:
                    self.latched_missing_t += dt
                    self.latched_miss_dist_px += v_est * dt

                ls = self.latched_sign
                if ls == 'sign_go_straight':
                    # Giu thang cho toi khi di qua bien ~0.55s sau khi bien thoat khoi khung hinh
                    if self.latched_max_h >= exec_h * 0.80 and self.latched_missing_t >= 0.55:
                        self.signs_obeyed.append({'t': round(sim_t, 2), 'sign': ls, 'action': 'GO_STRAIGHT'})
                        self._log(sim_t, 'Hoan thanh di thang qua bien sign_go_straight')
                        self.latched_sign = None
                        self.sign_votes.clear()
                    elif self.latched_missing_t >= 1.6:
                        self.latched_sign = None

                elif ls == 'sign_turn_left':
                    # Re trai khi den gan bien VA (tuong phia truoc gan hoac nhanh trai mo rong hoac bien vua troi khoi khung)
                    close_enough = self.latched_max_h >= exec_h
                    wall_ahead = openings['fwd_depth'] < 150.0 and openings['left'] > 0.28
                    passed_sign = close_enough and (self.latched_missing_t >= 0.08 or (latched_now and latched_now['h'] >= exec_h * 1.25))
                    if (close_enough and wall_ahead) or passed_sign or (self.latched_max_h >= 24.0 and openings['fwd_depth'] < 125.0):
                        self._start_turn(-1, ls, sim_t)

                elif ls == 'sign_turn_right':
                    # Odometry doc lap toc do sau khi bien re phai thoat khoi mep phai camera:
                    # - Neu phia truoc la tuong chan (nga 3 cuoi truc giua): tien them ~40px khi fwd_depth < 110 -> cua gon vao nhanh duoi
                    # - Neu phia truoc la quang truong rong (dau truc giua): tien them ~60px de mui & truc sau qua han goc dao xanh!
                    wall_turn = (self.latched_max_h >= 24.0) and (self.latched_miss_dist_px >= 38.0) and (openings['fwd_depth'] < 110.0)
                    corner_turn = (self.latched_max_h >= max(exec_h, 30.0)) and (self.latched_miss_dist_px >= 48.0)
                    if wall_turn or corner_turn:
                        self._start_turn(+1, ls, sim_t)

                elif ls == 'sign_no_entry':
                    # Cam di nguoc chieu phia truoc -> re som ngay khi nhanh ngang mo tren BEV de tranh cat dao!
                    if self.latched_max_h >= 16.0:
                        if openings['left'] > 0.22 and openings['left'] > openings['right'] + 0.08:
                            self._start_turn(-1, ls, sim_t, reason='NO_ENTRY -> nhanh TRAI mo (BEV)')
                        elif openings['right'] > 0.22 and openings['right'] > openings['left'] + 0.08:
                            self._start_turn(+1, ls, sim_t, reason='NO_ENTRY -> nhanh PHAI mo (BEV)')
                        elif self.latched_max_h >= exec_h * 1.10:
                            d = -1 if openings['left'] >= openings['right'] else +1
                            self._start_turn(d, ls, sim_t, reason='NO_ENTRY -> tranh duong cam')

    def _start_turn(self, turn_dir, sign_name, sim_t, reason=None):
        self.fsm_state = 'TURN_LEFT' if turn_dir < 0 else 'TURN_RIGHT'
        self.turn_dir = turn_dir
        self.turn_yaw_rad = 0.0
        self.turn_elapsed_s = 0.0
        act = 'TURN_LEFT' if turn_dir < 0 else 'TURN_RIGHT'
        self.signs_obeyed.append({'t': round(sim_t, 2), 'sign': sign_name, 'action': act})
        self._log(sim_t, reason or ('Thuc thi %s theo %s' % (act, sign_name)))
        self.latched_sign = None
        self.latched_max_h = 0.0
        self.sign_votes.clear()

    def step(self, road_logits, yolo_dets, dt, sim_t, yaw_delta, params, ran_yolo=True):
        road_bev = cv2.warpPerspective(
            (road_logits > 0.0).astype(np.uint8), self.M_seg,
            (PROC_W, PROC_H), flags=cv2.INTER_NEAREST,
        )
        ego_road = self._extract_ego_road(road_bev)
        self.debug_road_bev = ego_road
        openings = self._measure_bev_openings(ego_road)
        self.debug_open = openings

        v_straight = float(params.get('v_straight', 0.30))
        v_corner = float(params.get('v_corner', 0.14))
        steer_lim = float(params.get('servo_limit', 1.00))
        ld_px = float(params.get('pp_lookahead_px', 78.0))
        pp_gain = float(params.get('pp_gain', 1.15))
        half_lane_px = float(params.get('half_lane_px', 80.0))
        wheel_rad = math.radians(float(params.get('wheel_deg_at_limit', 36.0)))

        # Cap nhat FSM bien bao (Model 2 + BEV openings Model 1)
        self._update_sign_fsm(yolo_dets, openings, dt, sim_t, params, ran_yolo)

        # ---- TRANG THAI DANG RE 90 DO TAI GIAO LO / GOC CUA ----
        if self.fsm_state in ('TURN_LEFT', 'TURN_RIGHT'):
            self.turn_elapsed_s += dt
            self.turn_yaw_rad += abs(float(yaw_delta))
            target_yaw = math.radians(float(params.get('turn_target_deg', 82.0)))

            # Ket thuc re khi da xoay du ~88 deg (hoac >=80 deg va duong thang truoc mat da ro)
            aligned_ahead = (self.turn_yaw_rad >= math.radians(80.0) and openings['fwd_depth'] >= 175.0 and openings['fwd'] >= 0.62)
            if self.turn_yaw_rad >= target_yaw or aligned_ahead or self.turn_elapsed_s >= 3.2:
                self._log(sim_t, 'Hoan tat %s (%.0f deg) -> quay lai bam lan' % (self.fsm_state, math.degrees(self.turn_yaw_rad)))
                self.fsm_state = 'LANE_FOLLOW'
                self.turn_dir = 0
                self.turn_cooldown_s = 0.0 if self.latched_sign is not None else 0.15
                if self.latched_sign is None:
                    self.sign_votes.clear()
            else:
                # Lenh re Ackermann gon ban kinh (~60px) de om gon cua 90 do khong cham dao trong
                rem = max(0.0, 1.0 - self.turn_yaw_rad / max(0.2, target_yaw))
                turn_mag = float(params.get('turn_steer_mag', 0.94)) * (0.78 + 0.22 * min(1.0, rem * 2.5))
                steer = float(np.clip(self.turn_dir * turn_mag, -steer_lim, steer_lim))
                steer = 0.78 * steer + 0.22 * self._prev_steer
                self._prev_steer = steer
                target_v = max(0.11, v_corner * 1.12)
                self._throttle += max(-3.0 * dt, min(1.4 * dt, target_v - self._throttle))
                self.debug_bev_pts = []
                self.debug_target = None
                return {
                    'found': ego_road is not None,
                    'cte': 0.0, 'lookahead': float(self.turn_dir * 0.6), 'curvature': float(self.turn_dir * 0.7),
                    'steer': steer, 'throttle': self._throttle,
                    'mode': self.fsm_state, 'latched_sign': self.latched_sign,
                    'turn_deg': round(math.degrees(self.turn_yaw_rad), 1),
                }

        # ---- TRANG THAI BAM LAN BINH THUONG (MODEL 1 PURE PURSUIT + INTERSECTION GUARD) ----
        if ego_road is None:
            steer = float(np.clip(self._prev_steer * 0.85, -steer_lim, steer_lim))
            self._throttle = max(0.10, self._throttle - 3.0 * dt)
            self.debug_bev_pts = []
            self.debug_target = None
            return {
                'found': False, 'cte': 0.0, 'lookahead': 0.0, 'curvature': 0.0,
                'steer': steer, 'throttle': self._throttle,
                'mode': 'MAT_DUONG', 'latched_sign': self.latched_sign, 'turn_deg': 0.0,
            }

        # Khi dang di qua nga tu/nga ba (openings.left hoac right rong) ma KHONG co lenh re -> ep giu thang!
        at_junction = (openings['left'] > 0.38 or openings['right'] > 0.38) and openings['fwd_depth'] > 130.0
        force_straight = (self.latched_sign in ('sign_go_straight', 'sign_turn_right', 'sign_no_entry')) or at_junction
        path, dist = self._trace_lane_path(ego_road, half_lane_px=half_lane_px, force_straight=force_straight)
        self.debug_bev_pts = path

        if len(path) < 2:
            ys, xs = np.nonzero(ego_road)
            cx = float(np.median(xs))
            cte = float(np.clip((cx - PROC_W * 0.5) / (PROC_W * 0.5), -1.0, 1.0))
            steer = float(np.clip(cte * 1.1, -steer_lim, steer_lim))
            self._prev_steer = steer
            self._throttle = v_corner
            self.debug_target = (cx, float(np.median(ys)))
            return {
                'found': True, 'cte': cte, 'lookahead': cte, 'curvature': 0.0,
                'steer': steer, 'throttle': self._throttle,
                'mode': 'LANE_FOLLOW', 'latched_sign': self.latched_sign, 'turn_deg': 0.0,
            }

        pts = np.array(path, dtype=np.float64)
        seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
        total_s = float(cum_s[-1])

        far_idx = min(len(pts) - 1, int(np.searchsorted(cum_s, min(total_s, max(ld_px * 1.5, 140.0)))))
        far_angle = math.atan2(pts[far_idx, 0] - PROC_W * 0.5, max(12.0, (PROC_H + 18.0) - pts[far_idx, 1]))
        curv_proxy = float(np.clip(far_angle / 0.85, -1.0, 1.0))

        eff_ld = max(48.0, min(total_s, ld_px * (1.0 - 0.25 * min(1.0, abs(curv_proxy)))))
        t_idx = min(len(pts) - 1, int(np.searchsorted(cum_s, eff_ld)))
        tx, ty = float(pts[t_idx, 0]), float(pts[t_idx, 1])
        self.debug_target = (tx, ty)

        cam_off_bev = SmartCityWorld.CAM_NEAR_OFFSET / SmartCityWorld.SCALE_Y
        dx_m = (tx - PROC_W * 0.5) * SmartCityWorld.SCALE_X
        dy_m = ((PROC_H + cam_off_bev) - ty) * SmartCityWorld.SCALE_Y
        dist_m = max(12.0, math.hypot(dx_m, dy_m))
        alpha = math.atan2(dx_m, dy_m)
        wb_m = float(params.get('car_length', 76.0)) * 0.62
        delta = math.atan2(2.0 * wb_m * math.sin(alpha), dist_m) * pp_gain

        # Dem an toan mep tuong hai ben
        if dist is not None:
            outside = self.bev_visible & (ego_road == 0)
            left_out = outside[PROC_H - 42:PROC_H - 6, :PROC_W // 2]
            right_out = outside[PROC_H - 42:PROC_H - 6, PROC_W // 2:]
            has_l, has_r = left_out.any(axis=1), right_out.any(axis=1)
            d_l = float(np.median(left_out[has_l, ::-1].argmax(axis=1) + 1)) if has_l.any() else 999.0
            d_r = float(np.median(right_out[has_r].argmax(axis=1) + 1)) if has_r.any() else 999.0
            margin = 52.0
            if d_r < margin and d_r + 6.0 < d_l:
                delta -= 0.42 * ((margin - d_r) / margin) * wheel_rad
            elif d_l < margin and d_l + 6.0 < d_r:
                delta += 0.42 * ((margin - d_l) / margin) * wheel_rad

        u_norm = float(np.clip(delta / max(0.15, wheel_rad), -1.0, 1.0))
        steer = float(np.clip(u_norm * steer_lim, -steer_lim, steer_lim))
        steer = 0.72 * steer + 0.28 * self._prev_steer
        self._prev_steer = steer

        # Giam toc chu dong khi sap vao cua hoac da khoa bien re/cam di nguoc chieu
        approaching_action = self.latched_sign in ('sign_turn_left', 'sign_turn_right', 'sign_no_entry')
        corner_intensity = max(abs(curv_proxy), abs(u_norm), 0.65 if approaching_action else 0.0)
        target_v = v_straight - (v_straight - v_corner) * min(1.0, corner_intensity * 1.25)
        target_v = max(v_corner, min(v_straight, target_v))
        rate = 1.4 if target_v > self._throttle else 3.0
        self._throttle += max(-rate * dt, min(rate * dt, target_v - self._throttle))

        cte = float(np.clip((pts[0, 0] - PROC_W * 0.5) / (PROC_W * 0.5), -1.0, 1.0))
        look = float(np.clip((tx - PROC_W * 0.5) / (PROC_W * 0.5), -1.0, 1.0))
        mode = 'STRAIGHT_LOCK' if self.latched_sign == 'sign_go_straight' else (
            'ARM_' + self.latched_sign.replace('sign_', '').upper() if self.latched_sign else 'LANE_FOLLOW'
        )
        return {
            'found': True, 'cte': cte, 'lookahead': look, 'curvature': curv_proxy,
            'steer': steer, 'throttle': self._throttle,
            'mode': mode, 'latched_sign': self.latched_sign, 'turn_deg': 0.0,
        }


# =============================================================================
# 4. SIMULATOR SESSION (ACKERMANN + DUAL REAL ONNX + 2x2 LIVE PANEL)
# =============================================================================

class SmartCitySimSession(object):
    def __init__(self, map_path=DEFAULT_MAP, lane_dir=DEFAULT_LANE_DIR, see_dir=DEFAULT_SEE_DIR):
        self.lock = threading.Lock()
        self.world = SmartCityWorld(map_path)
        self.lane_dir = os.path.abspath(lane_dir)
        self.see_dir = os.path.abspath(see_dir)

        self.lane_models = self._scan_onnx(self.lane_dir, prefer=('lane_road_only_fast.onnx', 'lane_road_only_resse.onnx', 'lane_option_b_fast.onnx'), prefix='lane_')
        self.see_models = self._scan_onnx(self.see_dir, prefer=('yolov5nu_see_416_opset12.onnx', 'yolov8n_see_416_opset12.onnx', 'yolo11n_see_416_opset12.onnx'))
        if not self.lane_models:
            raise RuntimeError('Khong tim thay model Lane ONNX trong %s' % self.lane_dir)
        if not self.see_models:
            raise RuntimeError('Khong tim thay model SEE YOLO ONNX trong %s' % self.see_dir)

        self.lane_model_name = self.lane_models[0]['name']
        self.see_model_name = self.see_models[0]['name']
        self._lane_cache = {}
        self._see_cache = {}
        self.scenario_name = 'dataset_route'

        self.params = {
            'v_straight': 0.30,
            'v_corner': 0.14,
            'servo_limit': 1.00,
            'car_length': 74.0,
            'car_width': 26.0,
            'wheel_deg_at_limit': 38.0,
            'speed_px_per_s': 260.0,
            'pp_lookahead_px': 78.0,
            'pp_gain': 1.15,
            'half_lane_px': 80.0,
            'yolo_stride': 3,           # Chay YOLO moi 3 frame (30Hz Lane + 10Hz YOLO giong Jetson Nano!)
            'yolo_conf': 0.42,
            'sign_latch_h': 16.0,
            'sign_exec_h': 32.0,
            'turn_target_deg': 88.0,
            'turn_steer_mag': 0.94,
            'glare': 0.0,
            'shadow': 0.0,
        }

        self.ctrl = SmartCityDualController()
        self.reset_car()

    def _scan_onnx(self, directory, prefer=(), prefix=''):
        items = []
        if os.path.isdir(directory):
            for fn in sorted(os.listdir(directory)):
                if fn.endswith('.onnx') and (not prefix or fn.startswith(prefix)):
                    p = os.path.join(directory, fn)
                    items.append({
                        'name': fn,
                        'path': p,
                        'size_mb': round(os.path.getsize(p) / (1024.0 * 1024.0), 2),
                    })
        pref_map = {n: i for i, n in enumerate(prefer)}
        items.sort(key=lambda x: (pref_map.get(x['name'], 999), x['name']))
        return items

    def _get_lane_runner(self):
        if self.lane_model_name not in self._lane_cache:
            p = next(m['path'] for m in self.lane_models if m['name'] == self.lane_model_name)
            self._lane_cache[self.lane_model_name] = LaneOnnxRunner(p)
        return self._lane_cache[self.lane_model_name]

    def _get_see_runner(self):
        if self.see_model_name not in self._see_cache:
            p = next(m['path'] for m in self.see_models if m['name'] == self.see_model_name)
            self._see_cache[self.see_model_name] = SeeYoloOnnxRunner(p)
        return self._see_cache[self.see_model_name]

    def reset_car(self, x=None, y=None, theta=None):
        self.car_x = SmartCityWorld.START_X if x is None else float(x)
        self.car_y = SmartCityWorld.START_Y if y is None else float(y)
        self.car_theta = SmartCityWorld.START_THETA if theta is None else float(theta)
        self.wheel_angle = 0.0
        self.sim_time = 0.0
        self.step_count = 0
        self.off_road_steps = 0
        self.in_red_steps = 0
        self.iou_sum = 0.0
        self.iou_count = 0
        self.cp_idx = 0
        self.finished = False
        self.finish_time = None
        self.trail = []
        self.cte_hist = deque(maxlen=180)
        self.steer_hist = deque(maxlen=180)
        self.servo_hist = deque(maxlen=180)
        self.last_yolo_dets = []
        self.last_yolo_ms = 0.0
        self.last_lane_ms = 0.0
        self.last_panel_b64 = ''
        self.last_state = None
        self.ctrl.reset()
        self.step_sim(move=False, force_yolo=True)

    def configure(self, lane_model=None, see_model=None, params=None):
        if lane_model and any(m['name'] == lane_model for m in self.lane_models):
            self.lane_model_name = lane_model
        if see_model and any(m['name'] == see_model for m in self.see_models):
            self.see_model_name = see_model
        if params:
            for k, v in params.items():
                if k in self.params:
                    self.params[k] = int(round(float(v))) if isinstance(self.params[k], int) else float(v)

    def _render_panel(self, cam_bgr, road_logits, yolo_dets, ctrl_out, servo, lane_ms, yolo_ms, road_iou):
        pw, ph = PROC_W, PROC_H
        roi_h = ph - ROI_Y0
        r_mask = (road_logits > 0.0).astype(np.uint8) * 255
        r_up = cv2.resize(r_mask, (pw, roi_h), interpolation=cv2.INTER_NEAREST)

        # (1) Camera + Model 1 Green Road + Model 2 YOLO Bounding Boxes
        ov = cam_bgr.copy()
        ov[ROI_Y0:][r_up > 0] = (38, 175, 42)
        panel1 = cv2.addWeighted(ov, 0.45, cam_bgr, 0.55, 0)
        cv2.line(panel1, (0, ROI_Y0), (pw, ROI_Y0), (0, 220, 255), 1)
        for d in yolo_dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d['bbox']]
            col = SIGN_COLORS_BGR.get(d['class_id'], (0, 255, 255))
            cv2.rectangle(panel1, (x1, y1), (x2, y2), col, 2)
            txt = '%s %.2f (%dpx)' % (SIGN_SHORT.get(d['class_id'], d['class_name']), d['conf'], int(round(d['h'])))
            cv2.putText(panel1, txt, (max(2, x1), max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

        # (2) Binary Road Ch0 + FSM / Sign Status Dashboard
        panel2 = np.zeros((ph, pw, 3), dtype=np.uint8)
        panel2[ROI_Y0:][r_up > 0] = (24, 110, 28)
        cv2.line(panel2, (0, ROI_Y0), (pw, ROI_Y0), (70, 70, 70), 1)
        y_txt = 34
        cv2.putText(panel2, 'FSM: %s' % ctrl_out['mode'], (8, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 235, 255), 1, cv2.LINE_AA)
        y_txt += 18
        cv2.putText(panel2, 'LATCH: %s' % (ctrl_out['latched_sign'] or 'NONE'), (8, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1, cv2.LINE_AA)
        y_txt += 18
        op = self.ctrl.debug_open
        cv2.putText(panel2, 'BEV Open L=%.2f F=%.2f R=%.2f (d=%.0f)' % (op['left'], op['fwd'], op['right'], op.get('fwd_depth', 0.0)),
                    (8, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 235), 1, cv2.LINE_AA)
        for d in yolo_dets[:3]:
            y_txt += 16
            col = SIGN_COLORS_BGR.get(d['class_id'], (0, 255, 255))
            cv2.putText(panel2, 'DET: %s c=%.2f h=%.0fpx' % (d['class_name'], d['conf'], d['h']),
                        (8, min(ph - 6, y_txt)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

        # (3) BEV + Ego Road + Medial Path + Lookahead Target
        panel3 = np.zeros((ph, pw, 3), dtype=np.uint8)
        if self.ctrl.debug_road_bev is not None:
            panel3[self.ctrl.debug_road_bev > 0] = (28, 125, 32)
        cv2.line(panel3, (pw // 2, 0), (pw // 2, ph), (70, 70, 70), 1)
        if len(self.ctrl.debug_bev_pts) >= 2:
            pts = np.array([[int(p[0]), int(p[1])] for p in self.ctrl.debug_bev_pts], np.int32)
            cv2.polylines(panel3, [pts], False, (0, 220, 255), 2)
        if self.ctrl.debug_target is not None:
            tx, ty = int(self.ctrl.debug_target[0]), int(self.ctrl.debug_target[1])
            cv2.circle(panel3, (tx, ty), 6, (255, 80, 255), -1)
        if self.ctrl.fsm_state in ('TURN_LEFT', 'TURN_RIGHT'):
            cv2.putText(panel3, '%s (%.0f deg)' % (self.ctrl.fsm_state, ctrl_out['turn_deg']),
                        (70, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 240, 255), 2, cv2.LINE_AA)

        # (4) Chart CTE / Steer / Servo
        panel4 = np.full((ph, pw, 3), 22, dtype=np.uint8)
        mid = ph // 2
        cv2.line(panel4, (0, mid), (pw, mid), (70, 70, 70), 1)
        for frac in (0.25, 0.75):
            cv2.line(panel4, (0, int(ph * frac)), (pw, int(ph * frac)), (45, 45, 45), 1)

        def _plot(vals, col, thick=1):
            if len(vals) < 2:
                return
            arr = list(vals)
            step = float(pw) / max(1, len(arr) - 1)
            pts = [[int(i * step), int(mid - np.clip(v, -1.0, 1.0) * (ph * 0.45))] for i, v in enumerate(arr)]
            cv2.polylines(panel4, [np.array(pts, np.int32)], False, col, thick)

        _plot(self.cte_hist, (60, 220, 255), 1)
        _plot(self.steer_hist, (110, 235, 110), 1)
        _plot(self.servo_hist, (80, 120, 255), 2)

        titles = (
            (panel1, '1. CAM + MODEL1 ROAD (XANH) + MODEL2 YOLO SEE'),
            (panel2, '2. ROAD CH0 + SEE FSM | IoU=%.2f' % road_iou),
            (panel3, '3. BEV CH0 + PURE PURSUIT + INTERSECTION'),
            (panel4, '4. CTE(vang) | LAI(xanh) | SERVO(do) +-1'),
        )
        for im, title in titles:
            cv2.rectangle(im, (0, 0), (pw, 17), (15, 15, 15), -1)
            cv2.putText(im, title, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (240, 240, 240), 1)

        grid = np.vstack([np.hstack([panel1, panel2]), np.hstack([panel3, panel4])])
        banner = np.full((44, grid.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(
            banner,
            'LANE: %s (%.1fms)  +  SEE: %s (%.1fms @ 1/%d frames)' % (
                self.lane_model_name, lane_ms, self.see_model_name, yolo_ms, int(self.params['yolo_stride']),
            ),
            (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 240, 160), 1, cv2.LINE_AA,
        )
        cv2.putText(
            banner,
            'MODE=%s | cte=%+.2f lai=%+.2f servo=%+.2f ga=%.2f | obeyed=%d signs' % (
                ctrl_out['mode'], ctrl_out['cte'], ctrl_out['steer'], servo, ctrl_out['throttle'], len(self.ctrl.signs_obeyed),
            ),
            (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 210, 255), 1, cv2.LINE_AA,
        )
        full = np.vstack([banner, grid])
        ok, buf = cv2.imencode('.jpg', full, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return ('data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')) if ok else ''

    def step_sim(self, move=True, manual_steer=None, manual_throttle=None, render_panel=True, force_yolo=False):
        dt = 1.0 / 30.0
        car_len = float(self.params['car_length'])
        car_wid = float(self.params['car_width'])
        cam_near = max(8.0, car_len * 0.24)

        cam_bgr, gt_cam, fov_poly, bev_poly, A_bev2map = self.world.render_camera(
            self.car_x, self.car_y, self.car_theta,
            cam_near_offset=cam_near,
            glare=self.params['glare'],
            shadow=self.params['shadow'],
        )

        # ---- MODEL 1: LaneRoadOnly-Fast ONNX (moi frame 30Hz) ----
        lane_runner = self._get_lane_runner()
        road_logits, lane_ms = lane_runner.infer(cam_bgr)
        self.last_lane_ms = lane_ms

        # ---- MODEL 2: YOLO SEE ONNX (da tan so: moi yolo_stride frame, vd 10Hz) ----
        stride = max(1, int(self.params.get('yolo_stride', 3)))
        ran_yolo = force_yolo or (self.step_count % stride == 0)
        if ran_yolo:
            see_runner = self._get_see_runner()
            dets, yolo_ms = see_runner.detect(cam_bgr, conf_thresh=float(self.params.get('yolo_conf', 0.42)))
            self.last_yolo_dets = dets
            self.last_yolo_ms = yolo_ms
        yolo_dets = self.last_yolo_dets
        yolo_ms = self.last_yolo_ms

        # Tinh Road IoU tuc thoi
        pred_road_cam = cv2.resize((road_logits > 0.0).astype(np.uint8) * 255, (PROC_W, PROC_H - ROI_Y0), interpolation=cv2.INTER_NEAREST)
        gt_roi = gt_cam[ROI_Y0:, :]
        inter = float(np.sum((pred_road_cam > 127) & (gt_roi > 127)))
        union = float(np.sum((pred_road_cam > 127) | (gt_roi > 127)))
        road_iou = (inter / union) if union > 1.0 else 1.0

        # Yaw delta tu buoc truoc de FSM theo doi goc re 90 do
        prev_theta = self.car_theta
        yaw_delta_prev = getattr(self, '_last_yaw_delta', 0.0)

        ctrl_out = self.ctrl.step(road_logits, yolo_dets, dt, self.sim_time, yaw_delta_prev, self.params, ran_yolo=ran_yolo)

        if manual_steer is not None or manual_throttle is not None:
            ctrl_out = dict(ctrl_out)
            if manual_steer is not None:
                ctrl_out['steer'] = float(np.clip(manual_steer, -1.0, 1.0))
            if manual_throttle is not None:
                ctrl_out['throttle'] = float(np.clip(manual_throttle, -0.3, 0.5))
            ctrl_out['mode'] = 'MANUAL'

        # Dung dung quy uoc servo JetRacer
        srv_lim = abs(float(self.params.get('servo_limit', 1.0)))
        servo_out, _ = servo_output_for(ctrl_out['steer'], -1.0, 0.0, -srv_lim, srv_lim)
        eff_servo = -servo_out
        wheel_rad = math.radians(float(self.params['wheel_deg_at_limit']))
        self.wheel_angle = float(np.clip(eff_servo * wheel_rad, -math.radians(45.0), math.radians(45.0)))

        self._last_yaw_delta = 0.0
        if move and not self.finished:
            v_px = float(np.clip(ctrl_out['throttle'], -1.0, 1.0)) * float(self.params['speed_px_per_s'])
            wb_px = max(14.0, car_len * 0.62)
            sub_dt = dt / 4.0
            for _ in range(4):
                self.car_x += v_px * math.cos(self.car_theta) * sub_dt
                self.car_y += v_px * math.sin(self.car_theta) * sub_dt
                dth = (v_px / wb_px) * math.tan(self.wheel_angle) * sub_dt
                self.car_theta += dth
                self._last_yaw_delta += dth
            self.car_theta = (self.car_theta + math.pi) % (2.0 * math.pi) - math.pi
            self.sim_time += dt
            self.step_count += 1

        fp = self.world.check_car_footprint(self.car_x, self.car_y, self.car_theta, car_len, car_wid)
        if move and not self.finished:
            self.iou_sum += road_iou
            self.iou_count += 1
            if not fp['on_road_all']:
                self.off_road_steps += 1
            if fp['in_red_any']:
                self.in_red_steps += 1

            # Checkpoints hanh trinh dataset (chi ap dung cho kich ban dataset_route)
            if self.scenario_name == 'dataset_route' and self.cp_idx < len(self.world.checkpoints):
                cpx, cpy, cp_msg = self.world.checkpoints[self.cp_idx]
                if math.hypot(self.car_x - cpx, self.car_y - cpy) < 78.0:
                    self.cp_idx += 1
                    self.ctrl._log(self.sim_time, 'CP %d/%d: %s' % (self.cp_idx, len(self.world.checkpoints), cp_msg))
                    if self.cp_idx >= len(self.world.checkpoints):
                        self.finished = True
                        self.finish_time = round(self.sim_time, 2)

            sc = 0 if fp['on_road_all'] else (2 if fp['in_red_any'] else 1)
            self.trail.append([round(self.car_x, 1), round(self.car_y, 1), sc])
            if len(self.trail) > 4000:
                self.trail = self.trail[-4000:]
            self.cte_hist.append(ctrl_out['cte'])
            self.steer_hist.append(ctrl_out['steer'])
            self.servo_hist.append(eff_servo)

        target_map = None
        if self.ctrl.debug_target is not None:
            tx, ty = self.ctrl.debug_target
            pt = A_bev2map.dot(np.array([tx, ty, 1.0]))
            target_map = [round(float(pt[0]), 1), round(float(pt[1]), 1)]

        if render_panel:
            self.last_panel_b64 = self._render_panel(
                cam_bgr, road_logits, yolo_dets, ctrl_out, eff_servo, lane_ms, yolo_ms, road_iou,
            )

        oob = (self.car_x < 20 or self.car_x > self.world.w - 20 or self.car_y < 15 or self.car_y > self.world.h - 15)
        st = {
            'car': {
                'x': round(self.car_x, 1), 'y': round(self.car_y, 1),
                'theta': round(self.car_theta, 4), 'wheel_angle': round(self.wheel_angle, 4),
                'length': car_len, 'width': car_wid, 'corners': fp['corners'],
                'on_road_all': fp['on_road_all'], 'in_red_any': fp['in_red_any'],
                'min_clearance_px': fp['min_clearance_px'],
            },
            'signs': self.world.signs,
            'detections': yolo_dets,
            'fov_poly': [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in fov_poly],
            'bev_poly': [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in bev_poly],
            'target_map': target_map,
            'telemetry': {
                'lane_model': self.lane_model_name,
                'see_model': self.see_model_name,
                'lane_ms': round(lane_ms, 1),
                'yolo_ms': round(yolo_ms, 1),
                'road_iou': round(road_iou, 3),
                'mean_road_iou': round(self.iou_sum / max(1, self.iou_count), 3) if self.iou_count > 0 else round(road_iou, 3),
                'mode': ctrl_out['mode'],
                'latched_sign': ctrl_out['latched_sign'],
                'cte': round(ctrl_out['cte'], 3),
                'steer': round(ctrl_out['steer'], 3),
                'servo': round(eff_servo, 3),
                'throttle': round(ctrl_out['throttle'], 3),
                'sim_time': round(self.sim_time, 2),
                'steps': self.step_count,
                'progress_pct': round(100.0 * self.cp_idx / float(len(self.world.checkpoints)), 1),
                'finished': bool(self.finished),
                'finish_time': self.finish_time,
                'off_road_pct': round(100.0 * self.off_road_steps / max(1, self.step_count), 1),
                'in_red_pct': round(100.0 * self.in_red_steps / max(1, self.step_count), 1),
                'signs_obeyed': self.ctrl.signs_obeyed,
                'event_log': self.ctrl.event_log[-10:],
                'out_of_bounds': bool(oob),
            },
            'trail_tail': self.trail[-1] if self.trail else None,
            'panel': self.last_panel_b64 if render_panel else '',
        }
        self.last_state = st
        return st

    def run_benchmark(self, max_steps=1600):
        self.reset_car()
        for _ in range(max_steps):
            st = self.step_sim(move=True, render_panel=False)
            if st['telemetry']['finished'] or st['telemetry']['out_of_bounds']:
                break
        st = self.step_sim(move=False, render_panel=True, force_yolo=True)
        st['full_trail'] = self.trail
        return st


# =============================================================================
# 5. HTTP SERVER
# =============================================================================

class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(session, html_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data, ctype, code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            n = int(self.headers.get('Content-Length', '0'))
            return json.loads(self.rfile.read(n).decode('utf-8')) if n > 0 else {}

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                with open(html_path, 'rb') as fh:
                    self._send_bytes(fh.read(), 'text/html; charset=utf-8')
            elif path == '/api/map.jpg':
                ok, buf = cv2.imencode('.jpg', session.world.raw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                self._send_bytes(buf.tobytes(), 'image/jpeg')
            elif path == '/api/info':
                with session.lock:
                    self._send_json({
                        'map_width': session.world.w,
                        'map_height': session.world.h,
                        'lane_models': session.lane_models,
                        'see_models': session.see_models,
                        'lane_model': session.lane_model_name,
                        'see_model': session.see_model_name,
                        'scenario': session.scenario_name,
                        'signs': session.world.signs,
                        'checkpoints': session.world.checkpoints,
                        'params': session.params,
                        'state': session.last_state,
                        'full_trail': session.trail,
                    })
            else:
                self._send_json({'error': 'Not found'}, code=404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                with session.lock:
                    if path == '/api/step':
                        n_steps = max(1, min(8, int(body.get('steps', 1))))
                        st = None
                        for k in range(n_steps):
                            st = session.step_sim(
                                move=bool(body.get('move', True)),
                                manual_steer=body.get('manual_steer'),
                                manual_throttle=body.get('manual_throttle'),
                                render_panel=(k == n_steps - 1),
                            )
                        self._send_json(st)
                    elif path == '/api/config':
                        session.configure(
                            lane_model=body.get('lane_model'),
                            see_model=body.get('see_model'),
                            params=body.get('params'),
                        )
                        st = session.step_sim(move=False, render_panel=True, force_yolo=True)
                        self._send_json({'ok': True, 'lane_model': session.lane_model_name,
                                         'see_model': session.see_model_name, 'params': session.params, 'state': st})
                    elif path == '/api/reset':
                        session.reset_car(x=body.get('x'), y=body.get('y'), theta=body.get('theta'))
                        self._send_json({'ok': True, 'state': session.last_state, 'full_trail': session.trail})
                    elif path == '/api/benchmark':
                        st = session.run_benchmark(max_steps=int(body.get('max_steps', 1600)))
                        self._send_json(st)
                    elif path == '/api/signs':
                        act = body.get('action', 'set')
                        if act == 'preset_dataset':
                            session.scenario_name = 'dataset_route'
                            session.world.set_signs(SmartCityWorld.preset_dataset_route())
                            session.reset_car()
                        elif act == 'preset_loop':
                            session.scenario_name = 'outer_loop'
                            session.world.set_signs(SmartCityWorld.preset_outer_loop())
                            session.reset_car()
                        elif act == 'clear':
                            session.world.set_signs([])
                            session.step_sim(move=False, render_panel=True, force_yolo=True)
                        elif act == 'toggle_at':
                            tx, ty = float(body['x']), float(body['y'])
                            cur = list(session.world.signs)
                            kept = [s for s in cur if math.hypot(s['x'] - tx, s['y'] - ty) > 26.0]
                            if len(kept) == len(cur):
                                cid = int(body.get('class_id', 2))
                                facing = float(body.get('facing', 0.0))
                                kept.append({'id': len(cur) + 1, 'class_id': cid, 'class_name': SEE_CLASSES[cid],
                                             'x': tx, 'y': ty, 'facing': facing})
                            session.world.set_signs(kept)
                            session.step_sim(move=False, render_panel=True, force_yolo=True)
                        else:
                            session.world.set_signs(body.get('signs', []))
                            session.step_sim(move=False, render_panel=True, force_yolo=True)
                        self._send_json({'ok': True, 'scenario': session.scenario_name,
                                         'signs': session.world.signs, 'state': session.last_state, 'full_trail': session.trail})
                    else:
                        self._send_json({'error': 'Not found'}, code=404)
            except Exception as exc:
                self._send_json({'error': str(exc)}, code=500)

    return Handler


def run_headless(save_img=None, see_model=None):
    sess = SmartCitySimSession()
    if see_model:
        sess.configure(see_model=see_model)
    print('=== HEADLESS DUAL-MODEL SMART CITY BENCHMARK ===')
    print('  Model 1 (Lane): %s' % sess.lane_model_name)
    print('  Model 2 (SEE) : %s' % sess.see_model_name)
    t0 = time.time()
    st = sess.run_benchmark(max_steps=1600)
    wall_s = time.time() - t0
    tel = st['telemetry']
    print('  Result: steps=%d | sim_t=%.1fs (wall=%.1fs) | prog=%.1f%% | finished=%s | off_road=%.1f%% | in_red=%.1f%% | meanIoU=%.3f' % (
        tel['steps'], tel['sim_time'], wall_s, tel['progress_pct'], tel['finished'],
        tel['off_road_pct'], tel['in_red_pct'], tel['mean_road_iou'],
    ))
    print('  Signs obeyed (%d):' % len(tel['signs_obeyed']))
    for e in tel['signs_obeyed']:
        print('    t=%5.2fs | %-18s -> %s' % (e['t'], e['sign'], e['action']))
    print('  Event log tail:')
    for e in sess.ctrl.event_log[-14:]:
        print('    t=%5.2fs | %s' % (e['t'], e['msg']))

    if save_img:
        vis = sess.world.raw_bgr.copy()
        # Draw signs with facing arrow
        for s in sess.world.signs:
            sx, sy = int(round(s['x'])), int(round(s['y']))
            col = SIGN_COLORS_BGR.get(s['class_id'], (0, 255, 255))
            cv2.circle(vis, (sx, sy), 13, (255, 255, 255), -1)
            cv2.circle(vis, (sx, sy), 11, col, -1)
            fx, fy = int(round(sx + 18 * math.cos(s['facing']))), int(round(sy + 18 * math.sin(s['facing'])))
            cv2.arrowedLine(vis, (sx, sy), (fx, fy), (255, 255, 255), 2, tipLength=0.4)
            cv2.putText(vis, str(s['id']), (sx - 4, sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        # Draw trail color-coded (green=on-road, amber=touch, red=in-red)
        tr = st['full_trail']
        tcols = {0: (60, 235, 80), 1: (0, 190, 255), 2: (50, 60, 255)}
        for i in range(1, len(tr)):
            cv2.line(vis, (int(tr[i - 1][0]), int(tr[i - 1][1])), (int(tr[i][0]), int(tr[i][1])), tcols[tr[i][2]], 3)
        cv2.circle(vis, (int(SmartCityWorld.START_X), int(SmartCityWorld.START_Y)), 10, (0, 255, 255), 2)
        cv2.putText(vis, 'START', (int(SmartCityWorld.START_X) - 24, int(SmartCityWorld.START_Y) + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(vis, 'FINISH', (int(SmartCityWorld.FINISH_X) - 28, int(SmartCityWorld.FINISH_Y) + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 120), 2)
        cv2.rectangle(vis, (8, 8), (940, 36), (15, 15, 15), -1)
        cv2.putText(vis, 'Lane:%s + SEE:%s | Prog:%.0f%% | OffRd:%.1f%% | Signs:%d | %.1fs' % (
            sess.lane_model_name, sess.see_model_name, tel['progress_pct'], tel['off_road_pct'], len(tel['signs_obeyed']), tel['sim_time']
        ), (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.imwrite(save_img, vis)
        print('  Saved trajectory preview:', save_img)


def main():
    ap = argparse.ArgumentParser(description='JetRacer Smart City Dual-Model ONNX Simulator')
    ap.add_argument('--port', type=int, default=8768)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--headless', action='store_true', help='Run headless closed-loop benchmark and exit')
    ap.add_argument('--save', default='', help='Save trajectory image in headless mode')
    ap.add_argument('--see-model', default='', help='Optional SEE ONNX model filename')
    args = ap.parse_args()

    if args.headless:
        run_headless(save_img=args.save or None, see_model=args.see_model or None)
        return

    session = SmartCitySimSession()
    if args.see_model:
        session.configure(see_model=args.see_model)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(session, DEFAULT_HTML))
    print('=================================================================')
    print(' JetRacer Smart City Dual-Model Simulator (Lane + YOLO SEE)')
    print(' Model 1 (Lane): %s' % session.lane_model_name)
    print(' Model 2 (SEE) : %s' % session.see_model_name)
    print(' Open browser  : http://%s:%d' % (args.host, args.port))
    print('=================================================================')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nDa dung Smart City Simulator.')
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
