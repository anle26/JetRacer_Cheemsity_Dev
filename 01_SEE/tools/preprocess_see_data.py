"""
Preprocess JetRacer Smart City SEE images:
  1. Remove IMX219 magenta/pink radial lens shading using calibrated polynomial coefficients.
  2. Undistort wide-angle 160deg fisheye barrel distortion using precomputed cv2.remap LUT.
  3. Export clean dataset + classes.txt (Huong A: signs & traffic lights, no crosswalk) + manifest.js for label_tool.html.

Reusable on Jetson Nano: import ImagePreprocessor and call .process(frame_bgr) (<1 ms/frame with cached LUT).
"""

import glob
import json
import os
import cv2
import numpy as np

CLASSES_HUONG_A = [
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

# 25 representative Golden Set frames covering all 4 signs (far/mid/close/edge), glare, and hard negatives
GOLDEN_SET = {
    "201007_frame_000000.jpg": "Biển đi thẳng (xa) — xem kỹ biển rẽ trái nhỏ phía sau",
    "201007_frame_000024.jpg": "Biển đi thẳng (trung bình)",
    "201007_frame_000044.jpg": "Biển đi thẳng (gần) + biển rẽ trái (xa ở giữa)",
    "201007_frame_000048.jpg": "Biển đi thẳng (rất gần rìa phải)",
    "201007_frame_000056.jpg": "Biển rẽ trái (xa)",
    "201007_frame_000063.jpg": "Biển rẽ trái (gần, rõ)",
    "201007_frame_000077.jpg": "Biển đi thẳng (hành lang) + rẽ trái rất xa",
    "201007_frame_000095.jpg": "Biển rẽ trái (trung bình-xa)",
    "201007_frame_000102.jpg": "Biển rẽ trái (gần)",
    "201007_frame_000105.jpg": "Biển rẽ trái bị cắt rìa phải (vẫn rõ mũi tên -> vẽ phần thấy)",
    "201007_frame_000108.jpg": "Biển cấm đi ngược chiều (xa, ngược sáng)",
    "201007_frame_000114.jpg": "Biển cấm đi ngược chiều (trung bình, lóa gắt)",
    "201007_frame_000120.jpg": "Biển cấm đi ngược chiều (gần) — KHÔNG vẽ biển xoay ngang bên trái",
    "201007_frame_000123.jpg": "Biển cấm đi ngược chiều (rất gần rìa phải)",
    "201007_frame_000144.jpg": "Biển rẽ phải (trung bình)",
    "201007_frame_000148.jpg": "Biển rẽ phải (gần rìa phải)",
    "201007_frame_000160.jpg": "Biển rẽ phải (ngã tư)",
    "201007_frame_000162.jpg": "Biển rẽ phải (gần rìa phải)",
    "201007_frame_000168.jpg": "Ảnh nền trống -> nhấn B đánh dấu 0 box (Background)",
    "201007_frame_000183.jpg": "Mặt sau biển báo trắng trơn -> nhấn B đánh dấu 0 box (Hard Negative)",
    "201302_frame_000041.jpg": "Biển rẽ trái (phiên 201302)",
    "201302_frame_000105.jpg": "Biển cấm đi ngược chiều ngược sáng (phiên 201302)",
    "201302_frame_000165.jpg": "Biển rẽ phải + mặt sau biển khác bên phải (KHÔNG vẽ mặt sau!)",
    "201418_frame_000033.jpg": "Biển rẽ phải góc gần (phiên 201418)",
    "201418_frame_000068.jpg": "Biển rẽ phải sát rìa phải (phiên 201418)",
}

# Frames where car was lifted off the track (exclude completely)
EXCLUDED_FRAMES = {
    ("201302", i) for i in range(198, 204)
}

# Redundant stationary spans (kept in dataset for completeness, flagged in manifest)
STATIC_SPANS = {
    "201007": range(188, 220),
    "201302": range(166, 198),
}


class ImagePreprocessor:
    """Fast LUT-based IMX219 shading removal + fisheye undistortion (ready for Jetson Nano)."""

    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.w, self.h = self.cfg["image_size"]
        self._build_shading_lut()
        self._build_undistort_lut()

    def _build_shading_lut(self):
        sh = self.cfg["shading"]
        self.shading_enabled = sh.get("enabled", True)
        if not self.shading_enabled:
            self.inv_r = self.inv_b = None
            return

        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        cx, cy = (self.w - 1) / 2.0, (self.h - 1) / 2.0
        u = (xx - cx) / cx
        v = (yy - cy) / cy
        r2 = (u * u + v * v) / 2.0

        cr = sh["coeff_r"]
        cb = sh["coeff_b"]
        max_gain = float(sh.get("max_gain", 3.0))

        poly_r = np.clip(1.0 + cr[0] * r2 + cr[1] * (r2 ** 2) + cr[2] * (r2 ** 3), 1.0 / max_gain, max_gain)
        poly_b = np.clip(1.0 + cb[0] * r2 + cb[1] * (r2 ** 2) + cb[2] * (r2 ** 3), 1.0 / max_gain, max_gain)

        self.inv_r = (1.0 / poly_r).astype(np.float32)
        self.inv_b = (1.0 / poly_b).astype(np.float32)

    def _build_undistort_lut(self):
        ud = self.cfg["undistort"]
        self.undistort_enabled = ud.get("enabled", True)
        if not self.undistort_enabled:
            self.map1 = self.map2 = None
            return

        K = np.array(
            [
                [ud["fx"], 0.0, ud["cx"]],
                [0.0, ud["fy"], ud["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        D = np.array(ud["dist_coeffs"], dtype=np.float64)
        alpha = float(ud.get("alpha", 0.65))
        new_K, self.valid_roi = cv2.getOptimalNewCameraMatrix(K, D, (self.w, self.h), alpha, (self.w, self.h))
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (self.w, self.h), cv2.CV_16SC2)

    def process(self, bgr: np.ndarray) -> np.ndarray:
        out = bgr
        if self.shading_enabled:
            f = out.astype(np.float32)
            f[:, :, 2] *= self.inv_r
            f[:, :, 0] *= self.inv_b
            out = np.clip(f, 0, 255).astype(np.uint8)
        if self.undistort_enabled:
            out = cv2.remap(out, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out


def main():
    see_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.dirname(see_dir)
    cfg_path = os.path.join(root, "00_docs_and_maps", "preprocess_config.json")
    raw_base = os.path.join(see_dir, "data", "raw", "data", "driving")
    out_base = os.path.join(see_dir, "data", "clean")
    out_img_dir = os.path.join(out_base, "images")
    out_lbl_dir = os.path.join(out_base, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    pre = ImagePreprocessor(cfg_path)

    # Write classes.txt
    with open(os.path.join(out_base, "classes.txt"), "w", encoding="utf-8") as f:
        for c in CLASSES_HUONG_A:
            f.write(c + "\n")

    manifest_items = []
    skipped = 0

    for sub in sorted(os.listdir(raw_base)):
        img_dir = os.path.join(raw_base, sub, "images")
        if not os.path.isdir(img_dir):
            continue
        session_id = sub.split("_")[-1]  # 201007, 201302, 201418
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        for p in imgs:
            fname = os.path.basename(p)
            frame_idx = int(fname.replace("frame_", "").replace(".jpg", ""))
            if (session_id, frame_idx) in EXCLUDED_FRAMES:
                skipped += 1
                continue

            out_name = f"{session_id}_{fname}"
            out_path = os.path.join(out_img_dir, out_name)

            raw = cv2.imread(p)
            if raw is None:
                continue
            clean = pre.process(raw)
            cv2.imwrite(out_path, clean, [cv2.IMWRITE_JPEG_QUALITY, 95])

            rel_clean = f"../data/clean/images/{out_name}"
            rel_raw = f"../data/raw/data/driving/{sub}/images/{fname}"
            manifest_items.append(
                {
                    "id": out_name,
                    "session": session_id,
                    "frame": frame_idx,
                    "src": rel_clean,
                    "raw_src": rel_raw,
                    "width": clean.shape[1],
                    "height": clean.shape[0],
                    "golden": out_name in GOLDEN_SET,
                    "hint": GOLDEN_SET.get(out_name, ""),
                    "is_static": frame_idx in STATIC_SPANS.get(session_id, ()),
                }
            )

    # Write manifest.json and manifest.js (so label_tool.html works directly via file:// without CORS)
    manifest_payload = {
        "classes": CLASSES_HUONG_A,
        "total": len(manifest_items),
        "golden_count": sum(1 for x in manifest_items if x["golden"]),
        "excluded_count": skipped,
        "images": manifest_items,
    }
    with open(os.path.join(out_base, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_base, "manifest.js"), "w", encoding="utf-8") as f:
        f.write("window.SEE_MANIFEST = ")
        json.dump(manifest_payload, f, ensure_ascii=False)
        f.write(";\n")

    print(f"Done! Processed {len(manifest_items)} clean images (excluded {skipped} invalid pickup frames).")
    print(f"Golden set: {manifest_payload['golden_count']} images.")
    print(f"Output folder: {out_base}")


if __name__ == "__main__":
    main()
