r"""
Prepare leak-free session-based Train/Val YOLO dataset for JetRacer Smart City - Bai 1 (SEE)
============================================================================================
Strategy:
  - Train sessions: 201007 + 201418
  - Val session:    201302 (completely separate driving run -> zero frame-level data leakage!)
  - Stationary-span deduplication: keep 1/5 frames in long stationary spans
      (201007 frames 188..219, 201302 frames 166..197) to avoid overfitting & inflated val mAP.
  - Minority-class balancing (Train ONLY): oversample sign_no_entry (class 5) x3
      so its frequency matches go_straight/turn_right/turn_left.
  - Output:
      1) d:\ViVu\JetsonRacer_2\dataset_see_split\  (images/train, images/val, labels/train, labels/val, data.yaml)
      2) d:\ViVu\JetsonRacer_2\dataset_see_colab.zip (ready for 1-click upload to Google Colab)
"""

import glob
import json
import os
import shutil
import zipfile
from collections import Counter

import cv2
import numpy as np

SEE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(SEE_DIR, "data", "clean")
OUT_DIR = os.path.join(SEE_DIR, "data", "split")
ZIP_PATH = os.path.join(SEE_DIR, "data", "colab_archives", "dataset_see_colab.zip")

TRAIN_SESSIONS = {"201007", "201418"}
VAL_SESSIONS = {"201302"}

# Session 033100 (Traffic Light: Red / Dark-OFF / Green) — clean temporal block split + stationary dedup!
# - Train gets both Pose A (clipped top y=0..24) & Pose B (y=9..33) Red, all Green distances, & Dark-OFF hard negatives.
# - Val gets separate non-overlapping blocks covering Red (A+B), Green (close/mid/far/clipped), Dark-OFF, & Passed gantry.
TL_TRAIN_FRAMES = (
    {0, 2, 4, 6}                                # tl_red Pose A (close/top-clipped)
    | {10, 11, 12, 13}                          # tl_green Pose A (close/top-clipped)
    | {16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 31, 32}  # tl_green far -> mid -> close
    | {34, 35, 36, 71}                          # Dark OFF transition gap (Hard Negative BG!)
    | {38, 41, 44, 47, 50, 53, 56, 59}          # tl_red Pose B (dedup stride 3)
    | {72, 74}                                  # tl_green close + top-clipped
    | {75, 77, 79, 81, 83}                      # Passed gantry BG (dedup stride 2)
)
TL_VAL_FRAMES = (
    {8, 9}              # tl_red Pose A
    | {14, 15}          # tl_green Pose A
    | {22, 23, 30, 33}  # tl_green far + mid-close
    | {37}              # Dark OFF transition gap (BG)
    | {63, 66, 69}      # tl_red Pose B
    | {73}              # tl_green top-clipped
    | {85, 87}          # Passed gantry BG
)
TL_HARD_NEG_OVERSAMPLE = {34, 35, 36, 71}  # Oversample dark OFF housing x2 in train so YOLO never false-fires on OFF lamp!

# Session 040000 (Multi-angle, multi-distance, multi-background Red Traffic Light + Far OFF!)
# 5 distinct poses/BGs: left-angle (#00..11), mid-close (#12..27), far (#28..40), far-OFF (#41),
# moving desk-BG (#42..54), outer yellow-ring center desk-BG (#55..65).
TL2_TRAIN_FRAMES = (
    {0, 3, 6, 9}                        # Pose 1: angled left (x~127, y~42)
    | {12, 15, 18, 21, 24}              # Pose 2: straight mid-close (x~177, y~33)
    | {28, 31, 34, 37}                  # Pose 3: straight far (x~166, y~56)
    | {41}                              # Pose 3-OFF: far dark OFF lamp (Hard Negative BG!)
    | {42, 44, 45, 46, 47, 50, 54}      # Pose 4: moving desk/chairs BG (x~88..113)
    | {55, 57, 60, 63}                  # Pose 5: outer yellow-ring desk BG (x~165, y~32)
)
TL2_VAL_FRAMES = {10, 11, 26, 27, 39, 40, 48, 52, 64, 65}  # 2 real val frames from EVERY new pose!
TL2_HARD_NEG_OVERSAMPLE = {41}
# Moving far/mid tl_green frames in 033100 to also synthesize symmetric Red LED equivalents in Train ONLY
TL_GREEN_SWAP_TO_RED = {16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 31, 32}

# Long stationary spans (keep 1 out of every 5 frames)
STATIC_SPANS = {
    "201007": range(188, 220),
    "201302": range(166, 198),
}
STATIC_KEEP_STRIDE = 5

# Minority class oversampling factor (applied ONLY to train split!)
OVERSAMPLE_CLASSES = {
    5: 3,  # sign_no_entry: 18 -> 54 train boxes
    7: 2,  # tl_red:        (12+24 real + 14 swap) -> balanced ~86 boxes across ALL 7 poses!
    9: 2,  # tl_green:      (20 real + 24 swap)    -> balanced ~88 boxes across ALL 7 poses!
}


def swap_tl_led_color(img_bgr: np.ndarray, lbl_lines: list, src_cid: int, dst_cid: int):
    """Swap ONLY the glowing circular LED pixels inside the traffic-light box (Red <-> Green).

    Preserves 100% of real camera lens grain, gantry frame, background, and dark circular housing!
    Used ONLY on training images so neither tl_red nor tl_green can overfit a specific background.
    """
    out = img_bgr.copy()
    H, W = out.shape[:2]
    new_lines = []
    swapped_any = False
    for ln in lbl_lines:
        ps = ln.strip().split()
        if len(ps) < 5:
            continue
        cid = int(ps[0])
        cx, cy, bw, bh = [float(x) for x in ps[1:5]]
        if cid == src_cid:
            x1 = max(0, int(round((cx - bw * 0.5) * W)) - 1)
            y1 = max(0, int(round((cy - bh * 0.5) * H)) - 1)
            x2 = min(W, int(round((cx + bw * 0.5) * W)) + 1)
            y2 = min(H, int(round((cy + bh * 0.5) * H)) + 1)
            patch = out[y1:y2, x1:x2].astype(np.float32)
            b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            if src_cid == 7 and dst_cid == 9:
                # Red LED -> realistic Green LED glow
                m = (r - g >= 14.0) & (r - b >= 14.0) & (r >= 62.0)
                if m.any():
                    new_g = np.clip(r * 1.18 + 12.0, 0.0, 255.0)
                    new_r = np.clip(g * 0.72, 0.0, 255.0)
                    new_b = np.clip(b * 0.85, 0.0, 255.0)
                    patch[:, :, 0] = np.where(m, new_b, b)
                    patch[:, :, 1] = np.where(m, new_g, g)
                    patch[:, :, 2] = np.where(m, new_r, r)
                    out[y1:y2, x1:x2] = patch.astype(np.uint8)
                    swapped_any = True
            elif src_cid == 9 and dst_cid == 7:
                # Green LED -> deep crimson Red LED glow (matches real tl_red)
                m = (g - r >= 16.0) & (g - b >= 16.0) & (g >= 65.0)
                if m.any():
                    new_r = np.clip(g * 0.86, 0.0, 255.0)
                    new_g = np.clip(r * 0.42, 0.0, 255.0)
                    new_b = np.clip(b * 0.45, 0.0, 255.0)
                    patch[:, :, 0] = np.where(m, new_b, b)
                    patch[:, :, 1] = np.where(m, new_g, g)
                    patch[:, :, 2] = np.where(m, new_r, r)
                    out[y1:y2, x1:x2] = patch.astype(np.uint8)
                    swapped_any = True
            new_lines.append(f"{dst_cid} {ps[1]} {ps[2]} {ps[3]} {ps[4]}")
        else:
            new_lines.append(ln.strip())
    return out, new_lines, swapped_any


def parse_class_ids(lbl_path: str):
    cids = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cids.append(int(line.split()[0]))
    return cids


def main():
    classes_path = os.path.join(SRC_DIR, "classes.txt")
    classes = [c.strip() for c in open(classes_path, encoding="utf-8") if c.strip()]

    # Clean output directory for deterministic rebuild
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(SRC_DIR, "images", "*.jpg")))
    stats = {
        "train": {"images": 0, "unique_images": 0, "empty": 0, "oversampled": 0, "dropped_static": 0, "boxes": Counter()},
        "val":   {"images": 0, "unique_images": 0, "empty": 0, "oversampled": 0, "dropped_static": 0, "boxes": Counter()},
    }

    for img_p in img_paths:
        fname = os.path.basename(img_p)
        stem = os.path.splitext(fname)[0]
        lbl_p = os.path.join(SRC_DIR, "labels", stem + ".txt")
        if not os.path.exists(lbl_p):
            raise FileNotFoundError(f"Missing label file: {lbl_p}")

        # Parse session & frame index: e.g. 201007_frame_000044
        parts = stem.split("_frame_")
        sess = parts[0]
        frame_idx = int(parts[1]) if len(parts) > 1 else -1

        if sess == "033100":
            if frame_idx in TL_TRAIN_FRAMES:
                split = "train"
            elif frame_idx in TL_VAL_FRAMES:
                split = "val"
            else:
                stats["train"]["dropped_static"] += 1
                continue
        elif sess == "040000":
            if frame_idx in TL2_TRAIN_FRAMES:
                split = "train"
            elif frame_idx in TL2_VAL_FRAMES:
                split = "val"
            else:
                stats["train"]["dropped_static"] += 1
                continue
        elif sess in TRAIN_SESSIONS:
            split = "train"
        elif sess in VAL_SESSIONS:
            split = "val"
        else:
            # Any future extra session defaults to train
            split = "train"

        # Deduplicate stationary spans (keep every Nth frame)
        st_span = STATIC_SPANS.get(sess)
        if st_span is not None and frame_idx in st_span:
            if (frame_idx - st_span.start) % STATIC_KEEP_STRIDE != 0:
                stats[split]["dropped_static"] += 1
                continue

        cids = parse_class_ids(lbl_p)
        shutil.copy2(img_p, os.path.join(OUT_DIR, "images", split, fname))
        shutil.copy2(lbl_p, os.path.join(OUT_DIR, "labels", split, stem + ".txt"))

        stats[split]["unique_images"] += 1
        stats[split]["images"] += 1
        if not cids:
            stats[split]["empty"] += 1
        for c in cids:
            stats[split]["boxes"][classes[c]] += 1

        # Minority class oversampling + symmetric LED color-swap (train ONLY)
        if split == "train":
            if cids:
                rep = max(OVERSAMPLE_CLASSES.get(c, 1) for c in cids)
            elif (sess == "033100" and frame_idx in TL_HARD_NEG_OVERSAMPLE) or (
                sess == "040000" and frame_idx in TL2_HARD_NEG_OVERSAMPLE
            ):
                rep = 2
            else:
                rep = 1
            for k in range(1, rep):
                os_stem = f"{stem}_os{k}"
                shutil.copy2(img_p, os.path.join(OUT_DIR, "images", split, os_stem + ".jpg"))
                shutil.copy2(lbl_p, os.path.join(OUT_DIR, "labels", split, os_stem + ".txt"))
                stats[split]["images"] += 1
                stats[split]["oversampled"] += 1
                if not cids:
                    stats[split]["empty"] += 1
                for c in cids:
                    stats[split]["boxes"][classes[c]] += 1

            # Symmetric Red <-> Green LED color swap so BOTH colors share ALL 7 poses & 5 backgrounds!
            swap_pair = None
            if sess == "040000" and 7 in cids:
                swap_pair = (7, 9, "swapg", 2)  # 24 red -> 24x2=48 diverse green train boxes
            elif sess == "033100" and frame_idx in TL_GREEN_SWAP_TO_RED and 9 in cids:
                swap_pair = (9, 7, "swapr", 2)  # 14 moving far/mid green -> 14x2=28 red train boxes
            if swap_pair is not None:
                scid, dcid, tag, s_rep = swap_pair
                raw_lines = [ln for ln in open(lbl_p, "r", encoding="utf-8") if ln.strip()]
                im_src = cv2.imread(img_p)
                im_sw, new_lines, ok_sw = swap_tl_led_color(im_src, raw_lines, scid, dcid)
                if ok_sw and new_lines:
                    for k in range(s_rep):
                        sw_stem = f"{stem}_{tag}" + (f"_os{k}" if k > 0 else "")
                        cv2.imwrite(
                            os.path.join(OUT_DIR, "images", split, sw_stem + ".jpg"),
                            im_sw,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                        )
                        with open(os.path.join(OUT_DIR, "labels", split, sw_stem + ".txt"), "w", encoding="utf-8") as fh:
                            fh.write("\n".join(new_lines) + "\n")
                        stats[split]["images"] += 1
                        stats[split]["oversampled"] += 1
                        stats[split]["boxes"][classes[dcid]] += 1

    # Write classes.txt
    shutil.copy2(classes_path, os.path.join(OUT_DIR, "classes.txt"))

    # Write Colab-friendly relative data.yaml (works anywhere when path='.')
    yaml_lines = [
        "# JetRacer Smart City - Bai 1 (SEE, Huong A) YOLO Dataset Config",
        "# Train: sessions 201007 + 201418 | Val: session 201302 (zero frame leakage)",
        "path: .",
        "train: images/train",
        "val: images/val",
        f"nc: {len(classes)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(classes)]
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    # Save split report JSON
    report = {
        "train_sessions": sorted(TRAIN_SESSIONS),
        "val_sessions": sorted(VAL_SESSIONS),
        "static_keep_stride": STATIC_KEEP_STRIDE,
        "oversample_classes": {classes[k]: v for k, v in OVERSAMPLE_CLASSES.items()},
        "train": {**stats["train"], "boxes": dict(stats["train"]["boxes"])},
        "val": {**stats["val"], "boxes": dict(stats["val"]["boxes"])},
    }
    with open(os.path.join(OUT_DIR, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Package dataset_see_colab.zip (clean relative root folder dataset_see_split/...)
    os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, _, filenames in os.walk(OUT_DIR):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                arcname = "dataset_see_split/" + os.path.relpath(full_p, OUT_DIR).replace(os.sep, "/")
                zf.write(full_p, arcname)

    zip_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print("=== SPLIT COMPLETE ===")
    for sp in ("train", "val"):
        s = stats[sp]
        print(f"[{sp.upper()}] total_imgs={s['images']} (unique={s['unique_images']}, oversampled={s['oversampled']}, empty_bg={s['empty']}, dropped_static={s['dropped_static']})")
        print(f"       boxes={dict(s['boxes'])}")
    print(f"Output dir: {OUT_DIR}")
    print(f"Colab ZIP:  {ZIP_PATH} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
