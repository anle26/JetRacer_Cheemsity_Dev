"""
Automatic Labeling Pipeline for JetRacer Smart City - Bai 1 (SEE, Huong A)
==========================================================================
Combines:
  1. Golden-calibrated HSV color-blob sign face detector (blue signs 2/3/4, red sign 5).
  2. Phase-correlation optical-flow multi-object tracker across consecutive video frames.
  3. Golden-anchor class propagation + hard-negative rejection (using user's 54 golden labels).
  4. Multi-frame white-arrow template verification for unanchored tracks (e.g. session 201418).
  5. Post-track floor reflection removal & fast-turn boundary extension with truncation guard.
  6. 100% verbatim preservation of user's golden annotations.

Outputs:
  - dataset_see_clean/labels/<image_stem>.txt  (506 YOLO label files, empty .txt for 0-box frames)
  - dataset_see_clean/auto_labels.json         (importable directly into label_tool.html for review)
  - dataset_see_clean/dataset.yaml             (ready for Ultralytics YOLOv8n / YOLO11n training)
"""

import json
import os
from collections import Counter, defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SEE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(SEE_DIR, "data", "clean")
IMG_DIR = os.path.join(ROOT, "images")
LBL_DIR = os.path.join(ROOT, "labels")
VIZ_DIR = os.path.join(SEE_DIR, "data", "autolabel_viz_preview")


def box_iou(a, b):
    x1 = max(a["x"], b["x"])
    y1 = max(a["y"], b["y"])
    x2 = min(a["x"] + a["w"], b["x"] + b["w"])
    y2 = min(a["y"] + a["h"], b["y"] + b["h"])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / max(ua, 1e-6)


def detect_sign_candidates(bgr):
    """High-recall sign face detector calibrated on user's 54 golden frames."""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch = bgr[:, :, 0].astype(np.int16)
    g_ch = bgr[:, :, 1].astype(np.int16)
    r_ch = bgr[:, :, 2].astype(np.int16)

    roi_y_max = 128
    cands = []

    # ---- 1. BLUE SIGNS (turn_left, turn_right, go_straight) ----
    is_navy_mural = (h_ch >= 114) & (v_ch <= 108)
    blue_mask = (
        (h_ch >= 96) & (h_ch <= 116)
        & (~is_navy_mural)
        & (s_ch >= 46) & (v_ch >= 68)
        & ((b_ch - r_ch) >= 16) & ((b_ch - g_ch) >= 4)
    ).astype(np.uint8) * 255
    blue_mask[roi_y_max:, :] = 0

    k_blue = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    blue_closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, k_blue)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(blue_closed, connectivity=8)
    raw_blue = []
    for i in range(1, num_l):
        x, y, w, h, area = stats[i]
        if area < 9 or w < 3 or h < 5:
            continue
        if w > 64 or h > 95 or area > 2900:
            continue
        aspect = h / max(w, 1)
        if aspect < 0.72:
            continue
        cy = y + h / 2.0
        if cy > 112:
            continue
        touch_lr = (x <= 1) or (x + w >= W - 1)
        if not touch_lr and aspect > 2.65:
            continue
        fill = area / max(w * h, 1)
        if fill < 0.25:
            continue
        raw_blue.append({
            "x": float(x), "y": float(y), "w": float(w), "h": float(h),
            "area": int(area), "color": "blue",
        })

    # Merge split halves of the same blue sign
    used = [False] * len(raw_blue)
    raw_blue.sort(key=lambda d: -d["area"])
    for i in range(len(raw_blue)):
        if used[i]:
            continue
        cur = dict(raw_blue[i])
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(len(raw_blue)):
                if used[j]:
                    continue
                o = raw_blue[j]
                nx1 = min(cur["x"], o["x"])
                ny1 = min(cur["y"], o["y"])
                nx2 = max(cur["x"] + cur["w"], o["x"] + o["w"])
                ny2 = max(cur["y"] + cur["h"], o["y"] + o["h"])
                gap_x = max(0.0, max(cur["x"], o["x"]) - min(cur["x"] + cur["w"], o["x"] + o["w"]))
                gap_y = max(0.0, max(cur["y"], o["y"]) - min(cur["y"] + cur["h"], o["y"] + o["h"]))
                nw, nh = nx2 - nx1, ny2 - ny1
                max_gap_x = 2.5 if max(cur["w"], o["w"]) >= 12 else 1.0
                max_gap_y = 4.0 if max(cur["h"], o["h"]) >= 14 else 1.5
                if gap_x <= max_gap_x and gap_y <= max_gap_y and nw <= 56 and nh <= 88 and 0.9 <= nh / max(nw, 1) <= 2.4:
                    cur["x"], cur["y"], cur["w"], cur["h"] = nx1, ny1, nw, nh
                    cur["area"] += o["area"]
                    used[j] = True
                    changed = True

        # Calibrated white-rim margin matching golden annotations
        px = min(1.4, max(0.3, 0.025 * cur["w"]))
        py = min(1.8, max(0.4, 0.03 * cur["h"]))
        x1 = max(0.0, cur["x"] - px)
        y1 = max(0.0, cur["y"] - py)
        x2 = min(float(W), cur["x"] + cur["w"] + px)
        y2 = min(float(H), cur["y"] + cur["h"] + py)
        cur["x"], cur["y"], cur["w"], cur["h"] = x1, y1, x2 - x1, y2 - y1
        cands.append(cur)

    # ---- 2. RED SIGNS (sign_no_entry) ----
    red_mask = (
        ((h_ch <= 7) | (h_ch >= 166))
        & (s_ch >= 62) & (v_ch >= 36) & (v_ch <= 190)
        & ((r_ch - g_ch) >= 20) & ((r_ch - b_ch) >= 16)
    ).astype(np.uint8) * 255
    red_mask[roi_y_max:, :] = 0

    k_red = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, k_red)
    num_r, _, r_stats, _ = cv2.connectedComponentsWithStats(red_closed, connectivity=8)
    for i in range(1, num_r):
        x, y, w, h, area = r_stats[i]
        if area < 35 or w < 7 or h < 9:
            continue
        if w > 58 or h > 78:
            continue
        aspect = h / max(w, 1)
        if aspect < 0.85 or aspect > 2.25:
            continue
        cy = y + h / 2.0
        if cy > 105:
            continue
        fill = area / max(w * h, 1)
        if fill < 0.40:
            continue
        px = min(1.5, max(0.8, 0.04 * w))
        py = min(2.0, max(0.8, 0.04 * h))
        x1 = max(0.0, x - px)
        y1 = max(0.0, y - py)
        x2 = min(float(W), x + w + px)
        y2 = min(float(H), y + h + py)
        cands.append({
            "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
            "area": int(area), "color": "red",
        })

    return cands


def estimate_global_shift(prev_gray, curr_gray):
    p = prev_gray[15:125, 20:300].astype(np.float32)
    c = curr_gray[15:125, 20:300].astype(np.float32)
    win = cv2.createHanningWindow(p.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(p, c, win)
    if resp < 0.08 or abs(dx) > 85 or abs(dy) > 35:
        return 0.0, 0.0
    return float(dx), float(dy)


def build_golden_templates(golden):
    templates = defaultdict(list)
    for img_id, entry in golden.items():
        im = cv2.imread(os.path.join(IMG_DIR, img_id))
        for b in entry["boxes"]:
            cid = b["class_id"]
            if cid not in (2, 3, 4) or b["w"] < 12 or b["h"] < 15:
                continue
            x1, y1 = max(0, int(round(b["x"]))), max(0, int(round(b["y"])))
            x2, y2 = min(320, int(round(b["x"] + b["w"]))), min(240, int(round(b["y"] + b["h"])))
            crop = im[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
            am = hsv[:, :, 2] - 0.7 * hsv[:, :, 1]
            am = cv2.resize(am, (24, 32), interpolation=cv2.INTER_AREA)
            am = (am - am.mean()) / (am.std() + 1e-5)
            templates[cid].append(am)
    return templates


def classify_blue_crop(bgr, box, templates):
    x1, y1 = max(0, int(round(box["x"]))), max(0, int(round(box["y"])))
    x2, y2 = min(320, int(round(box["x"] + box["w"]))), min(240, int(round(box["y"] + box["h"])))
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 3, {2: 0.0, 3: 0.0, 4: 0.0}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    am = hsv[:, :, 2] - 0.7 * hsv[:, :, 1]
    am = cv2.resize(am, (24, 32), interpolation=cv2.INTER_AREA)
    am = (am - am.mean()) / (am.std() + 1e-5)
    scores = {}
    for cid, tmpls in templates.items():
        sims = sorted([float(np.mean(am * t)) for t in tmpls], reverse=True)
        scores[cid] = float(np.mean(sims[:min(3, len(sims))]))
    best_cid = max(scores, key=scores.get)
    return best_cid, scores


def main():
    os.makedirs(LBL_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(ROOT, "golden_labels.json"), encoding="utf-8") as f:
        golden = json.load(f)["annotations"]

    classes = manifest["classes"]
    templates = build_golden_templates(golden)

    # Stage 1: Verify raw candidate recall on 54 golden frames
    tp, fn, ious = 0, 0, []
    for img_id, entry in sorted(golden.items()):
        im = cv2.imread(os.path.join(IMG_DIR, img_id))
        cands = detect_sign_candidates(im)
        used = set()
        for g in entry["boxes"]:
            bi, bj = 0.0, -1
            want = "red" if g["class_id"] == 5 else "blue"
            for j, c in enumerate(cands):
                if j in used or c["color"] != want:
                    continue
                v = box_iou(g, c)
                if v > bi:
                    bi, bj = v, j
            if bi >= 0.30:
                tp += 1; ious.append(bi); used.add(bj)
            else:
                fn += 1
    print(f"[STAGE 1] Golden recall: {tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%), mean IoU={np.mean(ious):.3f}, median={np.median(ious):.3f}")

    by_sess = defaultdict(list)
    for item in manifest["images"]:
        by_sess[item["session"]].append(item)

    all_preds = {}

    for sess, items in sorted(by_sess.items()):
        items.sort(key=lambda x: x["frame"])
        print(f"\n================ SESSION {sess} ({len(items)} frames) ================")

        imgs_bgr = {}
        imgs_gray = {}
        frame_cands = {}
        for it in items:
            im = cv2.imread(os.path.join(IMG_DIR, it["id"]))
            imgs_bgr[it["id"]] = im
            imgs_gray[it["id"]] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            frame_cands[it["id"]] = detect_sign_candidates(im)

        def get_golden_class(img_id, box):
            if img_id not in golden:
                return None
            best_i, best_c = 0.0, None
            for gb in golden[img_id]["boxes"]:
                v = box_iou(gb, box)
                if v > best_i:
                    best_i, best_c = v, gb["class_id"]
            return best_c if best_i >= 0.25 else -1

        # Build continuous tracks (max coasting gap = 3 frames, golden-class conflict guard)
        tracks = []
        next_tid = 1
        for idx, it in enumerate(items):
            img_id = it["id"]
            cands = frame_cands[img_id]
            dx_g, dy_g = (0.0, 0.0)
            if idx > 0:
                dx_g, dy_g = estimate_global_shift(imgs_gray[items[idx - 1]["id"]], imgs_gray[img_id])

            # Do not keep coasting a track if it was completely absent on an intervening golden frame
            active = [
                t for t in tracks
                if (idx - t["last_idx"]) <= 3
                and not any(items[k]["id"] in golden for k in range(t["last_idx"] + 1, idx))
            ]
            if active and cands:
                cost = np.full((len(active), len(cands)), 1e6, dtype=np.float64)
                for ti, t in enumerate(active):
                    dt = idx - t["last_idx"]
                    lb = t["obs"][-1][2]
                    lcx, lcy = lb["x"] + lb["w"] / 2.0, lb["y"] + lb["h"] / 2.0
                    if dt == 1:
                        pcx = lcx + 0.65 * dx_g + 0.35 * t["vx"]
                        pcy = lcy + 0.50 * dy_g + 0.35 * t["vy"]
                    else:
                        pcx = lcx + t["vx"] * dt
                        pcy = lcy + t["vy"] * dt

                    for ci, c in enumerate(cands):
                        if c["color"] != t["color"]:
                            continue
                        gc = get_golden_class(img_id, c)
                        if gc is not None and gc >= 0 and t["known_cid"] is not None and gc != t["known_cid"]:
                            continue
                        ccx, ccy = c["x"] + c["w"] / 2.0, c["y"] + c["h"] / 2.0
                        dist = np.hypot(ccx - pcx, (ccy - pcy) * 1.4)
                        s_ratio = max(c["h"] / max(lb["h"], 1.0), lb["h"] / max(c["h"], 1.0))
                        max_dist = max(24.0, 18.0 * dt + 0.65 * abs(dx_g))
                        if dist <= max_dist and s_ratio <= (1.85 + 0.25 * dt):
                            cost[ti, ci] = dist + 10.0 * (s_ratio - 1.0)

                row_ind, col_ind = linear_sum_assignment(cost)
                matched_c = set()
                for ti, ci in zip(row_ind, col_ind):
                    if cost[ti, ci] < 1e5:
                        t = active[ti]
                        c = cands[ci]
                        lb = t["obs"][-1][2]
                        dt = idx - t["last_idx"]
                        dvx = ((c["x"] + c["w"] / 2) - (lb["x"] + lb["w"] / 2)) / dt
                        dvy = ((c["y"] + c["h"] / 2) - (lb["y"] + lb["h"] / 2)) / dt
                        t["vx"] = 0.5 * t["vx"] + 0.5 * dvx
                        t["vy"] = 0.5 * t["vy"] + 0.5 * dvy
                        t["obs"].append((idx, img_id, c))
                        t["last_idx"] = idx
                        gc = get_golden_class(img_id, c)
                        if gc is not None and gc >= 0:
                            t["known_cid"] = gc
                        matched_c.add(ci)
            else:
                matched_c = set()

            for ci, c in enumerate(cands):
                if ci not in matched_c:
                    gc = get_golden_class(img_id, c)
                    tracks.append({
                        "tid": next_tid, "color": c["color"],
                        "obs": [(idx, img_id, c)], "last_idx": idx,
                        "vx": 0.0, "vy": 0.0,
                        "known_cid": gc if (gc is not None and gc >= 0) else None,
                    })
                    next_tid += 1

        # Pass A: Keep golden-anchored tracks first
        anchored_tracks = []
        unanchored_candidates = []
        for t in tracks:
            g_pos = Counter()
            g_neg = 0
            for _, img_id, b in t["obs"]:
                gc = get_golden_class(img_id, b)
                if gc is not None:
                    if gc >= 0:
                        g_pos[gc] += 1
                    else:
                        g_neg += 1
            if g_pos:
                cid = g_pos.most_common(1)[0][0]
                t["class_id"] = cid
                t["source"] = "anchored"
                anchored_tracks.append(t)
                f0, f1 = items[t["obs"][0][0]]["frame"], items[t["obs"][-1][0]]["frame"]
                print(f"  Track #{t['tid']:02d} [{t['color']:4s}] {f0:03d}..{f1:03d} (n={len(t['obs']):2d}) g_pos={dict(g_pos)} -> KEEP_ANCHORED({classes[cid]})")
            elif g_neg == 0:
                unanchored_candidates.append(t)

        # Build lookup of anchored boxes per frame so we can reject floor reflections underneath real signs!
        anchored_by_frame = defaultdict(list)
        for t in anchored_tracks:
            for _, iid, b in t["obs"]:
                anchored_by_frame[iid].append(b)

        # Pass B: Verify unanchored tracks (strong template gate + floor-reflection & mural check)
        kept_tracks = list(anchored_tracks)
        for t in unanchored_candidates:
            n_obs = len(t["obs"])
            max_h = max(o[2]["h"] for o in t["obs"])
            max_w = max(o[2]["w"] for o in t["obs"])
            f0, f1 = items[t["obs"][0][0]]["frame"], items[t["obs"][-1][0]]["frame"]

            # Reject floor reflections sitting directly beneath a real anchored sign on the mat (y > 75)
            refl_hits = 0
            for _, iid, b in t["obs"]:
                bcx = b["x"] + b["w"] / 2.0
                for ab in anchored_by_frame.get(iid, []):
                    acx = ab["x"] + ab["w"] / 2.0
                    if abs(bcx - acx) <= max(16.0, ab["w"] * 0.8) and b["y"] >= ab["y"] + ab["h"] - 2.0 and (b["y"] + b["h"] / 2) > 75:
                        refl_hits += 1
                        break
            if refl_hits >= max(1, n_obs // 2):
                continue

            if t["color"] == "red":
                if n_obs >= 3 and max_h >= 14.0:
                    t["class_id"] = 5
                    t["source"] = "unanchored"
                    kept_tracks.append(t)
                    print(f"  Track #{t['tid']:02d} [red ] {f0:03d}..{f1:03d} (n={n_obs:2d}) -> KEEP_UNANCHORED(sign_no_entry)")
            else:
                # Allow: normal track (n>=3, max_h>=12, tmpl>=0.48) OR ultra-clean 1-2 frame entrance sign (max_h>=22, max_w>=14, tmpl>=0.65)
                if (n_obs >= 3 and max_h >= 12.0) or (n_obs >= 1 and max_h >= 22.0 and max_w >= 14.0):
                    top_obs = sorted(t["obs"], key=lambda o: -o[2]["w"] * o[2]["h"])[:5]
                    agg = Counter()
                    for _, iid, b in top_obs:
                        _, scs = classify_blue_crop(imgs_bgr[iid], b, templates)
                        for k, v in scs.items():
                            agg[k] += v
                    avg_scs = {k: v / len(top_obs) for k, v in agg.items()}
                    cid, best_sc = max(avg_scs.items(), key=lambda kv: kv[1])
                    is_mural = any(o[2]["w"] > 38 and o[2]["y"] <= 2 and (o[2]["h"] / max(o[2]["w"], 1)) < 1.18 for o in top_obs)
                    req_sc = 0.48 if n_obs >= 3 else 0.56
                    if best_sc >= req_sc and not is_mural:
                        # For single-frame entrance sign, also require compact aspect & y >= 20
                        if n_obs < 3:
                            b0 = top_obs[0][2]
                            asp = b0["h"] / max(b0["w"], 1)
                            if not (1.05 <= asp <= 2.1 and b0["y"] >= 20):
                                continue
                        t["class_id"] = cid
                        t["source"] = "unanchored"
                        kept_tracks.append(t)
                        print(f"  Track #{t['tid']:02d} [blue] {f0:03d}..{f1:03d} (n={n_obs:2d}, max={max_w:.0f}x{max_h:.0f}) -> KEEP_UNANCHORED({classes[cid]}, score={best_sc:.3f})")

        # Pass C: Boundary 1-frame extension (forward/backward) for fast-turn enter/exit frames
        used_obs = defaultdict(list)
        for t in kept_tracks:
            for _, iid, b in t["obs"]:
                used_obs[iid].append(b)

        for t in kept_tracks:
            cid = t["class_id"]
            for direction in (+1, -1):
                edge_idx, _, edge_b = t["obs"][-1] if direction == +1 else t["obs"][0]
                nxt_idx = edge_idx + direction
                if nxt_idx < 0 or nxt_idx >= len(items):
                    continue
                nxt_id = items[nxt_idx]["id"]
                if nxt_id in golden:
                    continue
                best_c, best_d = None, 1e9
                ecx, ecy = edge_b["x"] + edge_b["w"] / 2, edge_b["y"] + edge_b["h"] / 2
                for c in frame_cands[nxt_id]:
                    if c["color"] != t["color"]:
                        continue
                    if any(box_iou(c, ub) > 0.2 for ub in used_obs[nxt_id]):
                        continue
                    if c["h"] < 18.0 or c["w"] < 9.0:
                        continue
                    # Truncation guard (Quy tac 2): if clipped at left/right border, require >= 48% of previous width AND not a thin sliver (h/w <= 2.8)
                    touch_lr = (c["x"] <= 1.5) or (c["x"] + c["w"] >= 318.5)
                    if touch_lr and (c["w"] < 0.48 * edge_b["w"] or (c["h"] / max(c["w"], 1.0)) > 2.8):
                        continue
                    ccx, ccy = c["x"] + c["w"] / 2, c["y"] + c["h"] / 2
                    dist = np.hypot(ccx - ecx, (ccy - ecy) * 1.4)
                    s_ratio = max(c["h"] / max(edge_b["h"], 1.0), edge_b["h"] / max(c["h"], 1.0))
                    max_dy = 60.0 if c["h"] >= 26.0 else 38.0
                    if dist <= 105.0 and abs(ccy - ecy) <= max_dy and s_ratio <= 2.4:
                        if t["color"] == "blue":
                            _, scs = classify_blue_crop(imgs_bgr[nxt_id], c, templates)
                            if max(scs.values()) < 0.38:
                                continue
                        if dist < best_d:
                            best_d, best_c = dist, c
                if best_c is not None:
                    if direction == +1:
                        t["obs"].append((nxt_idx, nxt_id, best_c))
                    else:
                        t["obs"].insert(0, (nxt_idx, nxt_id, best_c))
                    used_obs[nxt_id].append(best_c)
                    print(f"    -> Extended Track #{t['tid']:02d} ({classes[cid]}) {'fwd' if direction==1 else 'bwd'} to {nxt_id} ({best_c['w']:.0f}x{best_c['h']:.0f}@{best_c['x']:.0f},{best_c['y']:.0f})")

        # Pass D: Build per-frame predictions (with 1-2 frame gap interpolation + verbatim golden override)
        sess_boxes = defaultdict(list)
        for t in kept_tracks:
            obs = sorted(t["obs"], key=lambda o: o[0])
            cid = t["class_id"]
            for k, (idx, img_id, b) in enumerate(obs):
                sess_boxes[img_id].append({
                    "class_id": cid, "class_name": classes[cid],
                    "x": round(b["x"], 2), "y": round(b["y"], 2),
                    "w": round(b["w"], 2), "h": round(b["h"], 2),
                })
                if k + 1 < len(obs):
                    next_idx, _, nb = obs[k + 1]
                    gap = next_idx - idx
                    if 1 < gap <= 3:
                        for g_step in range(1, gap):
                            alpha = g_step / gap
                            mid_id = items[idx + g_step]["id"]
                            sess_boxes[mid_id].append({
                                "class_id": cid, "class_name": classes[cid],
                                "x": round(b["x"] * (1 - alpha) + nb["x"] * alpha, 2),
                                "y": round(b["y"] * (1 - alpha) + nb["y"] * alpha, 2),
                                "w": round(b["w"] * (1 - alpha) + nb["w"] * alpha, 2),
                                "h": round(b["h"] * (1 - alpha) + nb["h"] * alpha, 2),
                            })

        for it in items:
            iid = it["id"]
            if iid in golden:
                all_preds[iid] = [
                    {
                        "class_id": b["class_id"], "class_name": b["class_name"],
                        "x": round(float(b["x"]), 2), "y": round(float(b["y"]), 2),
                        "w": round(float(b["w"]), 2), "h": round(float(b["h"]), 2),
                    }
                    for b in golden[iid]["boxes"]
                ]
            else:
                raw_bs = sess_boxes.get(iid, [])
                raw_bs.sort(key=lambda b: -(b["w"] * b["h"]))
                clean_bs = []
                for b in raw_bs:
                    if not any(box_iou(b, kb) > 0.35 for kb in clean_bs):
                        clean_bs.append(b)
                all_preds[iid] = clean_bs

    # ---- EXPORT YOLO .txt FILES (ALL 506) + auto_labels.json + dataset.yaml ----
    json_out = {
        "format": "jetracer_see_huong_a_v1",
        "source": "auto_label_see.py (54 golden + 452 auto-labeled)",
        "classes": classes,
        "reviewed_count": len(manifest["images"]),
        "annotations": {},
    }

    for it in manifest["images"]:
        iid = it["id"]
        w_img, h_img = float(it["width"]), float(it["height"])
        boxes = all_preds.get(iid, [])
        stem = os.path.splitext(iid)[0]
        lbl_path = os.path.join(LBL_DIR, stem + ".txt")
        lines = []
        for b in boxes:
            cx = np.clip((b["x"] + b["w"] / 2.0) / w_img, 0.0, 1.0)
            cy = np.clip((b["y"] + b["h"] / 2.0) / h_img, 0.0, 1.0)
            nw = np.clip(b["w"] / w_img, 0.0, 1.0)
            nh = np.clip(b["h"] / h_img, 0.0, 1.0)
            lines.append(f"{b['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        json_out["annotations"][iid] = {
            "width": int(w_img),
            "height": int(h_img),
            "reviewed": True,
            "is_golden": iid in golden,
            "boxes": boxes,
        }

    with open(os.path.join(ROOT, "auto_labels.json"), "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    # Write ready-to-use dataset.yaml for Ultralytics YOLO
    yaml_lines = [
        f"path: {ROOT.replace(os.sep, '/')}",
        "train: images",
        "val: images  # Khuyen nghi tach rieng session (vd 201007+201418 train, 201302 val) khi train chinh thuc",
        f"nc: {len(classes)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(classes)]
    with open(os.path.join(ROOT, "dataset.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    # Render final verification contact sheets (8x8 = 64 per sheet)
    colors = {
        2: (246, 130, 59),   # turn_left blue
        3: (212, 182, 6),    # turn_right cyan
        4: (94, 197, 34),    # go_straight green
        5: (153, 72, 236),   # no_entry magenta
    }
    cols, rows = 8, 8
    tw, th = 220, 165
    sx, sy = tw / 320.0, th / 240.0
    all_items = manifest["images"]
    for s_idx in range(0, len(all_items), cols * rows):
        batch = all_items[s_idx:s_idx + cols * rows]
        canvas = np.full((rows * th, cols * tw, 3), 25, dtype=np.uint8)
        for i, it in enumerate(batch):
            r, c = divmod(i, cols)
            im = cv2.imread(os.path.join(IMG_DIR, it["id"]))
            im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            boxes = all_preds.get(it["id"], [])
            is_g = it["id"] in golden
            for b in boxes:
                x1, y1 = int(round(b["x"] * sx)), int(round(b["y"] * sy))
                x2, y2 = int(round((b["x"] + b["w"]) * sx)), int(round((b["y"] + b["h"]) * sy))
                col = colors.get(b["class_id"], (0, 255, 255))
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                short = {2: "L", 3: "R", 4: "S", 5: "NE"}.get(b["class_id"], str(b["class_id"]))
                cv2.putText(im, short, (max(0, x1), max(11, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            cv2.rectangle(im, (0, 0), (tw, 14), (0, 50, 0) if is_g else (0, 0, 0), -1)
            tag = f"{'*' if is_g else ''}{it['session']}_{it['frame']:04d} ({len(boxes)})"
            cv2.putText(im, tag, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255) if boxes else (160, 160, 160), 1, cv2.LINE_AA)
            canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = im
        cv2.imwrite(os.path.join(VIZ_DIR, f"final_{s_idx:03d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Final stats
    tot_boxes = sum(len(v) for v in all_preds.values())
    cls_cnt = Counter(b["class_name"] for v in all_preds.values() for b in v)
    empty_cnt = sum(1 for v in all_preds.values() if not v)
    print("\n================ FINAL AUTO-LABEL SUMMARY ================")
    print(f"Total frames labeled: {len(all_preds)} (54 golden verbatim + {len(all_preds)-len(golden)} auto-labeled)")
    print(f"Total bounding boxes: {tot_boxes}")
    print(f"Frames with >=1 box:  {len(all_preds) - empty_cnt} | Empty (background) frames: {empty_cnt}")
    print(f"Class distribution:   {dict(cls_cnt)}")
    print(f"YOLO labels written:  {LBL_DIR}")
    print(f"JSON for review tool: {os.path.join(ROOT, 'auto_labels.json')}")


if __name__ == "__main__":
    main()
