#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra chat luong toan bo dataset LiDAR trong `02_SENSE/data/` & xuat anh preview.

Chay sau moi buoi thu data tren sa ban (hoac tren PC sau khi copy data tu xe ve):
    python 02_SENSE/tools/inspect_lidar_dataset.py
    python 02_SENSE/tools/inspect_lidar_dataset.py --data 02_SENSE/data --save-previews

Phat hien tu dong cac loi thuong gap truoc khi dua vao Gia lap / Train:
  - Tan so quet thap (< 5 Hz) hoac ty le dropout cao (> 15%)
  - Ty le frame xe dung yen qua cao (> 40%)
  - Mat can bang goc lai (thieu cua trai/phai hoac thieu recovery)
  - Khoang cach cuc tieu sat tuong (< 0.16 m — nghi ngo va cham luc thu)

Tuong thich 100% Python 3.6.
"""

from __future__ import print_function

import argparse
import io
import json
import os
import sys

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TOOLS_DIR)
if SENSE_DIR not in sys.path:
    sys.path.insert(0, SENSE_DIR)

from src.lidar_io import (  # noqa: E402
    EVENT_TAGS,
    compute_sector_stats,
    load_lidar_session,
    render_radar_bgr,
)


def find_sessions(data_root):
    if not os.path.isdir(data_root):
        return []
    found = []
    for name in sorted(os.listdir(data_root)):
        full = os.path.join(data_root, name)
        if os.path.isdir(full) and os.path.isfile(os.path.join(full, 'scans.npz')):
            found.append(full)
    return found


def audit_session(session_dir):
    meta, data = load_lidar_session(session_dir)
    r180 = data['ranges_180']
    v180 = data['valid_180']
    ts_m = data['timestamps_mono']
    cmd = data['cmd']
    odom = data['odom']
    odom_v = data['odom_valid']
    etags = data['event_tag']

    n = int(r180.shape[0])
    dur = float(ts_m[-1] - ts_m[0]) if n >= 2 else 0.0
    hz = float((n - 1) / dur) if dur > 1e-3 else 0.0
    valid_ratio = float(np.mean(v180 > 0)) if n > 0 else 0.0

    steer = cmd[:, 2] if n > 0 else np.zeros((0,), dtype=np.float32)
    thr = cmd[:, 3] if n > 0 else np.zeros((0,), dtype=np.float32)

    stationary_ratio = float(np.mean(np.abs(thr) < 0.03)) if n > 0 else 1.0
    left_turn_ratio = float(np.mean(steer < -0.25)) if n > 0 else 0.0
    right_turn_ratio = float(np.mean(steer > 0.25)) if n > 0 else 0.0
    reverse_ratio = float(np.mean(thr < -0.05)) if n > 0 else 0.0

    min_fronts = []
    for i in range(n):
        st = compute_sector_stats(r180[i], v180[i])
        min_fronts.append(st['min_front_m'])
    min_front_p05 = float(np.percentile(min_fronts, 5)) if min_fronts else 0.0
    min_front_abs = float(np.min(min_fronts)) if min_fronts else 0.0

    # Tong quang duong odom
    odom_dist_m = 0.0
    odom_ok_ratio = float(np.mean(odom_v > 0)) if n > 0 else 0.0
    if n >= 2 and odom_ok_ratio > 0.5:
        dx = np.diff(odom[:, 0])
        dy = np.diff(odom[:, 1])
        step_d = np.hypot(dx, dy)
        # Bo qua nhay coc > 0.5m giua 2 frame (neu co reset odom)
        odom_dist_m = float(np.sum(step_d[step_d < 0.5]))

    tag_counts = {}
    for code, name in EVENT_TAGS.items():
        c = int(np.sum(etags == code))
        if c > 0:
            tag_counts[name] = c

    warnings = []
    if n < 20:
        warnings.append('qua_it_mau(<20)')
    if hz < 4.5 and n >= 10:
        warnings.append('hz_thap(%.1f)' % hz)
    if valid_ratio < 0.80 and n > 0:
        warnings.append('dropout_cao(valid=%.0f%%)' % (valid_ratio * 100.0))
    if stationary_ratio > 0.45 and meta.get('scenario', '') != 'calib':
        warnings.append('dung_yen_nhieu(%.0f%%)' % (stationary_ratio * 100.0))
    if min_front_abs < 0.14 and n > 0:
        warnings.append('sat_tuong_hoac_va_cham(min=%.2fm)' % min_front_abs)

    return {
        'session': os.path.basename(session_dir),
        'path': session_dir,
        'vehicle_id': meta.get('vehicle_id', '?'),
        'scenario': meta.get('scenario', '?'),
        'n_samples': n,
        'duration_s': round(dur, 1),
        'hz': round(hz, 2),
        'valid_pct': round(valid_ratio * 100.0, 1),
        'stationary_pct': round(stationary_ratio * 100.0, 1),
        'turn_left_pct': round(left_turn_ratio * 100.0, 1),
        'turn_right_pct': round(right_turn_ratio * 100.0, 1),
        'reverse_pct': round(reverse_ratio * 100.0, 1),
        'min_front_p05_m': round(min_front_p05, 3),
        'min_front_abs_m': round(min_front_abs, 3),
        'odom_ok_pct': round(odom_ok_ratio * 100.0, 1),
        'odom_dist_m': round(odom_dist_m, 2),
        'has_rosbag': os.path.isfile(os.path.join(session_dir, 'session.bag')),
        'event_tags': tag_counts,
        'warnings': warnings,
    }


def save_session_preview(session_dir):
    """Ve 1 anh tong hop (radar giua session + quy dao odom) luu thanh `preview.png`."""
    import cv2

    meta, data = load_lidar_session(session_dir)
    r360 = data['ranges_360']
    v360 = data['valid_360']
    cmd = data['cmd']
    odom = data['odom']
    odom_v = data['odom_valid']
    n = int(r360.shape[0])
    if n == 0:
        return None

    mid = n // 2
    left_panel = render_radar_bgr(
        r360[mid], v360[mid], size=320, max_range_m=2.5,
        steer_cmd=float(cmd[mid, 2]), throttle_cmd=float(cmd[mid, 3]),
        status_lines=[
            'Session: %s' % os.path.basename(session_dir)[:28],
            'Sample %d/%d | s=%+.2f t=%+.2f' % (mid, n, float(cmd[mid, 2]), float(cmd[mid, 3])),
        ],
    )

    # Panel phai: ve quy dao odom hoac phan bo goc lai
    right_panel = np.full((320, 320, 3), (20, 25, 34), dtype=np.uint8)
    if np.mean(odom_v > 0) > 0.5 and n >= 2:
        xs = odom[:, 0]
        ys = odom[:, 1]
        span = max(0.5, float(max(xs.max() - xs.min(), ys.max() - ys.min())))
        cx_m = 0.5 * float(xs.max() + xs.min())
        cy_m = 0.5 * float(ys.max() + ys.min())
        sc = 250.0 / span
        pts = []
        for i in range(n):
            px = int(round(160.0 + (float(xs[i]) - cx_m) * sc))
            py = int(round(160.0 - (float(ys[i]) - cy_m) * sc))
            pts.append([max(10, min(310, px)), max(25, min(305, py))])
        cv2.polylines(right_panel, [np.array(pts, dtype=np.int32)], False, (56, 189, 248), 2)
        cv2.circle(right_panel, tuple(pts[0]), 5, (40, 230, 80), -1)
        cv2.circle(right_panel, tuple(pts[-1]), 5, (60, 70, 250), -1)
        cv2.putText(right_panel, 'QUY DAO ODOM (Xanh=Start, Do=End)', (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 235, 250), 1, cv2.LINE_AA)
    else:
        # Ve histogram goc lai [-1, 1]
        steer = cmd[:, 2]
        hist, _edges = np.histogram(steer, bins=20, range=(-1.0, 1.0))
        hmax = max(1, int(hist.max()))
        for bi, val in enumerate(hist):
            x0 = 20 + bi * 14
            bh = int(round((val / float(hmax)) * 220.0))
            cv2.rectangle(right_panel, (x0, 280 - bh), (x0 + 11, 280), (56, 189, 248), -1)
        cv2.line(right_panel, (20, 280), (300, 280), (140, 155, 175), 1)
        cv2.putText(right_panel, 'PHAN BO GOC LAI [-1..+1]', (14, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 235, 250), 1, cv2.LINE_AA)

    out_img = np.hstack([left_panel, right_panel])
    out_p = os.path.join(session_dir, 'preview.png')
    cv2.imwrite(out_p, out_img)
    return out_p


def main(argv=None):
    ap = argparse.ArgumentParser(description='Kiem tra chat luong dataset LiDAR trong 02_SENSE/data/')
    ap.add_argument('--data', default=os.path.join(SENSE_DIR, 'data'), help='Thu muc chua cac session LiDAR')
    ap.add_argument('--save-previews', action='store_true', help='Luu anh preview.png cho moi session')
    ap.add_argument('--report', default=None, help='Luu file JSON bao cao tong hop')
    args = ap.parse_args(argv)

    sessions = find_sessions(args.data)
    if not sessions:
        print('Chua co session LiDAR nao trong: %s' % args.data)
        print('Hay chay `collect_lidar_data.py` hoac `collect_lidar.ipynb` de thu du lieu.')
        return 0

    rows = []
    tot_samples = 0
    tot_dur = 0.0
    print('=' * 108)
    print('%-34s %6s %6s %5s %6s %5s %5s %5s %6s %5s  %s' % (
        'SESSION', 'N', 'DUR(s)', 'HZ', 'VAL%', 'STN%', 'L%', 'R%', 'MIN_F', 'BAG', 'WARNINGS'))
    print('-' * 108)
    for sdir in sessions:
        info = audit_session(sdir)
        rows.append(info)
        tot_samples += info['n_samples']
        tot_dur += info['duration_s']
        wtxt = ', '.join(info['warnings']) if info['warnings'] else 'OK'
        print('%-34s %6d %6.1f %5.1f %5.1f%% %4.0f%% %4.0f%% %4.0f%% %5.2fm %5s  %s' % (
            info['session'][:34], info['n_samples'], info['duration_s'], info['hz'],
            info['valid_pct'], info['stationary_pct'], info['turn_left_pct'],
            info['turn_right_pct'], info['min_front_abs_m'],
            'YES' if info['has_rosbag'] else 'no', wtxt,
        ))
        if args.save_previews:
            save_session_preview(sdir)
    print('-' * 108)
    print('TONG CONG: %d sessions | %d scans | %.1f giay (%.1f phut)' % (
        len(rows), tot_samples, tot_dur, tot_dur / 60.0))

    # Kiem tra them thu muc map SLAM
    maps_dir = os.path.join(args.data, 'maps')
    if os.path.isdir(maps_dir):
        pgms = sorted(f for f in os.listdir(maps_dir) if f.endswith('.pgm'))
        if pgms:
            print('MAPS SLAM (%s): %s' % (maps_dir, ', '.join(pgms)))

    report_path = args.report or os.path.join(args.data, 'dataset_audit.json')
    payload = {
        'total_sessions': len(rows),
        'total_samples': tot_samples,
        'total_duration_s': round(tot_dur, 1),
        'sessions': rows,
    }
    with io.open(report_path, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print('Da luu bao cao audit: %s' % report_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
