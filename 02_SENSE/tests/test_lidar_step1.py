#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem thu tu dong toan bo bo cong cu Buoc 1 (Bai 2 - SENSE thuan LiDAR).

Chay:
    python 02_SENSE/tests/test_lidar_step1.py

Kiem tra:
  1. 100% file `.py` trong `02_SENSE/` tuong thich cu phap Python 3.6 (JetPack 4.5.1).
  2. Chuan hoa goc ROS REP-103, bu `angle_offset_deg` 180 deg, va bao toan vat manh 2cm qua min-pool.
  3. Dong goi & truyen nhan UDP loopback (`ros_lidar_bridge` format <-> `UdpLidarSource`).
  4. Chay end-to-end `check_lidar_calib.py` (tim dung `angle_offset_deg = 180 deg` & `known_dist = 0.50 m`).
  5. Chay end-to-end `collect_lidar_data.py` -> `scans.npz` + `telemetry.csv` + `metadata.json` -> `inspect_lidar_dataset.py --save-previews`.
"""

from __future__ import print_function

import ast
import io
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import time

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TESTS_DIR)
if SENSE_DIR not in sys.path:
    sys.path.insert(0, SENSE_DIR)

from src.lidar_io import (  # noqa: E402
    SyntheticLidarSource,
    UdpLidarSource,
    canonical_angles_deg,
    compute_sector_stats,
    load_lidar_session,
    load_sense_config,
    pack_cmd_vel_udp,
    pack_lidar_udp_packet,
    render_ascii_radar,
    render_radar_bgr,
    resample_scan_minpool,
    unpack_cmd_vel_udp,
    unpack_lidar_udp_packet,
)
from tools import check_lidar_calib, collect_lidar_data, inspect_lidar_dataset, lidar_collect_ui  # noqa: E402

PY37_MODULES = ('dataclasses', 'zoneinfo', 'graphlib', 'contextvars')


def test_python36_syntax():
    checked = 0
    errors = []
    for dirpath, dirnames, filenames in os.walk(SENSE_DIR):
        dirnames[:] = [d for d in dirnames if d not in ('__pycache__', 'data', '.git')]
        for fn in sorted(filenames):
            if not fn.endswith('.py'):
                continue
            p = os.path.join(dirpath, fn)
            checked += 1
            with io.open(p, 'r', encoding='utf-8') as fh:
                src = fh.read()
            tree = ast.parse(src, p)
            for node in ast.walk(tree):
                if node.__class__.__name__ == 'NamedExpr':
                    errors.append('%s:%d walrus :=' % (fn, node.lineno))
                elif isinstance(node, ast.JoinedStr):
                    errors.append('%s:%d f-string' % (fn, node.lineno))
                elif isinstance(node, ast.AsyncFunctionDef):
                    errors.append('%s:%d async def' % (fn, node.lineno))
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
                    names += [a.name for a in node.names]
                    for nm in names:
                        if nm and nm.split('.')[0] in PY37_MODULES:
                            errors.append('%s:%d py37+ import %s' % (fn, node.lineno, nm))
    assert not errors, 'Loi tuong thich Python 3.6: %s' % errors
    print('[PASS] 1. Python 3.6 syntax check (%d files)' % checked)


def test_minpool_and_thin_obstacle():
    # 720 tia (0.5 deg/tia), tuong o 3.0m, 1 chan khung sat 2cm dung o goc 0 deg (1 tia duy nhat o 0.65m!)
    n_raw = 720
    raw = np.full(n_raw, 3.0, dtype=np.float32)
    angles_raw = np.linspace(-math.pi, math.pi, n_raw, endpoint=False)
    idx_front = int(np.argmin(np.abs(angles_raw - 0.0)))
    raw[idx_front] = 0.65  # 1 tia duy nhat bat chan khung sat!

    # Downsample ve 180 tia: min-pool PHAI giu nguyen 0.65m o dung index 90 (0 deg)!
    r180, v180 = resample_scan_minpool(
        raw, angle_min=-math.pi, angle_increment=2.0 * math.pi / n_raw,
        n_beams=180, range_min=0.12, range_max=4.0, angle_offset_deg=0.0,
    )
    assert v180[90] == 1, 'Mat tia phia truoc!'
    assert abs(float(r180[90]) - 0.65) < 1e-4, 'Min-pool khong giu chan khung sat: %.3f' % r180[90]

    # Kiem tra bu goc 180 deg: neu vat dang nam o -180 deg trong raw -> offset +180 phai dua ve 0 deg!
    raw_flip = np.full(n_raw, 3.0, dtype=np.float32)
    raw_flip[0] = 0.50  # index 0 = -180 deg
    r180_f, v180_f = resample_scan_minpool(
        raw_flip, angle_min=-math.pi, angle_increment=2.0 * math.pi / n_raw,
        n_beams=180, range_min=0.12, range_max=4.0, angle_offset_deg=180.0,
    )
    assert abs(float(r180_f[90]) - 0.50) < 1e-4, 'Bu goc 180 deg sai: %.3f' % r180_f[90]

    # Kiem tra goc +90 (trai) va -90 (phai)
    ang = canonical_angles_deg(180)
    assert abs(float(ang[90]) - 0.0) < 1e-5
    assert abs(float(ang[45]) - (-90.0)) < 1e-5
    assert abs(float(ang[135]) - 90.0) < 1e-5
    print('[PASS] 2. Min-pool 180 tia bao toan chan khung sat 2cm & bu goc 180 deg')


def test_udp_loopback_roundtrip():
    # Tim 1 cong UDP trong de tranh xung dot
    tmp_s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tmp_s.bind(('127.0.0.1', 0))
    free_port = tmp_s.getsockname()[1]
    tmp_s.close()

    src = UdpLidarSource(host='127.0.0.1', port=free_port, cmd_port=free_port + 1)
    src.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        r = np.linspace(0.3, 2.5, 360, dtype=np.float32)
        pkt = pack_lidar_udp_packet(
            seq=7, ts_unix=1700000000.5,
            angle_min=-math.pi, angle_max=math.pi, angle_inc=2.0 * math.pi / 360.0,
            range_min=0.12, range_max=6.0, ranges=r,
            odom=[1.2, -0.4, 0.5, 0.3, -0.1], odom_valid=True,
            cmd_vel=[0.25, -0.5],
        )
        # Test unpack truc tiep
        fr0 = unpack_lidar_udp_packet(pkt)
        assert fr0 is not None and fr0.seq == 7 and fr0.odom_valid
        assert np.allclose(fr0.ranges, r, atol=1e-5)

        # Test gui qua socket loopback
        tx.sendto(pkt, ('127.0.0.1', free_port))
        fr1, cnt = src.read(wait_s=1.0)
        assert fr1 is not None and cnt >= 1 and fr1.seq == 7
        assert abs(float(fr1.odom[0]) - 1.2) < 1e-4

        # Test pack/unpack cmd_vel
        cpkt = pack_cmd_vel_udp(0.30, -1.1)
        _ts, lx, az = unpack_cmd_vel_udp(cpkt)
        assert abs(lx - 0.30) < 1e-5 and abs(az - (-1.1)) < 1e-5
    finally:
        tx.close()
        src.stop()
    print('[PASS] 3. UDP loopback binary packet & /cmd_vel round-trip')


def test_calibration_end_to_end():
    tmp_dir = tempfile.mkdtemp(prefix='sense_calib_test_')
    try:
        cfg = load_sense_config()
        cfg_p = os.path.join(tmp_dir, 'sense_config.json')
        with io.open(cfg_p, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(cfg, indent=2))

        # Gia lap RPLIDAR bi lap nguoc 180 deg, hop chuan dat cach 0.50m phia truoc
        rc = check_lidar_calib.main([
            '--config', cfg_p,
            '--source', 'synthetic',
            '--sim-offset-deg', '180.0',
            '--calibrate-front',
            '--known-dist', '0.50',
            '--thin-test',
            '--seconds', '1.2',
            '--vehicle-id', 'jetracer_test',
            '--save-config',
            '--no-radar',
        ])
        assert rc == 0, 'check_lidar_calib tra ve %d' % rc
        updated = load_sense_config(cfg_p)
        off = float(updated['lidar']['angle_offset_deg'])
        # Bu cho lech 180 deg la +180 hoac -180 (sai so < 3 deg)
        err_180 = abs(((off - 180.0 + 180.0) % 360.0) - 180.0)
        assert err_180 < 3.0, 'angle_offset_deg tim ra sai: %.2f' % off
        assert updated['sensor_profile']['calibrated'] is True
        assert abs(float(updated['sensor_profile']['range_bias_m'])) < 0.03

        # Kiem thu them tru nen (detect_added_object_cluster) ngay trong hanh lang hep 54cm!
        bg_r = np.full(360, 0.27, dtype=np.float32)  # tuong hanh lang cuc sat!
        bg_r[160:200] = 2.0                          # phia truoc trong
        bg_v = np.ones(360, dtype=np.uint8)
        fg_r = bg_r.copy()
        fg_r[175:185] = 0.55                         # dat hop 0.55m truoc mui xe (xa hon tuong 0.27m!)
        cl_diff = check_lidar_calib.detect_added_object_cluster(bg_r, bg_v, fg_r, bg_v)
        assert cl_diff is not None and abs(cl_diff['angle_deg']) < 3.0 and abs(cl_diff['dist_m'] - 0.55) < 0.02
        print('[PASS] 4. check_lidar_calib.py tu tim goc nguoc 180 deg (ra %+.2f deg) + tru nen hanh lang hep' % off)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_collect_and_inspect_end_to_end():
    tmp_dir = tempfile.mkdtemp(prefix='sense_collect_test_')
    try:
        rc = collect_lidar_data.main([
            '--source', 'synthetic',
            '--out', tmp_dir,
            '--vehicle-id', 'jetracer_02',
            '--scenario', 'clean_test',
            '--event-tag', 'clean',
            '--seconds', '1.5',
        ])
        assert rc == 0, 'collect_lidar_data tra ve %d' % rc

        sessions = inspect_lidar_dataset.find_sessions(tmp_dir)
        assert len(sessions) == 1, 'Phai tao dung 1 session!'
        meta, data = load_lidar_session(sessions[0])
        assert meta['vehicle_id'] == 'jetracer_02'
        assert data['ranges_180'].shape[1] == 180
        assert data['ranges_360'].shape[1] == 360
        assert data['ranges_180'].shape[0] >= 10

        rc2 = inspect_lidar_dataset.main([
            '--data', tmp_dir,
            '--save-previews',
        ])
        assert rc2 == 0, 'inspect_lidar_dataset tra ve %d' % rc2
        assert os.path.isfile(os.path.join(sessions[0], 'preview.png'))
        assert os.path.isfile(os.path.join(tmp_dir, 'dataset_audit.json'))
        print('[PASS] 5. collect_lidar_data.py -> scans.npz/csv/meta -> inspect_lidar_dataset.py + preview.png')
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_radar_and_gamepad_helpers():
    src = SyntheticLidarSource(hz=20.0)
    src.start()
    fr, _ = src.read()
    src.stop()
    r180, v180 = resample_scan_minpool(
        fr.ranges, fr.angle_min, fr.angle_increment, n_beams=180, range_min=0.12, range_max=4.0
    )
    ascii_txt = render_ascii_radar(r180, v180, width=41, height=17)
    assert '^' in ascii_txt
    img = render_radar_bgr(r180, v180, size=240, steer_cmd=0.3, throttle_cmd=0.2, status_lines=['TEST'])
    assert img.shape == (240, 240, 3)

    assert lidar_collect_ui.shape_gamepad_steer(0.02) == 0.0
    assert lidar_collect_ui.shape_gamepad_steer(1.0, max_steer=0.85) > 0.84
    assert lidar_collect_ui.shape_gamepad_throttle(0.02) == 0.0
    assert abs(lidar_collect_ui.shape_gamepad_throttle(-1.0, t_max=0.30) - (-0.30)) < 1e-5
    st = compute_sector_stats(r180, v180)
    assert st['min_left_m'] < 0.35 and st['min_right_m'] < 0.35
    print('[PASS] 6. Radar ASCII/OpenCV rendering & Gamepad shaping helpers')


def main():
    test_python36_syntax()
    test_minpool_and_thin_obstacle()
    test_udp_loopback_roundtrip()
    test_calibration_end_to_end()
    test_collect_and_inspect_end_to_end()
    test_radar_and_gamepad_helpers()
    print('')
    print('=== TAT CA 6/6 KIEM THU BUOC 1 (SENSE LIDAR) DA PASS 100%! ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
