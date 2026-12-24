#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra phan cung LiDAR, tim goc lech `angle_offset_deg` & do dac tinh nhieu cho gia lap.

Chay tren Jetson Nano (hoac test bang `--source synthetic` tren PC):
    # 1. Kiem tra ket noi, tan so, nhieu & ve radar ASCII:
    python3 02_SENSE/tools/check_lidar_calib.py --source udp --seconds 5

    # 2. Hieu chuan huong mui xe (dat 1 hop cach mui xe dung 0.50 m o chinh giua phia truoc):
    python3 02_SENSE/tools/check_lidar_calib.py --source udp --calibrate-front --known-dist 0.50 --vehicle-id jetracer_01 --save-config

    # 3. Kiem tra kha nang bat vat manh (dat chan khung sat/ong 2cm truoc mui xe):
    python3 02_SENSE/tools/check_lidar_calib.py --source udp --thin-test

    # 4. Test thu khong can xe (tren PC Windows):
    python 02_SENSE/tools/check_lidar_calib.py --source synthetic --calibrate-front --known-dist 0.50

Tuong thich Python 3.6 (JetPack 4.5.1).
"""

from __future__ import print_function

import argparse
import math
import os
import sys
import time

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TOOLS_DIR)
if SENSE_DIR not in sys.path:
    sys.path.insert(0, SENSE_DIR)

from src.lidar_io import (  # noqa: E402
    build_lidar_source,
    canonical_angles_deg,
    compute_sector_stats,
    load_sense_config,
    render_ascii_radar,
    resample_frame,
    save_sense_config,
)


def _wrap_deg(deg):
    return ((float(deg) + 180.0) % 360.0) - 180.0


def collect_samples(source, seconds=5.0, min_samples=15, wait_timeout=3.0):
    """Thu mot loat ban quet tinh de do tan so, nhieu & hieu chuan."""
    frames = []
    last_seq = None
    t0 = time.monotonic()
    first_deadline = t0 + max(1.0, float(wait_timeout))

    while True:
        fr, seq = source.read(wait_s=0.15, last_seq=last_seq)
        now = time.monotonic()
        if fr is not None and seq != last_seq:
            frames.append(fr)
            last_seq = seq
            if len(frames) == 1:
                t0 = now
        elif not frames and now >= first_deadline:
            break
        if frames and (now - t0) >= float(seconds) and len(frames) >= int(min_samples):
            break
        if frames and (now - t0) >= float(seconds) + 3.0:
            break
    return frames


def analyze_sensor_profile(frames, min_range_m=0.12, max_range_m=4.0,
                           angle_offset_deg=0.0, invert_angle=False):
    """Tinh tan so, jitter, dropout va do lech chuan nhieu khoang cach (cho gia lap 2D)."""
    n = len(frames)
    ts_m = np.array([f.ts_mono for f in frames], dtype=np.float64)
    dts = np.diff(ts_m) if n >= 2 else np.array([0.1], dtype=np.float64)
    dts = dts[dts > 1e-4]
    avg_hz = float(1.0 / np.mean(dts)) if dts.size > 0 else 0.0
    p95_dt_ms = float(np.percentile(dts, 95) * 1000.0) if dts.size > 0 else 0.0

    raw_counts = np.array([f.ranges.size for f in frames], dtype=np.int32)
    raw_valid_ratios = []
    r360_list = []
    v360_list = []
    r180_list = []
    v180_list = []

    for fr in frames:
        m = fr.raw_valid_mask(min_range_m=min_range_m, max_range_m=max_range_m)
        raw_valid_ratios.append(float(np.mean(m)) if fr.ranges.size > 0 else 0.0)
        r3, v3 = resample_frame(
            fr, n_beams=360, min_range_m=min_range_m, max_range_m=max_range_m,
            angle_offset_deg=angle_offset_deg, invert_angle=invert_angle,
        )
        r1, v1 = resample_frame(
            fr, n_beams=180, min_range_m=min_range_m, max_range_m=max_range_m,
            angle_offset_deg=angle_offset_deg, invert_angle=invert_angle,
        )
        r360_list.append(r3)
        v360_list.append(v3)
        r180_list.append(r1)
        v180_list.append(v1)

    r360 = np.stack(r360_list, axis=0)   # (T, 360)
    v360 = np.stack(v360_list, axis=0)   # (T, 360)
    r180 = np.stack(r180_list, axis=0)
    v180 = np.stack(v180_list, axis=0)

    # Tinh sigma_r tren cac tia on dinh (co mat >= 80% so lan quet)
    stable_stds = []
    for b in range(360):
        vb = v360[:, b] > 0
        if int(vb.sum()) >= max(5, int(0.8 * n)):
            vals = r360[vb, b]
            # Loai bo tia nhay canh (std > 15cm la tia ban qua mep tuong)
            sd = float(np.std(vals))
            if sd < 0.15:
                stable_stds.append(sd)
    noise_std_m = float(np.median(stable_stds)) if stable_stds else 0.015
    dropout_rate = float(1.0 - np.mean(raw_valid_ratios))
    odom_ok_rate = float(np.mean([1.0 if f.odom_valid else 0.0 for f in frames]))

    # Scan trung vi de phan tich hinh hoc on dinh
    med_r360 = np.full(360, float(max_range_m), dtype=np.float32)
    med_v360 = np.zeros(360, dtype=np.uint8)
    for b in range(360):
        vb = v360[:, b] > 0
        if int(vb.sum()) >= max(2, int(0.3 * n)):
            med_r360[b] = float(np.median(r360[vb, b]))
            med_v360[b] = 1

    med_r180 = np.full(180, float(max_range_m), dtype=np.float32)
    med_v180 = np.zeros(180, dtype=np.uint8)
    for b in range(180):
        vb = v180[:, b] > 0
        if int(vb.sum()) >= max(2, int(0.3 * n)):
            med_r180[b] = float(np.median(r180[vb, b]))
            med_v180[b] = 1

    return {
        'n_scans': n,
        'measured_hz': round(avg_hz, 2),
        'p95_dt_ms': round(p95_dt_ms, 1),
        'raw_beam_min': int(raw_counts.min()),
        'raw_beam_max': int(raw_counts.max()),
        'raw_beam_median': int(np.median(raw_counts)),
        'raw_angle_min_deg': round(math.degrees(frames[-1].angle_min), 2),
        'raw_angle_max_deg': round(math.degrees(frames[-1].angle_max), 2),
        'raw_angle_inc_deg': round(math.degrees(frames[-1].angle_increment), 4),
        'dropout_rate': round(dropout_rate, 4),
        'range_noise_std_m': round(noise_std_m, 4),
        'odom_ok_rate': round(odom_ok_rate, 3),
        'med_r360': med_r360,
        'med_v360': med_v360,
        'med_r180': med_r180,
        'med_v180': med_v180,
    }


def _summarize_cluster(cluster_idx, med_r360):
    ang = canonical_angles_deg(360)
    rads = np.deg2rad(ang[cluster_idx])
    mean_ang = math.degrees(math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads)))))
    mean_dist = float(np.median(med_r360[cluster_idx]))
    r_min = float(np.min(med_r360[cluster_idx]))
    span_deg = float(len(cluster_idx))
    width_m = 2.0 * mean_dist * math.sin(math.radians(span_deg * 0.5))
    return {
        'angle_deg': round(_wrap_deg(mean_ang), 2),
        'dist_m': round(mean_dist, 4),
        'min_dist_m': round(r_min, 4),
        'n_rays_360': len(cluster_idx),
        'approx_width_m': round(width_m, 3),
    }


def detect_closest_cluster(med_r360, med_v360, search_max_m=1.20, known_dist_m=None):
    """Tim cum vat the chuan trong ban kinh `search_max_m` (dung de tim goc mui xe).

    Neu cung cap `known_dist_m`, uu tien cum nam trong cua so `[known_dist - 0.12, known_dist + 0.12]`
    de tranh bat nham 2 buc tuong hanh lang hep gan hon!
    """
    ok = (med_v360 > 0) & (med_r360 <= float(search_max_m))
    if not np.any(ok):
        return None
    if known_dist_m is not None:
        win = ok & (np.abs(med_r360 - float(known_dist_m)) <= 0.12)
        if np.any(win):
            ok = win
    idx_min = int(np.argmin(np.where(ok, med_r360, 99.0)))
    r_min = float(med_r360[idx_min])
    # Gom cac tia lien ke nam trong +-6 cm so voi diem gan nhat (tinh ca noi vong -180/+180)
    cluster_idx = [idx_min]
    for step in (-1, 1):
        cur = idx_min
        for _ in range(30):
            nxt = (cur + step) % 360
            if med_v360[nxt] > 0 and abs(float(med_r360[nxt]) - r_min) <= 0.06:
                cluster_idx.append(nxt)
                cur = nxt
            else:
                break
    return _summarize_cluster(sorted(set(cluster_idx)), med_r360)


def detect_added_object_cluster(bg_r360, bg_v360, fg_r360, fg_v360,
                                min_drop_m=0.10, search_max_m=1.50):
    """Tim vat moi dat them truoc mui xe bang phep tru nen (hoat dong ke ca trong hanh lang hep!)."""
    bg_eff = np.where(bg_v360 > 0, bg_r360, 4.0)
    added = (fg_v360 > 0) & (fg_r360 <= float(search_max_m)) & ((bg_eff - fg_r360) >= float(min_drop_m))
    if not np.any(added):
        return None
    idxs = np.flatnonzero(added)
    # Tim cum lien ke lon nhat (tinh vong tron 0..359)
    idx_set = set(int(i) for i in idxs)
    visited = set()
    best_comp = []
    for start in idxs:
        s = int(start)
        if s in visited:
            continue
        comp = [s]
        visited.add(s)
        for step in (-1, 1):
            cur = s
            for _ in range(60):
                nxt = (cur + step) % 360
                if nxt in idx_set and nxt not in visited:
                    visited.add(nxt)
                    comp.append(nxt)
                    cur = nxt
                else:
                    break
        if len(comp) > len(best_comp):
            best_comp = comp
    if not best_comp:
        return None
    return _summarize_cluster(sorted(best_comp), fg_r360)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Kiem tra & hieu chuan LiDAR 2D cho Bai 2 - SENSE')
    ap.add_argument('--config', default=None, help='Duong dan sense_config.json')
    ap.add_argument('--source', choices=['udp', 'rospy', 'serial', 'synthetic'], default=None)
    ap.add_argument('--port', type=int, default=None, help='Cong UDP (mac dinh lay trong config)')
    ap.add_argument('--serial-port', default=None, help='Cong USB khi --source serial')
    ap.add_argument('--seconds', type=float, default=4.0, help='Thoi gian do tinh (giay)')
    ap.add_argument('--vehicle-id', default='jetracer_01', help='Ma xe trong 4 xe Shared Lab')
    ap.add_argument('--calibrate-front', action='store_true',
                    help='Tim `angle_offset_deg` bang vat dat chinh giua phia truoc mui xe')
    ap.add_argument('--diff-calibrate', action='store_true',
                    help='Hieu chuan 2 buoc (tru nen -> dat vat truoc mui xe), dung duoc ngay trong hanh lang hep!')
    ap.add_argument('--known-dist', type=float, default=None,
                    help='Khoang cach that da do bang thuoc (met) cua vat dat truoc mui xe, vd 0.50')
    ap.add_argument('--search-max', type=float, default=1.20,
                    help='Ban kinh tim vat chuan calib (met)')
    ap.add_argument('--thin-test', action='store_true',
                    help='Kiem tra do nhin thay vat manh (chan khung sat 2cm) sau min-pool 180 tia')
    ap.add_argument('--save-config', action='store_true',
                    help='Luu `angle_offset_deg` va `sensor_profile` vao sense_config.json')
    ap.add_argument('--no-radar', action='store_true', help='Tat ve radar ASCII')
    # Tham so phu cho --source synthetic de test nhanh
    ap.add_argument('--sim-offset-deg', type=float, default=0.0,
                    help='(Chi synthetic) gia lap LiDAR bi xoay lech goc (vd 180.0)')
    args = ap.parse_args(argv)

    cfg = load_sense_config(args.config)
    lcfg = cfg.get('lidar', {})
    src_kind = args.source or lcfg.get('source', 'udp')

    extra_kw = {}
    if args.port is not None:
        extra_kw['port'] = args.port
    if args.serial_port is not None:
        extra_kw['serial_port'] = args.serial_port
    if src_kind == 'synthetic':
        extra_kw['sim_angle_offset_deg'] = args.sim_offset_deg
        if args.calibrate_front:
            extra_kw['front_box_dist_m'] = args.known_dist if args.known_dist is not None else 0.50

    print('=' * 68)
    print('KIEM TRA & HIEU CHUAN LIDAR 2D — BAI 2 SENSE (%s)' % src_kind.upper())
    print('=' * 68)
    if args.calibrate_front:
        print('>>> CHE DO HIEU CHUAN GOC MUI XE (`angle_offset_deg`):')
        print('    Dat 1 hop/vat phang rong ~10-15cm cach chinh giua MUI XE (vd 0.50m),')
        print('    dam bao no la vat GAN NHAT trong ban kinh %.2fm!' % args.search_max)

    source = build_lidar_source(src_kind, cfg=cfg, **extra_kw)
    source.start()
    bg_frames = []
    try:
        if args.diff_calibrate:
            print('>>> BUOC A (TRU NEN): Giu truoc mui xe TRONG, dang quet nen trong 2.5 giay...')
            bg_frames = collect_samples(source, seconds=2.5, min_samples=8, wait_timeout=4.0)
            if bg_frames:
                try:
                    raw_input('>>> BUOC B: Dat hop/ban tay chinh giua TRUOC MUI XE (vd 0.50m) roi nhan ENTER...')
                except NameError:
                    input('>>> BUOC B: Dat hop/ban tay chinh giua TRUOC MUI XE (vd 0.50m) roi nhan ENTER...')
        print('Dang thu du lieu LiDAR trong %.1f giay...' % args.seconds)
        frames = collect_samples(source, seconds=args.seconds, min_samples=10, wait_timeout=4.0)
    finally:
        source.stop()

    if not frames:
        print('[FAIL] Khong nhan duoc ban quet LiDAR nao!')
        if src_kind == 'udp':
            print('       Kiem tra da chay ROS bridge chua:')
            print('         source /opt/ros/melodic/setup.bash && source ~/catkin_ws/devel/setup.bash')
            print('         python 02_SENSE/tools/ros_lidar_bridge.py')
        return 2

    cur_off = float(lcfg.get('angle_offset_deg', 0.0))
    inv_ang = bool(lcfg.get('invert_angle', False))
    rmin = float(lcfg.get('min_range_m', 0.12))
    rmax = float(lcfg.get('max_range_m', 4.0))

    # Neu dang calibrate-front hoac diff-calibrate: phan tich tren goc tho (offset=0) truoc de tinh offset tuyet doi!
    do_calib = bool(args.calibrate_front or args.diff_calibrate)
    eval_off = 0.0 if do_calib else cur_off
    prof = analyze_sensor_profile(
        frames, min_range_m=rmin, max_range_m=rmax,
        angle_offset_deg=eval_off, invert_angle=inv_ang,
    )

    print('')
    print('[1] THONG SO CAM BIEN DO THUC TE (dung cho Gia lap 2D):')
    print('    So ban quet thu duoc : %d scans' % prof['n_scans'])
    print('    Tan so quet (Hz)     : %.2f Hz (p95 dt = %.1f ms)' % (prof['measured_hz'], prof['p95_dt_ms']))
    print('    So tia tho / vong    : median=%d (min=%d, max=%d)' % (
        prof['raw_beam_median'], prof['raw_beam_min'], prof['raw_beam_max']))
    print('    Dai goc tho          : [%.1f, %.1f] deg (buoc %.4f deg)' % (
        prof['raw_angle_min_deg'], prof['raw_angle_max_deg'], prof['raw_angle_inc_deg']))
    print('    Ty le dropout (inf)  : %.2f%%' % (prof['dropout_rate'] * 100.0))
    print('    Nhieu khoang cach    : sigma_r = %.1f mm (%.4f m)' % (
        prof['range_noise_std_m'] * 1000.0, prof['range_noise_std_m']))
    print('    Odometry (/odom)     : %.0f%% ban quet co odom' % (prof['odom_ok_rate'] * 100.0))

    new_offset = cur_off
    range_bias = float(cfg.get('sensor_profile', {}).get('range_bias_m', 0.0))

    if do_calib:
        print('')
        print('[2] KET QUA HIEU CHUAN HUONG MUI XE:')
        if args.diff_calibrate and bg_frames:
            bg_prof = analyze_sensor_profile(
                bg_frames, min_range_m=rmin, max_range_m=rmax,
                angle_offset_deg=0.0, invert_angle=inv_ang,
            )
            cl = detect_added_object_cluster(
                bg_prof['med_r360'], bg_prof['med_v360'],
                prof['med_r360'], prof['med_v360'],
                search_max_m=args.search_max,
            )
        else:
            cl = detect_closest_cluster(
                prof['med_r360'], prof['med_v360'],
                search_max_m=args.search_max,
                known_dist_m=args.known_dist,
            )
        if cl is None:
            print('    [WARN] Khong tim thay vat chuan trong ban kinh %.2fm!' % args.search_max)
        else:
            new_offset = round(_wrap_deg(-cl['angle_deg']), 2)
            print('    Vat chuan (goc tho)    : goc = %+.2f deg | khoang cach = %.3f m (%d tia, rong ~%.2f m)' % (
                cl['angle_deg'], cl['dist_m'], cl['n_rays_360'], cl['approx_width_m']))
            print('    ==> DE XUAT `angle_offset_deg` = %+.2f deg (dua vat ve dung 0 deg phia truoc!)' % new_offset)
            if args.known_dist is not None:
                range_bias = round(cl['dist_m'] - float(args.known_dist), 4)
                print('    ==> SAI SO KHOANG CACH (so voi thuoc %.3f m): %+.1f mm (bias=%.4f m)' % (
                    float(args.known_dist), range_bias * 1000.0, range_bias))
            # Tinh lai scan sau khi ap offset moi de in radar kiem chung
            prof = analyze_sensor_profile(
                frames, min_range_m=rmin, max_range_m=rmax,
                angle_offset_deg=new_offset, invert_angle=inv_ang,
            )

    st = compute_sector_stats(
        prof['med_r180'], prof['med_v180'],
        front_cone_deg=tuple(lcfg.get('front_cone_deg', (-35.0, 35.0))),
        left_cone_deg=tuple(lcfg.get('left_cone_deg', (35.0, 105.0))),
        right_cone_deg=tuple(lcfg.get('right_cone_deg', (-105.0, -35.0))),
        max_range_m=rmax,
    )
    print('')
    print('[3] KHOANG CACH 4 PHIA (sau khi ap angle_offset_deg = %+.2f deg):' % (
        new_offset if do_calib else cur_off))
    print('    TRUOC (-35..+35) : %.3f m (tai %+.1f deg)' % (st['min_front_m'], st['front_angle_deg']))
    print('    TRAI  (+35..+105): %.3f m (tai %+.1f deg)' % (st['min_left_m'], st['left_angle_deg']))
    print('    PHAI  (-105..-35): %.3f m (tai %+.1f deg)' % (st['min_right_m'], st['right_angle_deg']))
    print('    SAU   (|a|>=145) : %.3f m (tai %+.1f deg)' % (st['min_back_m'], st['back_angle_deg']))

    if args.thin_test:
        print('')
        print('[4] KIEM TRA BAO TOAN VAT MANH (chan khung sat 2cm) QUA MIN-POOL 180 TIA:')
        f360 = compute_sector_stats(prof['med_r360'], prof['med_v360'], max_range_m=rmax)
        diff_mm = abs(f360['min_front_m'] - st['min_front_m']) * 1000.0
        print('    Min phia truoc (360 tia) = %.3f m | (180 tia min-pool) = %.3f m | lech = %.1f mm' % (
            f360['min_front_m'], st['min_front_m'], diff_mm))
        if diff_mm <= 20.0:
            print('    [ OK ] Min-pool 180 tia bao toan tot vat manh phia truoc!')
        else:
            print('    [WARN] Co sai lech > 20mm — kiem tra lai goc dat vat manh.')

    if not args.no_radar:
        print('')
        print(render_ascii_radar(prof['med_r180'], prof['med_v180'], width=49, height=21, max_range_m=2.0))

    if args.save_config:
        cfg['lidar']['angle_offset_deg'] = float(new_offset)
        cfg['sensor_profile'] = {
            'calibrated': True,
            'vehicle_id': str(args.vehicle_id),
            'measured_hz': prof['measured_hz'],
            'raw_beam_count': prof['raw_beam_median'],
            'range_noise_std_m': prof['range_noise_std_m'],
            'dropout_rate': prof['dropout_rate'],
            'range_bias_m': range_bias,
            'calibrated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        saved = save_sense_config(cfg, args.config)
        print('')
        print('[ OK ] Da luu hieu chuan vao: %s' % saved)

    return 0


if __name__ == '__main__':
    sys.exit(main())
