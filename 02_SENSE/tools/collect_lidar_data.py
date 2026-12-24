#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cong cu CLI thu thap du lieu LiDAR 2D dong bo (+ tuy chon rosbag & luu map SLAM).

Cach dung tren Jetson Nano:
    # 1. Thu 1 session lai sach (`clean`), tu dong ghi them rosbag song song:
    python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario clean --rosbag --seconds 90

    # 2. Thu session cuu lai khi lech tuong (`recovery`):
    python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario recovery --event-tag recovery --seconds 60

    # 3. Thu session vat can Cap 1/2/3 (`obstacles`) + rosbag:
    python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario obstacles_c2 --event-tag obstacle --rosbag

    # 4. Luu map SLAM (`.pgm` + `.yaml`) de nap vao Gia lap 2D:
    python3 02_SENSE/tools/collect_lidar_data.py --save-map saban_sense_base

    # 5. Test nhanh khong can xe (tren PC Windows):
    python 02_SENSE/tools/collect_lidar_data.py --source synthetic --scenario test_sim --seconds 3

Tuong thich 100% Python 3.6 (JetPack 4.5.1).
"""

from __future__ import print_function

import argparse
import os
import signal
import subprocess
import sys
import time

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TOOLS_DIR)
ROOT_DIR = os.path.dirname(SENSE_DIR)
if SENSE_DIR not in sys.path:
    sys.path.insert(0, SENSE_DIR)

from src.lidar_io import (  # noqa: E402
    EVENT_TAG_BY_NAME,
    LidarSessionWriter,
    build_lidar_source,
    compute_sector_stats,
    load_sense_config,
    render_ascii_radar,
    resample_frame,
)


def _resolve_out_dir(path_str):
    if os.path.isabs(path_str):
        return path_str
    # Neu path bat dau bang 02_SENSE -> tinh tu ROOT_DIR
    cand_root = os.path.join(ROOT_DIR, path_str)
    if path_str.replace('\\', '/').startswith('02_SENSE'):
        return cand_root
    return os.path.join(SENSE_DIR, path_str)


def save_slam_map(map_name, maps_dir):
    """Goi `rosrun map_server map_saver` luu cap file `.pgm` + `.yaml` cho gia lap 2D."""
    if not os.path.isdir(maps_dir):
        os.makedirs(maps_dir)
    out_prefix = os.path.join(maps_dir, map_name)
    cmd = ['rosrun', 'map_server', 'map_saver', '-f', out_prefix]
    print('[MAP] Dang chay: %s' % ' '.join(cmd))
    try:
        rc = subprocess.call(cmd)
    except OSError as exc:
        print('[FAIL] Khong goi duoc `rosrun` (%s). Hay chay lenh nay tren Jetson da source ROS Melodic!' % exc)
        return 2
    pgm_p = out_prefix + '.pgm'
    yaml_p = out_prefix + '.yaml'
    if rc == 0 and os.path.isfile(pgm_p) and os.path.isfile(yaml_p):
        print('[ OK ] Da luu map SLAM thanh cong:')
        print('       PGM : %s (%.1f KB)' % (pgm_p, os.path.getsize(pgm_p) / 1024.0))
        print('       YAML: %s' % yaml_p)
        return 0
    print('[FAIL] map_saver tra ve ma %d (kiem tra `rostopic list` co `/map` tu slam.launch chua!).' % rc)
    return 1


def _start_rosbag(bag_path, topics):
    cmd = ['rosbag', 'record', '-O', bag_path] + list(topics)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print('[ROSBAG] Dang ghi song song -> %s (%s)' % (bag_path, ' '.join(topics)))
        return proc
    except OSError as exc:
        print('[WARN] Khong khoi dong duoc rosbag (%s) -> chi ghi .npz + .csv.' % exc)
        return None


def _stop_rosbag(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5.0)
            except Exception:
                proc.terminate()
                proc.wait(timeout=2.0)
    except Exception:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description='Thu thap du lieu LiDAR 2D cho Bai 2 - SENSE')
    ap.add_argument('--config', default=None, help='Duong dan sense_config.json')
    ap.add_argument('--source', choices=['udp', 'rospy', 'serial', 'synthetic'], default=None)
    ap.add_argument('--port', type=int, default=None, help='Cong UDP')
    ap.add_argument('--serial-port', default=None, help='Cong serial khi --source serial')
    ap.add_argument('--out', default=None, help='Thu muc luu session (mac dinh 02_SENSE/data)')
    ap.add_argument('--vehicle-id', default='jetracer_01', help='Ma xe (jetracer_01..04)')
    ap.add_argument('--scenario', default='clean',
                    help='Ten kich ban / session, vd: clean, recovery, obstacles_c1, obstacles_c2, val_layout2')
    ap.add_argument('--event-tag', choices=sorted(EVENT_TAG_BY_NAME.keys()), default='clean',
                    help='Nhan su kien mac dinh gan vao moi mau trong session nay')
    ap.add_argument('--layout', default='saban_sense_v1', help='Ten bo cuc vach ngan tren sa ban')
    ap.add_argument('--notes', default='', help='Ghi chu them (vd vi tri vat can, chieu chay)')
    ap.add_argument('--seconds', type=float, default=120.0, help='Thoi gian thu toi da (giay; <=0 = toi khi Ctrl+C)')
    ap.add_argument('--rosbag', action='store_true',
                    help='Ghi song song file session.bag (/scan /odom /odom_ekf /tf /cmd_vel)')
    ap.add_argument('--bag-topics', nargs='+',
                    default=['/scan', '/odom', '/odom_ekf', '/tf', '/cmd_vel'])
    ap.add_argument('--show-radar', action='store_true', help='In radar ASCII dinh ky moi 2 giay')
    ap.add_argument('--save-map', default=None,
                    help='Neu dat ten map (vd `saban_sense_base`), se luu map SLAM .pgm/.yaml va thoat')
    args = ap.parse_args(argv)

    cfg = load_sense_config(args.config)
    ccfg = cfg.get('collection', {})
    lcfg = cfg.get('lidar', {})

    if args.save_map:
        maps_dir = _resolve_out_dir(ccfg.get('maps_dir', '02_SENSE/data/maps'))
        return save_slam_map(args.save_map, maps_dir)

    out_root = _resolve_out_dir(args.out or ccfg.get('out_dir', '02_SENSE/data'))
    src_kind = args.source or lcfg.get('source', 'udp')

    extra_kw = {}
    if args.port is not None:
        extra_kw['port'] = args.port
    if args.serial_port is not None:
        extra_kw['serial_port'] = args.serial_port

    source = build_lidar_source(src_kind, cfg=cfg, **extra_kw)
    source.start()

    writer = LidarSessionWriter(
        out_root=out_root,
        scenario=args.scenario,
        vehicle_id=args.vehicle_id,
        lidar_cfg=lcfg,
        metadata={
            'source_backend': src_kind,
            'track_layout': args.layout,
            'notes': args.notes,
            'sensor_profile': cfg.get('sensor_profile', {}),
            'vehicle_geometry': cfg.get('vehicle_geometry', {}),
        },
    )

    bag_proc = None
    bag_file = ''
    if args.rosbag:
        bag_file = os.path.join(writer.session_dir, 'session.bag')
        bag_proc = _start_rosbag(bag_file, args.bag_topics)

    print('=' * 68)
    print('DANG THU DU LIEU LIDAR — BAI 2 SENSE')
    print('  Thu muc : %s' % writer.session_dir)
    print('  Nguon   : %s | Xe: %s | Kich ban: %s | Tag: %s' % (
        src_kind, args.vehicle_id, args.scenario, args.event_tag))
    print('  Thoi han: %s (Nhan Ctrl+C de dung va luu sach!)' % (
        ('%.0fs' % args.seconds) if args.seconds > 0 else 'khong gioi han'))
    print('=' * 68)

    max_lin = max(0.05, float(ccfg.get('max_linear_vel_mps', 0.45)))
    max_ang = max(0.20, float(ccfg.get('max_angular_vel_radps', 2.2)))
    angle_off = float(lcfg.get('angle_offset_deg', 0.0))
    inv_ang = bool(lcfg.get('invert_angle', False))
    rmin = float(lcfg.get('min_range_m', 0.12))
    rmax = float(lcfg.get('max_range_m', 4.0))

    last_seq = None
    t_start = time.monotonic()
    last_print = t_start
    count_in_win = 0
    try:
        while True:
            now = time.monotonic()
            if args.seconds > 0 and (now - t_start) >= float(args.seconds):
                break
            fr, seq = source.read(wait_s=0.15, last_seq=last_seq)
            if fr is None or seq == last_seq:
                continue
            last_seq = seq
            # Chuyen cmd_vel (m/s, rad/s) ve thang chuan [-1, 1] (steer duong = re phai theo quy uoc JetRacer)
            thr_norm = max(-1.0, min(1.0, float(fr.cmd_vel[0]) / max_lin))
            str_norm = max(-1.0, min(1.0, -float(fr.cmd_vel[1]) / max_ang))
            writer.write(
                fr,
                steer_raw=str_norm,
                throttle_raw=thr_norm,
                steer_cmd=str_norm,
                throttle_cmd=thr_norm,
                event_tag=args.event_tag,
            )
            count_in_win += 1

            now2 = time.monotonic()
            if now2 - last_print >= 2.0:
                hz = count_in_win / max(0.1, now2 - last_print)
                r180, v180 = resample_frame(
                    fr, n_beams=180, min_range_m=rmin, max_range_m=rmax,
                    angle_offset_deg=angle_off, invert_angle=inv_ang,
                )
                st = compute_sector_stats(r180, v180, max_range_m=rmax)
                print('[t=%5.1fs] n=%4d | %4.1f Hz | F=%.2fm L=%.2fm R=%.2fm | valid=%2.0f%% | odom=%s | cmd=(s=%+.2f, t=%+.2f)' % (
                    now2 - t_start, writer.n_written, hz,
                    st['min_front_m'], st['min_left_m'], st['min_right_m'],
                    st['valid_ratio'] * 100.0,
                    'OK' if fr.odom_valid else 'NO',
                    str_norm, thr_norm,
                ))
                if args.show_radar:
                    print(render_ascii_radar(r180, v180, width=41, height=17, max_range_m=2.0))
                sys.stdout.flush()
                last_print = now2
                count_in_win = 0
    except KeyboardInterrupt:
        print('\n[STOP] Nhan Ctrl+C -> dang dong goi du lieu...')
    finally:
        _stop_rosbag(bag_proc)
        source.stop()
        extra = {}
        if bag_file and os.path.isfile(bag_file):
            extra['rosbag_file'] = os.path.basename(bag_file)
            extra['rosbag_mb'] = round(os.path.getsize(bag_file) / (1024.0 * 1024.0), 2)
        sdir = writer.close(extra_metadata=extra)

    print('')
    print('[ OK ] Da luu xong session LiDAR:')
    print('       Folder : %s' % sdir)
    print('       Samples: %d (dropped=%d)' % (writer.n_written, writer.n_dropped))
    print('       Files  : scans.npz, telemetry.csv, metadata.json%s' % (
        ', session.bag' if (bag_file and os.path.isfile(bag_file)) else ''))
    print('       Kiem tra chat luong: python3 02_SENSE/tools/inspect_lidar_dataset.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
