# -*- coding: utf-8 -*-
"""Giao dien JupyterLab thu du lieu LiDAR 2D + lai tay cam cho Bai 2 - SENSE.

Hien thi Radar LiDAR 2D truc tiep trong JupyterLab (KHONG can Ubuntu VM / RViz),
ho tro 3 che do dieu khien an toan:
  - `ros_cmd_vel`  : gui lenh qua UDP bridge -> `/cmd_vel` (dung chung `slam.launch`, KHONG xung dot I2C!)
  - `nvidia_direct`: dung `NvidiaRacecar` (giong `control.txt`, dung khi chi bat rieng `rplidarNode`)
  - `dryrun`       : khong quay banh, chi xem radar va ghi du lieu (day tay hoac test tren PC)

Tuong thich Python 3.6 (Jetson Nano / JetPack 4.5.1).
"""

from __future__ import print_function

import os
import signal
import subprocess
import sys
import threading
import time

import cv2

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
    render_radar_bgr,
    resample_frame,
)


def _clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def _apply_deadzone(val, dz):
    val = _clip(val, -1.0, 1.0)
    dz = _clip(dz, 0.0, 0.9)
    if abs(val) <= dz:
        return 0.0
    out = (abs(val) - dz) / (1.0 - dz)
    return out if val > 0.0 else -out


def shape_gamepad_steer(raw, dz=0.06, max_steer=0.85, expo=0.40):
    s = _apply_deadzone(raw, dz)
    curved = (1.0 - expo) * s + expo * s * s * s
    return curved * float(max_steer)


def shape_gamepad_throttle(raw, dz=0.06, t_min=0.12, t_max=0.32):
    s = _apply_deadzone(raw, dz)
    if s == 0.0:
        return 0.0
    mag = float(t_min) + abs(s) * max(0.0, float(t_max) - float(t_min))
    return mag if s > 0.0 else -mag


class LidarCollectorUI(object):
    """Widget ipywidgets xem Radar LiDAR + lai tay cam + ghi session dong bo."""

    def __init__(self, source_kind='udp', drive_mode='ros_cmd_vel',
                 vehicle_id='jetracer_01', config_path=None,
                 out_dir=None, record_rosbag=True):
        import ipywidgets as widgets
        from IPython.display import display

        self._w = widgets
        self._display = display
        self.cfg = load_sense_config(config_path)
        self.lcfg = self.cfg.get('lidar', {})
        self.ccfg = self.cfg.get('collection', {})
        self.vcfg = self.cfg.get('vehicle_geometry', {})

        self.source_kind = str(source_kind or self.lcfg.get('source', 'udp'))
        self.drive_mode = str(drive_mode)
        self.vehicle_id = str(vehicle_id)
        self.record_rosbag = bool(record_rosbag)

        out_cfg = out_dir or self.ccfg.get('out_dir', '02_SENSE/data')
        if os.path.isabs(out_cfg):
            self.out_root = out_cfg
        elif out_cfg.replace('\\', '/').startswith('02_SENSE'):
            self.out_root = os.path.join(ROOT_DIR, out_cfg)
        else:
            self.out_root = os.path.join(SENSE_DIR, out_cfg)

        maps_cfg = self.ccfg.get('maps_dir', '02_SENSE/data/maps')
        self.maps_dir = os.path.join(ROOT_DIR, maps_cfg) if maps_cfg.replace('\\', '/').startswith('02_SENSE') else os.path.join(SENSE_DIR, maps_cfg)

        self.source = None
        self.car = None
        self.writer = None
        self._bag_proc = None
        self._bag_file = ''

        self.armed = False
        self.recording = False
        self.current_event = 'clean'
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._last_steer_raw = 0.0
        self._last_thr_raw = 0.0
        self._last_steer_cmd = 0.0
        self._last_thr_cmd = 0.0
        self._last_seq = None
        self._scan_dts = []
        self._last_scan_t = None

        self._build_widgets()

    def _build_widgets(self):
        w = self._w
        self.img_radar = w.Image(format='jpeg', width=340, height=340)
        self.status_html = w.HTML(
            value='<b>SENSE LiDAR Collector</b> | Source: <code>%s</code> | Drive: <code>%s</code> | Chua ket noi'
            % (self.source_kind, self.drive_mode)
        )
        self.log_box = w.HTML(value='<pre style="font-size:11px;max-height:95px;overflow:auto;">San sang...</pre>')

        self.txt_vehicle = w.Text(value=self.vehicle_id, description='Ma xe:', layout=w.Layout(width='240px'))
        self.dd_scenario = w.Dropdown(
            options=['clean', 'recovery', 'obstacles_c1', 'obstacles_c2', 'obstacles_c3', 'dead_end', 'val_test', 'calib'],
            value='clean', description='Kich ban:', layout=w.Layout(width='240px'),
        )
        self.dd_tag = w.ToggleButtons(
            options=['clean', 'recovery', 'obstacle', 'dead_end', 'corner_90'],
            value='clean', description='Tag live:',
            style={'button_width': '76px'},
        )
        self.dd_tag.observe(self._on_tag_change, names='value')

        self.chk_bag = w.Checkbox(value=self.record_rosbag, description='Ghi song song rosbag (.bag)')
        self.sl_max_thr = w.FloatSlider(
            value=float(self.ccfg.get('throttle_max', 0.30)), min=0.12, max=0.55, step=0.02,
            description='Ga toi da:', layout=w.Layout(width='290px'),
        )
        self.sl_max_str = w.FloatSlider(
            value=float(self.ccfg.get('steering_max', 0.85)), min=0.40, max=1.00, step=0.05,
            description='Lai toi da:', layout=w.Layout(width='290px'),
        )

        self.btn_open = w.Button(description='1. MO LIDAR', button_style='info')
        self.btn_arm = w.Button(description='2. BAT LAI (ARM)', button_style='warning', disabled=True)
        self.btn_rec = w.Button(description='3. BAT DAU GHI', button_style='success', disabled=True)
        self.btn_stop_rec = w.Button(description='DUNG GHI', button_style='', disabled=True)
        self.btn_estop = w.Button(description='DUNG KHAN CAP', button_style='danger')

        self.txt_map = w.Text(value='saban_sense_base', description='Ten map:', layout=w.Layout(width='230px'))
        self.btn_map = w.Button(description='LUU MAP SLAM (.pgm)', button_style='primary')

        self.btn_open.on_click(self._on_open)
        self.btn_arm.on_click(self._on_toggle_arm)
        self.btn_rec.on_click(self._on_start_rec)
        self.btn_stop_rec.on_click(self._on_stop_rec)
        self.btn_estop.on_click(self._on_estop)
        self.btn_map.on_click(self._on_save_map)

        # Tay cam ipywidgets (can trai axes[1] = ga, can phai axes[2] = lai — giong control.txt)
        self.gamepad = w.Controller(index=0)

        left = w.VBox([
            self.status_html,
            self.img_radar,
            w.HBox([self.btn_open, self.btn_arm, self.btn_estop]),
            w.HBox([self.btn_rec, self.btn_stop_rec]),
            self.log_box,
        ])
        right = w.VBox([
            w.HTML('<b>Thiet lap phien thu du lieu (Session):</b>'),
            self.txt_vehicle,
            self.dd_scenario,
            self.dd_tag,
            self.chk_bag,
            self.sl_max_thr,
            self.sl_max_str,
            w.HTML('<hr><b>Luu map SLAM (khi dang chay slam.launch):</b>'),
            w.HBox([self.txt_map, self.btn_map]),
            w.HTML('<hr><b>Tay cam Gamepad (Can TRAI=Ga, Can PHAI=Lai):</b>'),
            self.gamepad,
        ])
        self.root = w.HBox([left, right])

    def _log(self, msg):
        ts = time.strftime('%H:%M:%S')
        old = self.log_box.value.replace('<pre style="font-size:11px;max-height:95px;overflow:auto;">', '').replace('</pre>', '')
        lines = [ln for ln in old.splitlines() if ln.strip()][-6:]
        lines.append('[%s] %s' % (ts, msg))
        self.log_box.value = '<pre style="font-size:11px;max-height:95px;overflow:auto;">%s</pre>' % '\n'.join(lines)

    def _on_tag_change(self, change):
        self.current_event = str(change['new'])
        self._log('Chuyen nhan su kien -> %s' % self.current_event)

    def _init_direct_car(self):
        if self.car is not None or self.drive_mode != 'nvidia_direct':
            return
        from jetracer.nvidia_racecar import NvidiaRacecar
        self.car = NvidiaRacecar()
        try:
            self.car.steering_motor.set_pulse_width_range(1100, 1900)
        except Exception:
            pass
        self.car.steering_gain = -1.0
        self.car.steering = 0.0
        self.car.throttle = 0.0

    def _send_drive(self, steer, throttle):
        if not self.armed or self.drive_mode == 'dryrun':
            steer, throttle = 0.0, 0.0
        self._last_steer_cmd = float(steer)
        self._last_thr_cmd = float(throttle)
        if self.drive_mode == 'ros_cmd_vel' and self.source is not None:
            max_lin = float(self.ccfg.get('max_linear_vel_mps', 0.45))
            max_ang = float(self.ccfg.get('max_angular_vel_radps', 2.2))
            self.source.send_cmd_vel(throttle * max_lin, -steer * max_ang)
        elif self.drive_mode == 'nvidia_direct' and self.car is not None:
            self.car.steering = float(steer)
            self.car.throttle = float(throttle)

    def _read_gamepad(self):
        axes = getattr(self.gamepad, 'axes', None)
        if not axes or len(axes) < 3:
            return 0.0, 0.0, False
        raw_thr = -float(axes[1].value)
        raw_str = float(axes[2].value)
        self._last_steer_raw = raw_str
        self._last_thr_raw = raw_thr
        s = shape_gamepad_steer(
            raw_str,
            dz=float(self.ccfg.get('steering_deadzone', 0.06)),
            max_steer=float(self.sl_max_str.value),
            expo=float(self.ccfg.get('steering_expo', 0.40)),
        )
        t = shape_gamepad_throttle(
            raw_thr,
            dz=float(self.ccfg.get('throttle_deadzone', 0.06)),
            t_min=float(self.ccfg.get('throttle_min', 0.12)),
            t_max=float(self.sl_max_thr.value),
        )
        return s, t, True

    def _on_open(self, _btn):
        if self._running:
            return
        try:
            self.source = build_lidar_source(self.source_kind, cfg=self.cfg)
            self.source.start()
            if self.drive_mode == 'nvidia_direct':
                self._init_direct_car()
            self._running = True
            self.btn_open.disabled = True
            self.btn_arm.disabled = False
            self.btn_rec.disabled = False
            self._thread = threading.Thread(target=self._loop)
            self._thread.daemon = True
            self._thread.start()
            self._log('Da mo nguon LiDAR (%s)!' % self.source_kind)
        except Exception as exc:
            self._log('LOI mo LiDAR: %s' % exc)

    def _on_toggle_arm(self, _btn):
        self.armed = not self.armed
        if self.armed:
            self.btn_arm.description = 'TAT LAI (DISARM)'
            self.btn_arm.button_style = 'danger'
            self._log('DA BAT LAI (%s) — dung tay cam de lai xe!' % self.drive_mode)
        else:
            self._send_drive(0.0, 0.0)
            self.btn_arm.description = '2. BAT LAI (ARM)'
            self.btn_arm.button_style = 'warning'
            self._log('Da tat lai an toan (ga=0).')

    def _on_estop(self, _btn):
        self.armed = False
        self._send_drive(0.0, 0.0)
        self.btn_arm.description = '2. BAT LAI (ARM)'
        self.btn_arm.button_style = 'warning'
        self._log('!!! DUNG KHAN CAP (GA=0, LAI=0) !!!')

    def _on_start_rec(self, _btn):
        if self.recording:
            return
        with self._lock:
            self.writer = LidarSessionWriter(
                out_root=self.out_root,
                scenario=self.dd_scenario.value,
                vehicle_id=self.txt_vehicle.value or 'jetracer_01',
                lidar_cfg=self.lcfg,
                metadata={
                    'source_backend': self.source_kind,
                    'drive_mode': self.drive_mode,
                    'sensor_profile': self.cfg.get('sensor_profile', {}),
                },
            )
            self._bag_proc = None
            self._bag_file = ''
            if self.chk_bag.value and self.source_kind in ('udp', 'rospy'):
                self._bag_file = os.path.join(self.writer.session_dir, 'session.bag')
                try:
                    self._bag_proc = subprocess.Popen(
                        ['rosbag', 'record', '-O', self._bag_file, '/scan', '/odom', '/odom_ekf', '/tf', '/cmd_vel'],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    )
                except OSError:
                    self._bag_proc = None
            self.recording = True
        self.btn_rec.disabled = True
        self.btn_stop_rec.disabled = False
        self._log('DANG GHI -> %s' % os.path.basename(self.writer.session_dir))

    def _on_stop_rec(self, _btn=None):
        if not self.recording:
            return
        with self._lock:
            self.recording = False
            w = self.writer
            self.writer = None
            bp = self._bag_proc
            bf = self._bag_file
            self._bag_proc = None
            self._bag_file = ''
        if bp is not None:
            try:
                if bp.poll() is None:
                    bp.send_signal(signal.SIGINT)
                    bp.wait(timeout=4.0)
            except Exception:
                pass
        if w is not None:
            extra = {}
            if bf and os.path.isfile(bf):
                extra['rosbag_file'] = os.path.basename(bf)
            sdir = w.close(extra_metadata=extra)
            self._log('DA LUU %d mau -> %s' % (w.n_written, os.path.basename(sdir)))
        self.btn_rec.disabled = False
        self.btn_stop_rec.disabled = True

    def _on_save_map(self, _btn):
        name = (self.txt_map.value or 'saban_sense_base').strip()
        if not os.path.isdir(self.maps_dir):
            os.makedirs(self.maps_dir)
        out_p = os.path.join(self.maps_dir, name)
        try:
            rc = subprocess.call(['rosrun', 'map_server', 'map_saver', '-f', out_p])
            if rc == 0:
                self._log('DA LUU MAP SLAM: %s.pgm/.yaml' % name)
            else:
                self._log('LOI map_saver (rc=%d) — kiem tra slam.launch!' % rc)
        except OSError as exc:
            self._log('Khong goi duoc rosrun (%s)' % exc)

    def _loop(self):
        last_vis = 0.0
        angle_off = float(self.lcfg.get('angle_offset_deg', 0.0))
        inv_ang = bool(self.lcfg.get('invert_angle', False))
        rmin = float(self.lcfg.get('min_range_m', 0.12))
        rmax = float(self.lcfg.get('max_range_m', 4.0))
        stop_d = float(self.lcfg.get('stop_dist_m', 0.24))
        avoid_d = float(self.lcfg.get('avoid_dist_m', 0.72))

        while self._running:
            s_cmd, t_cmd, pad_ok = self._read_gamepad()
            if self.armed:
                self._send_drive(s_cmd, t_cmd)

            fr, seq = self.source.read(wait_s=0.05, last_seq=self._last_seq)
            if fr is not None and seq != self._last_seq:
                self._last_seq = seq
                now = time.monotonic()
                if self._last_scan_t is not None and now > self._last_scan_t:
                    self._scan_dts.append(now - self._last_scan_t)
                    if len(self._scan_dts) > 20:
                        self._scan_dts.pop(0)
                self._last_scan_t = now

                # Neu khong dung gamepad ma dang co /cmd_vel tu ngoai -> lay tu frame
                use_s = self._last_steer_cmd if self.armed else max(-1.0, min(1.0, -float(fr.cmd_vel[1]) / max(0.2, float(self.ccfg.get('max_angular_vel_radps', 2.2)))))
                use_t = self._last_thr_cmd if self.armed else max(-1.0, min(1.0, float(fr.cmd_vel[0]) / max(0.05, float(self.ccfg.get('max_linear_vel_mps', 0.45)))))

                with self._lock:
                    if self.recording and self.writer is not None:
                        self.writer.write(
                            fr,
                            steer_raw=self._last_steer_raw,
                            throttle_raw=self._last_thr_raw,
                            steer_cmd=use_s,
                            throttle_cmd=use_t,
                            event_tag=EVENT_TAG_BY_NAME.get(self.current_event, 0),
                        )

                if now - last_vis >= 0.18:
                    last_vis = now
                    r360, v360 = resample_frame(
                        fr, n_beams=360, min_range_m=rmin, max_range_m=rmax,
                        angle_offset_deg=angle_off, invert_angle=inv_ang,
                    )
                    st = compute_sector_stats(r360, v360, max_range_m=rmax)
                    hz = (len(self._scan_dts) / sum(self._scan_dts)) if self._scan_dts and sum(self._scan_dts) > 0 else 0.0
                    rec_n = self.writer.n_written if (self.recording and self.writer is not None) else 0
                    radar = render_radar_bgr(
                        r360, v360, size=340, max_range_m=2.4,
                        vehicle_len_m=float(self.vcfg.get('length_m', 0.25)),
                        vehicle_wid_m=float(self.vcfg.get('width_m', 0.16)),
                        stop_dist_m=stop_d, avoid_dist_m=avoid_d,
                        steer_cmd=use_s, throttle_cmd=use_t,
                        status_lines=[
                            'F=%.2fm L=%.2fm R=%.2fm | %.1fHz' % (st['min_front_m'], st['min_left_m'], st['min_right_m'], hz),
                            'REC=%s(%d) | TAG=%s | PAD=%s' % ('ON' if self.recording else 'OFF', rec_n, self.current_event, 'OK' if pad_ok else '--'),
                        ],
                    )
                    ok_jpg, buf = cv2.imencode('.jpg', radar, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_jpg:
                        self.img_radar.value = buf.tobytes()
                    bg = '#dcfce7' if self.recording else ('#fef3c7' if self.armed else '#e2e8f0')
                    self.status_html.value = (
                        '<div style="padding:5px 8px;border-radius:6px;background:%s;color:#0f172a;font-size:12px;">'
                        '<b>%s</b> | %.1f Hz | Odom=%s | Tag=<b>%s</b> | Mau=%d | Lai=%+.2f Ga=%+.2f'
                        '</div>' % (
                            bg,
                            'DANG GHI' if self.recording else ('SAN SANG LAI' if self.armed else 'CHI XEM RADAR'),
                            hz, 'OK' if fr.odom_valid else 'NO', self.current_event, rec_n, use_s, use_t,
                        )
                    )
            else:
                time.sleep(0.02)

    def show(self):
        self._display(self.root)
        return self

    def close(self):
        self._running = False
        self.armed = False
        try:
            self._send_drive(0.0, 0.0)
        except Exception:
            pass
        self._on_stop_rec()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self.source is not None:
            try:
                self.source.stop()
            except Exception:
                pass
            self.source = None


def launch_lidar_collector_ui(**kwargs):
    return LidarCollectorUI(**kwargs).show()
