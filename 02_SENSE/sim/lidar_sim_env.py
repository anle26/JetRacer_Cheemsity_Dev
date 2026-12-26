# -*- coding: utf-8 -*-
"""Bo gia lap 2D LiDAR Ackermann chuan hoa 1:1 tu du lieu that `jetracer_04` + `Sa_ban_chinh_thuc.jpg`.

Chuc nang chinh:
  1. Mo hinh hoa hinh hoc sa ban Smart City chinh thuc (2 hang x 3 cot dao, tuong ngoai 0.725m,
     hanh lang trong 0.515m - khop do dac LiDAR that tren jetracer_04!) + ho tro nap map SLAM `.pgm/.yaml`.
  2. Raycaster 2D vector hoa bang NumPy (~0.15 ms / 360 tia) mo phong dung RPLIDAR A1M8:
     - Tan so quet 7.81 Hz, nhieu do khoang cach Gaussian (sigma_r ~ 0.006-0.015 m),
     - Thua tia Poisson (~165-185 tia/vong -> ~62% valid tren 180 bin),
     - Mat tia phan xa guong goc liec (grazing-angle specular dropout) tren tuong formex trang,
     - Min-pooling chuan ROS REP-103 giu tron 4 chan khung sat 2 cm!
  3. Dong hoc Ackermann hieu chuan tu 600 doan chay thang that cua `jetracer_04`
     (v_gain_fwd=0.867 m/s, v_gain_rev=0.844 m/s, wheelbase=0.165m, max_steer=35 deg, tre ga/lai)
     va kiem tra va cham chinh xac theo hinh chu nhat xoay OBB (0.25m x 0.16m).
  4. Giao dien Gym-style (`reset()`, `step(action)`) + Domain Randomization san sang cho Buoc 3 (PPO/SAC/DAgger).
"""

from __future__ import print_function

import glob
import json
import math
import os
import sys

import numpy as np

# Cho phep import truc tiep tu 02_SENSE/src hoac repo deploy JetsonRacer_SS2_SEE_SENSE_DECIDE/src
_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_SENSE_DIR = os.path.dirname(_SIM_DIR)
_WORKSPACE_DIR = os.path.dirname(_SENSE_DIR)
_DEPLOY_SRC = os.path.join(_WORKSPACE_DIR, 'JetsonRacer_SS2_SEE_SENSE_DECIDE', 'src')
if os.path.isdir(_DEPLOY_SRC) and _DEPLOY_SRC not in sys.path:
    sys.path.insert(0, _DEPLOY_SRC)

try:
    from smart_city.lidar_io import canonical_angles_deg, resample_scan_minpool
except ImportError:
    _LOCAL_SRC = os.path.join(_SENSE_DIR, 'src')
    if _LOCAL_SRC not in sys.path:
        sys.path.insert(0, _LOCAL_SRC)
    from lidar_io import canonical_angles_deg, resample_scan_minpool


# =============================================================================
# 1. THONG SO HIEU CHUAN THUC TE TU `jetracer_04` (5,647 scans) + SA BAN CHINH THUC
# =============================================================================

DEFAULT_TRACK_DIMS = {
    'outer_lane_m': 0.725,      # Do thuc te LiDAR p50-p75 = 0.718-0.727m
    'inner_lane_m': 0.515,      # Do thuc te LiDAR p10-p25 = 0.506-0.516m
    'island_h_m': 0.650,        # 172 px * 0.00379 m/px
    'island_w_end_m': 1.320,    # ~352-360 px * 0.00379 m/px
    'island_w_mid_m': 1.680,    # 452 px * 0.00379 m/px
}

DEFAULT_VEHICLE_SPEC = {
    'length_m': 0.25,
    'width_m': 0.16,
    'wheelbase_m': 0.165,
    'max_steer_deg': 35.0,
    'lidar_x_offset_m': 0.0,
    'v_gain_fwd': 0.867,        # Do thuc te tu 600 doan chay thang jetracer_04
    'v_gain_rev': 0.844,        # Do thuc te tu 90 doan lui jetracer_04
    'tau_v_s': 0.14,            # Do tre quan tinh dong co
    'tau_steer_s': 0.09,        # Do tre servo lai
}

SENSOR_PROFILES = {
    'ideal': {
        'label': 'Ly tuong (360 tia sach)',
        'realistic_noise': False,
        'range_noise_std_m': 0.0,
        'base_keep_prob': 1.0,
        'grazing_angle_deg': 0.0,
        'grazing_width_deg': 4.0,
        'grazing_drop_max': 0.0,
        'range_fade_start_m': 4.0,
        'range_fade_span_m': 1.5,
        'range_fade_max': 0.0,
        'sector_drop_prob': 0.0,
    },
    'reallife_formex': {
        'label': 'Thuc te Standard 0x20 (150-195 pts, rang cua 1.4 deg + goc liec 41 deg)',
        'realistic_noise': True,
        'range_noise_std_m': 0.010,
        'base_keep_prob': 0.68,
        'grazing_angle_deg': 41.0,
        'grazing_width_deg': 4.2,
        'grazing_drop_max': 0.96,
        'range_fade_start_m': 2.30,
        'range_fade_span_m': 1.55,
        'range_fade_max': 0.65,
        'sector_drop_prob': 0.05,
    },
    'reallife_express': {
        'label': 'Thuc te Express 0x82 4kHz (220-290 pts, lien tuong gan + van giu goc liec 40 deg)',
        'realistic_noise': True,
        'range_noise_std_m': 0.009,
        'base_keep_prob': 0.95,
        'grazing_angle_deg': 40.0,
        'grazing_width_deg': 4.0,
        'grazing_drop_max': 0.94,
        'range_fade_start_m': 2.45,
        'range_fade_span_m': 1.50,
        'range_fade_max': 0.58,
        'sector_drop_prob': 0.03,
    },
    'reallife_extreme': {
        'label': 'Thuc te yeu nang (87-160 pts, rung sector)',
        'realistic_noise': True,
        'range_noise_std_m': 0.014,
        'base_keep_prob': 0.62,
        'grazing_angle_deg': 45.5,
        'grazing_width_deg': 3.5,
        'grazing_drop_max': 0.98,
        'range_fade_start_m': 1.85,
        'range_fade_span_m': 1.25,
        'range_fade_max': 0.80,
        'sector_drop_prob': 0.14,
    },
}

DEFAULT_SENSOR_SPEC = {
    'hz': 7.81,                 # Do thuc te tren RPLIDAR A1M8 jetracer_04 / data_lidar_reallife
    'n_raw_rays': 360,
    'n_canonical': 180,
    'min_range_m': 0.14,
    'max_range_m': 4.0,
    'sensor_profile': 'reallife_formex',
    'range_noise_std_m': 0.010, # Nhieu thuc te khi chay (~1.0 cm)
    'poisson_keep_prob': 0.68,  # Giu tuong thich nguoc; dung base_keep_prob cho mo hinh Formex
    'base_keep_prob': 0.68,     # Khop Standard 0x20 (2000Hz @ 7.8Hz -> ~150-195 pts tho/vong)
    'grazing_angle_deg': 41.0,  # Tuong formex trang bong mat tia manh khi goc toi < ~41 deg!
    'grazing_width_deg': 4.2,
    'grazing_drop_max': 0.96,
    'range_fade_start_m': 2.30, # Suy hao tin hieu tren 2.3m (khop data_lidar_reallife)
    'range_fade_span_m': 1.55,
    'range_fade_max': 0.65,
    'sector_drop_prob': 0.05,   # Xac suat rung 1 sector 26-48 deg (RPLIDAR A1M8 jitter)
    'angle_offset_deg': 0.0,
    'realistic_noise': True,
}

SCENARIO_NAMES = [
    'decide_race_optimal',
    'decide_lidar_tl_weave',
    'decide_cam_low_obstacles',
    'decide_slalom_two_lights',
    'photo_single_loop',
    'reallife_formex_track',
    'photo_t_deadend_branch2',
    'photo_layout',
    'clean_outer',
    'cap1_static',
    'cap2_multi',
    'cap3_unseen',
    'dead_end_trap',
    'slalom_narrow',
    't_junction_deep_deadend',
    'obstacle_blocked_reroute',
    'multi_deadend_maze',
    'l_bend_deadend_map',
    'random_maze_unseen',
]
A2_LEFT_DEADEND = 'a2_left_deadend'


def make_traffic_light_gantry(cx, cy, length_m=0.66, width_m=0.515, orientation='horizontal',
                              mode='auto', red_s=15.0, green_s=15.0, yellow_s=0.0,
                              phase_s=0.0, pole_r=0.014, height_m=0.38, gid=1, extra_faces=None):
    """Tao khung den giao thong 4 chan + 2 den doi chieu (hoac 3-4 chieu voi `extra_faces`).

    - Khung chu nhat DO (`x0, y0, x1, y1`) bac ngang tren cao (khong chan mat phang LiDAR,
      chi 4 chan sat mong `pole_r=1.4cm` o 4 goc mep hanh lang la vat can vat ly).
    - Cac vi tri den (hinh tron/oval) nam ben PHAI chieu di cua moi huong tiep can:
      * Huong ngang (`horizontal`): den trai nhin ve Tay (`west`, cho xe di Dong +x) o goc duoi-trai;
        den phai nhin ve Dong (`east`, cho xe di Tay -x) o goc tren-phai.
      * Huong doc (`vertical`): den duoi nhin ve Nam (`south`, cho xe di Bac +y) o goc duoi-phai;
        den tren nhin ve Bac (`north`, cho xe di Nam -y) o goc tren-trai.
      * `extra_faces`: them den o cac canh khac (vd `extra_faces=('south',)` cho giao lo 3 chieu!).
    """
    ori = 'vertical' if str(orientation).lower().startswith('v') else 'horizontal'
    cx = float(cx)
    cy = float(cy)
    length_m = max(0.32, min(1.20, float(length_m)))
    width_m = max(0.38, min(0.90, float(width_m)))
    pole_r = max(0.010, min(0.030, float(pole_r)))
    z_lamp = max(0.24, float(height_m) - 0.04)
    if ori == 'horizontal':
        x0, x1 = cx - 0.5 * length_m, cx + 0.5 * length_m
        y0, y1 = cy - 0.5 * width_m, cy + 0.5 * width_m
        primary_faces = ['west', 'east']
    else:
        x0, x1 = cx - 0.5 * width_m, cx + 0.5 * width_m
        y0, y1 = cy - 0.5 * length_m, cy + 0.5 * length_m
        primary_faces = ['south', 'north']

    inset_x = min(0.11, 0.22 * (x1 - x0))
    inset_y = min(0.11, 0.22 * (y1 - y0))
    face_defs = {
        'west':  {'face': 'west',  'x': round(x0, 3),           'y': round(y0 + inset_y, 3), 'facing_yaw': round(math.pi, 4),        'z': round(z_lamp, 3)},
        'east':  {'face': 'east',  'x': round(x1, 3),           'y': round(y1 - inset_y, 3), 'facing_yaw': 0.0,                      'z': round(z_lamp, 3)},
        'south': {'face': 'south', 'x': round(x1 - inset_x, 3), 'y': round(y0, 3),           'facing_yaw': round(-0.5 * math.pi, 4), 'z': round(z_lamp, 3)},
        'north': {'face': 'north', 'x': round(x0 + inset_x, 3), 'y': round(y1, 3),           'facing_yaw': round(0.5 * math.pi, 4),  'z': round(z_lamp, 3)},
    }
    extra_clean = []
    seen = set(primary_faces)
    lights = [dict(face_defs[f]) for f in primary_faces]
    for ef in (extra_faces or []):
        ef_s = str(ef).strip().lower()
        if ef_s in face_defs and ef_s not in seen:
            seen.add(ef_s)
            extra_clean.append(ef_s)
            lights.append(dict(face_defs[ef_s]))
    return {
        'id': int(gid),
        'orientation': ori,
        'cx': round(cx, 3),
        'cy': round(cy, 3),
        'length_m': round(length_m, 3),
        'width_m': round(width_m, 3),
        'x0': round(x0, 3), 'y0': round(y0, 3),
        'x1': round(x1, 3), 'y1': round(y1, 3),
        'height_m': round(float(height_m), 3),
        'pole_r': round(pole_r, 3),
        'mode': str(mode or 'auto').lower(),
        'red_s': round(max(1.0, float(red_s)), 2),
        'green_s': round(max(1.0, float(green_s)), 2),
        'yellow_s': 0.0,
        'phase_s': round(float(phase_s), 2),
        'extra_faces': extra_clean,
        'lights': lights,
    }


def eval_gantry_light(gantry, sim_t):
    """Tra ve `(color, rem_s)` hien tai cua khung den (CHI DO 15s <-> XANH 15s, khong co den vang)."""
    m = str(gantry.get('mode', 'auto')).lower()
    if m in ('red', 'green'):
        return m, 99.0
    r_s = max(0.5, float(gantry.get('red_s', 15.0)))
    g_s = max(0.5, float(gantry.get('green_s', 15.0)))
    cyc = r_s + g_s
    t = (float(sim_t) + float(gantry.get('phase_s', 0.0))) % cyc
    if t < r_s:
        return 'red', r_s - t
    return 'green', cyc - t


def _gantry_leg_circles(gantry):
    """4 chan sat mong tai 4 goc khung den (nam sat mep hanh lang de xe di lot ben duoi)."""
    x0, y0, x1, y1 = float(gantry['x0']), float(gantry['y0']), float(gantry['x1']), float(gantry['y1'])
    r = float(gantry.get('pole_r', 0.014))
    pad = min(0.016, r + 0.002)
    return [
        (x0 + pad, y0 + pad, r, 'gantry_leg'),
        (x1 - pad, y0 + pad, r, 'gantry_leg'),
        (x0 + pad, y1 - pad, r, 'gantry_leg'),
        (x1 - pad, y1 - pad, r, 'gantry_leg'),
    ]


# =============================================================================
# 2. MO HINH BAN DO 2D (DOAN TUONG + HINH TRON CHAN KHUNG SAT + OBSTACLES)
# =============================================================================

def _rect_segments(x0, y0, x1, y1):
    return [
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    ]


class TrackMap(object):
    """Ban do 2D gom tap doan tuong (N, 4) va tap tru tron (M, 3) + metadata."""

    def __init__(self, name, width_m, height_m, start_pose, islands=None,
                 barriers=None, obstacles=None, low_obstacles=None, circles=None,
                 extra_segments=None, waypoints=None, traffic_lights=None,
                 preferred_route=None, description=''):
        self.name = str(name)
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.start_pose = (float(start_pose[0]), float(start_pose[1]), float(start_pose[2]))
        self.islands = list(islands or [])       # list of (x0, y0, x1, y1)
        self.barriers = [tuple(float(v) for v in b) for b in (barriers or [])]
        self.obstacles = [tuple(float(v) for v in o) for o in (obstacles or [])]
        # Vat can THAP hon mat phang quet LiDAR (< 0.15m): LiDAR ban xuyen qua, CHI Camera nhin thay, va cham VAN TINH THAT!
        self.low_obstacles = [
            (float(o[0]), float(o[1]), float(o[2]), float(o[3]), float(o[4]) if len(o) > 4 else 0.06)
            for o in (low_obstacles or [])
        ]
        self.circles = [(float(c[0]), float(c[1]), float(c[2]),
                         str(c[3]) if len(c) > 3 else 'pole') for c in (circles or [])]
        self.extra_segments = list(extra_segments or [])
        self.waypoints = list(waypoints or [])   # optional reference loop waypoints [(x, y), ...]
        self.preferred_route = [(float(p[0]), float(p[1])) for p in (preferred_route or [])]
        self.traffic_lights = [dict(g) for g in (traffic_lights or [])]
        self.description = str(description)

        # Luu ban goc cua kich ban de khoi phuc khi nguoi dung bam "Mac dinh"
        self._default_barriers = list(self.barriers)
        self._default_obstacles = list(self.obstacles)
        self._default_low_obstacles = list(self.low_obstacles)
        self._default_circles = list(self.circles)
        self._default_traffic_lights = [dict(g) for g in self.traffic_lights]
        self.rebuild_geometry()

    def rebuild_geometry(self):
        """Xay dung lai mang NumPy segments/AABB sau khi chinh sua vach chan hoac vat can."""
        wall_segs = []
        wall_kinds = []  # 0=outer border, 1=green island, 2=white barrier, 3=chamfer
        # Tuong bao ngoai hinh chu nhat (dung nhu anh that sa ban thi)
        outer = _rect_segments(0.0, 0.0, self.width_m, self.height_m)
        wall_segs.extend(outer)
        wall_kinds.extend([0] * len(outer))
        for rx0, ry0, rx1, ry1 in self.islands:
            isegs = _rect_segments(rx0, ry0, rx1, ry1)
            wall_segs.extend(isegs)
            wall_kinds.extend([1] * len(isegs))
        for bx0, by0, bx1, by1 in self.barriers:
            wall_segs.append((float(bx0), float(by0), float(bx1), float(by1)))
            wall_kinds.append(2)
        for sx0, sy0, sx1, sy1 in self.extra_segments:
            wall_segs.append((float(sx0), float(sy0), float(sx1), float(sy1)))
            wall_kinds.append(3)

        segs = list(wall_segs)
        for ox0, oy0, ox1, oy1 in self.obstacles:
            segs.extend(_rect_segments(ox0, oy0, ox1, oy1))

        self.wall_segments = np.asarray(wall_segs, dtype=np.float32) if wall_segs else np.zeros((0, 4), dtype=np.float32)
        self._w_kind = np.asarray(wall_kinds, dtype=np.int32) if wall_kinds else np.zeros(0, dtype=np.int32)
        self.segments = np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 4), dtype=np.float32)
        # Doan canh vat can THAP (< LiDAR 0.15m): TACH RIENG khoi `self.segments` de LiDAR KHONG QUET THAY,
        # nhung `_check_pose_clearance()` VAN tinh va cham vat ly!
        low_segs = []
        for lo in self.low_obstacles:
            low_segs.extend(_rect_segments(lo[0], lo[1], lo[2], lo[3]))
        self.low_obs_segments = np.asarray(low_segs, dtype=np.float32) if low_segs else np.zeros((0, 4), dtype=np.float32)
        all_circles = list(self.circles)
        for g in self.traffic_lights:
            all_circles.extend(_gantry_leg_circles(g))
        if all_circles:
            self.circles_arr = np.asarray([[c[0], c[1], c[2]] for c in all_circles], dtype=np.float32)
        else:
            self.circles_arr = np.zeros((0, 3), dtype=np.float32)

        # Precompute vector doan tuong + AABB de raycast & kiem tra va cham nhanh
        if len(self.segments) > 0:
            self._s_ax = self.segments[:, 0]
            self._s_ay = self.segments[:, 1]
            self._s_dx = self.segments[:, 2] - self.segments[:, 0]
            self._s_dy = self.segments[:, 3] - self.segments[:, 1]
            s_len = np.hypot(self._s_dx, self._s_dy)
            self._s_len = np.maximum(s_len, 1e-6)
            self._s_tx = self._s_dx / self._s_len
            self._s_ty = self._s_dy / self._s_len
            self._s_xmin = np.minimum(self.segments[:, 0], self.segments[:, 2])
            self._s_xmax = np.maximum(self.segments[:, 0], self.segments[:, 2])
            self._s_ymin = np.minimum(self.segments[:, 1], self.segments[:, 3])
            self._s_ymax = np.maximum(self.segments[:, 1], self.segments[:, 3])
        else:
            self._s_ax = self._s_ay = self._s_dx = self._s_dy = np.zeros(0, dtype=np.float32)
            self._s_len = self._s_tx = self._s_ty = np.zeros(0, dtype=np.float32)
            self._s_xmin = self._s_xmax = self._s_ymin = self._s_ymax = np.zeros(0, dtype=np.float32)
        if len(self.wall_segments) > 0:
            self._w_ax = self.wall_segments[:, 0]
            self._w_ay = self.wall_segments[:, 1]
            self._w_dx = self.wall_segments[:, 2] - self.wall_segments[:, 0]
            self._w_dy = self.wall_segments[:, 3] - self.wall_segments[:, 1]
        else:
            self._w_ax = self._w_ay = self._w_dx = self._w_dy = np.zeros(0, dtype=np.float32)

    def snapshot_blockers(self):
        return {
            'barriers': [list(b) for b in self.barriers],
            'obstacles': [list(o) for o in self.obstacles],
            'low_obstacles': [list(o) for o in self.low_obstacles],
            'circles': [list(c) for c in self.circles],
            'traffic_lights': [dict(g) for g in self.traffic_lights],
        }

    def load_blockers(self, snap):
        self.barriers = [tuple(float(v) for v in b[:4]) for b in snap.get('barriers', [])]
        self.obstacles = [tuple(float(v) for v in o[:4]) for o in snap.get('obstacles', [])]
        if 'low_obstacles' in snap:
            self.low_obstacles = [
                (float(o[0]), float(o[1]), float(o[2]), float(o[3]), float(o[4]) if len(o) > 4 else 0.06)
                for o in snap.get('low_obstacles', [])
            ]
        self.circles = [(float(c[0]), float(c[1]), float(c[2]),
                         str(c[3]) if len(c) > 3 else 'cylinder') for c in snap.get('circles', [])]
        if 'traffic_lights' in snap:
            self.traffic_lights = [dict(g) for g in snap.get('traffic_lights', [])]
        self.rebuild_geometry()

    def is_inside_island(self, x, y, margin=0.01):
        for rx0, ry0, rx1, ry1 in self.islands:
            if (rx0 + margin) < x < (rx1 - margin) and (ry0 + margin) < y < (ry1 - margin):
                return True
        return False

    def compute_corridor_barrier(self, x, y, orientation='auto'):
        """Tinh doan vach chan tu khop hai ben tuong hanh lang tai diem (x, y)."""
        x = max(0.02, min(self.width_m - 0.02, float(x)))
        y = max(0.02, min(self.height_m - 0.02, float(y)))
        if self.is_inside_island(x, y):
            return None
        x_l, x_r = 0.0, self.width_m
        y_b, y_t = 0.0, self.height_m
        for rx0, ry0, rx1, ry1 in self.islands:
            if ry0 <= y <= ry1:
                if rx1 <= x:
                    x_l = max(x_l, rx1)
                if rx0 >= x:
                    x_r = min(x_r, rx0)
            if rx0 <= x <= rx1:
                if ry1 <= y:
                    y_b = max(y_b, ry1)
                if ry0 >= y:
                    y_t = min(y_t, ry0)
        span_x = x_r - x_l
        span_y = y_t - y_b
        ori = str(orientation or 'auto').lower()
        use_horiz = (ori == 'horizontal') or (ori == 'auto' and span_x <= span_y)
        max_len = 1.15
        if use_horiz:
            if span_x > max_len:
                half = 0.38
                x0 = max(x_l, x - half)
                x1 = min(x_r, x + half)
            else:
                x0, x1 = x_l, x_r
            return (round(x0, 3), round(y, 3), round(x1, 3), round(y, 3))
        if span_y > max_len:
            half = 0.38
            y0 = max(y_b, y - half)
            y1 = min(y_t, y + half)
        else:
            y0, y1 = y_b, y_t
        return (round(x, 3), round(y0, 3), round(x, 3), round(y1, 3))

    def add_barrier(self, x0, y0, x1, y1):
        x0 = max(0.0, min(self.width_m, float(x0)))
        y0 = max(0.0, min(self.height_m, float(y0)))
        x1 = max(0.0, min(self.width_m, float(x1)))
        y1 = max(0.0, min(self.height_m, float(y1)))
        if math.hypot(x1 - x0, y1 - y0) < 0.06:
            return None
        seg = (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3))
        self.barriers.append(seg)
        self.rebuild_geometry()
        return len(self.barriers) - 1

    def add_obstacle(self, cx, cy, w=0.20, h=0.20):
        w = max(0.06, min(1.20, float(w)))
        h = max(0.06, min(1.20, float(h)))
        cx = max(0.5 * w, min(self.width_m - 0.5 * w, float(cx)))
        cy = max(0.5 * h, min(self.height_m - 0.5 * h, float(cy)))
        box = (round(cx - 0.5 * w, 3), round(cy - 0.5 * h, 3),
               round(cx + 0.5 * w, 3), round(cy + 0.5 * h, 3))
        self.obstacles.append(box)
        self.rebuild_geometry()
        return len(self.obstacles) - 1

    def add_circle(self, cx, cy, r=0.07, kind='cylinder'):
        r = max(0.012, min(0.35, float(r)))
        cx = max(r, min(self.width_m - r, float(cx)))
        cy = max(r, min(self.height_m - r, float(cy)))
        item = (round(cx, 3), round(cy, 3), round(r, 3), str(kind or 'cylinder'))
        self.circles.append(item)
        self.rebuild_geometry()
        return len(self.circles) - 1

    def add_low_obstacle(self, cx, cy, w=0.16, h=0.16, height_m=0.06):
        """Dat vat can THAP (< LiDAR 15cm): LiDAR khong quet thay, CHI Camera nhin thay va ne!"""
        w = max(0.06, min(0.80, float(w)))
        h = max(0.06, min(0.80, float(h)))
        hz = max(0.025, min(0.12, float(height_m)))
        cx = max(0.5 * w, min(self.width_m - 0.5 * w, float(cx)))
        cy = max(0.5 * h, min(self.height_m - 0.5 * h, float(cy)))
        box = (round(cx - 0.5 * w, 3), round(cy - 0.5 * h, 3),
               round(cx + 0.5 * w, 3), round(cy + 0.5 * h, 3), round(hz, 3))
        self.low_obstacles.append(box)
        self.rebuild_geometry()
        return len(self.low_obstacles) - 1

    def add_traffic_light(self, cx, cy, orientation='auto', length_m=0.66,
                          mode='auto', red_s=15.0, green_s=15.0, yellow_s=0.0, phase_s=0.0):
        """Dat khung den giao thong (khung DO + 2 den XANH/DO) tu khop be rong hanh lang."""
        x = max(0.25, min(self.width_m - 0.25, float(cx)))
        y = max(0.25, min(self.height_m - 0.25, float(cy)))
        if self.is_inside_island(x, y):
            return None
        x_l, x_r = 0.0, self.width_m
        y_b, y_t = 0.0, self.height_m
        for rx0, ry0, rx1, ry1 in self.islands:
            if ry0 <= y <= ry1:
                if rx1 <= x:
                    x_l = max(x_l, rx1)
                if rx0 >= x:
                    x_r = min(x_r, rx0)
            if rx0 <= x <= rx1:
                if ry1 <= y:
                    y_b = max(y_b, ry1)
                if ry0 >= y:
                    y_t = min(y_t, ry0)
        span_x = x_r - x_l
        span_y = y_t - y_b
        ori = str(orientation or 'auto').lower()
        if ori == 'auto':
            ori = 'horizontal' if span_y <= span_x else 'vertical'
        if ori == 'horizontal':
            w_corr = min(0.85, max(0.46, span_y))
            cy_fit = 0.5 * (y_b + y_t) if span_y <= 0.90 else y
            cx_fit = x
        else:
            w_corr = min(0.85, max(0.46, span_x))
            cx_fit = 0.5 * (x_l + x_r) if span_x <= 0.90 else x
            cy_fit = y
        gid = max([int(g.get('id', 0)) for g in self.traffic_lights] + [0]) + 1
        g = make_traffic_light_gantry(
            cx_fit, cy_fit, length_m=length_m, width_m=w_corr, orientation=ori,
            mode=mode, red_s=red_s, green_s=green_s, yellow_s=yellow_s, phase_s=phase_s, gid=gid,
        )
        self.traffic_lights.append(g)
        self.rebuild_geometry()
        return len(self.traffic_lights) - 1

    def update_blocker(self, kind, idx, data):
        idx = int(idx)
        if kind == 'traffic_light' and 0 <= idx < len(self.traffic_lights):
            old = self.traffic_lights[idx]
            cx = float(data.get('cx', old['cx']))
            cy = float(data.get('cy', old['cy']))
            length_m = float(data.get('length_m', old['length_m']))
            width_m = float(data.get('width_m', old['width_m']))
            ori = str(data.get('orientation', old['orientation']))
            cx = max(0.25, min(self.width_m - 0.25, cx))
            cy = max(0.25, min(self.height_m - 0.25, cy))
            self.traffic_lights[idx] = make_traffic_light_gantry(
                cx, cy, length_m=length_m, width_m=width_m, orientation=ori,
                mode=data.get('mode', old.get('mode', 'auto')),
                red_s=data.get('red_s', old.get('red_s', 15.0)),
                green_s=data.get('green_s', old.get('green_s', 15.0)),
                yellow_s=0.0,
                phase_s=data.get('phase_s', old.get('phase_s', 0.0)),
                pole_r=old.get('pole_r', 0.014),
                height_m=old.get('height_m', 0.38),
                gid=old.get('id', idx + 1),
                extra_faces=data.get('extra_faces', old.get('extra_faces')),
            )
            self.rebuild_geometry()
            return True
        if kind == 'barrier' and 0 <= idx < len(self.barriers):
            x0 = max(0.0, min(self.width_m, float(data['x0'])))
            y0 = max(0.0, min(self.height_m, float(data['y0'])))
            x1 = max(0.0, min(self.width_m, float(data['x1'])))
            y1 = max(0.0, min(self.height_m, float(data['y1'])))
            if math.hypot(x1 - x0, y1 - y0) < 0.06:
                return False
            self.barriers[idx] = (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3))
            self.rebuild_geometry()
            return True
        if kind == 'obstacle' and 0 <= idx < len(self.obstacles):
            ox0, oy0, ox1, oy1 = self.obstacles[idx]
            w = float(data.get('w', ox1 - ox0))
            h = float(data.get('h', oy1 - oy0))
            w = max(0.06, min(1.20, w))
            h = max(0.06, min(1.20, h))
            cx = float(data.get('cx', 0.5 * (ox0 + ox1)))
            cy = float(data.get('cy', 0.5 * (oy0 + oy1)))
            cx = max(0.5 * w, min(self.width_m - 0.5 * w, cx))
            cy = max(0.5 * h, min(self.height_m - 0.5 * h, cy))
            self.obstacles[idx] = (round(cx - 0.5 * w, 3), round(cy - 0.5 * h, 3),
                                   round(cx + 0.5 * w, 3), round(cy + 0.5 * h, 3))
            self.rebuild_geometry()
            return True
        if kind == 'low_obstacle' and 0 <= idx < len(self.low_obstacles):
            ox0, oy0, ox1, oy1, ohz = self.low_obstacles[idx]
            w = max(0.06, min(0.80, float(data.get('w', ox1 - ox0))))
            h = max(0.06, min(0.80, float(data.get('h', oy1 - oy0))))
            hz = max(0.025, min(0.12, float(data.get('height_m', ohz))))
            cx = max(0.5 * w, min(self.width_m - 0.5 * w, float(data.get('cx', 0.5 * (ox0 + ox1)))))
            cy = max(0.5 * h, min(self.height_m - 0.5 * h, float(data.get('cy', 0.5 * (oy0 + oy1)))))
            self.low_obstacles[idx] = (
                round(cx - 0.5 * w, 3), round(cy - 0.5 * h, 3),
                round(cx + 0.5 * w, 3), round(cy + 0.5 * h, 3), round(hz, 3),
            )
            self.rebuild_geometry()
            return True
        if kind == 'circle' and 0 <= idx < len(self.circles):
            ocx, ocy, orad, okind = self.circles[idx]
            r = max(0.012, min(0.35, float(data.get('r', orad))))
            cx = max(r, min(self.width_m - r, float(data.get('cx', ocx))))
            cy = max(r, min(self.height_m - r, float(data.get('cy', ocy))))
            self.circles[idx] = (round(cx, 3), round(cy, 3), round(r, 3), okind)
            self.rebuild_geometry()
            return True
        return False

    def delete_blocker(self, kind, idx):
        idx = int(idx)
        if kind == 'traffic_light' and 0 <= idx < len(self.traffic_lights):
            self.traffic_lights.pop(idx)
            self.rebuild_geometry()
            return True
        if kind == 'barrier' and 0 <= idx < len(self.barriers):
            self.barriers.pop(idx)
            self.rebuild_geometry()
            return True
        if kind == 'obstacle' and 0 <= idx < len(self.obstacles):
            self.obstacles.pop(idx)
            self.rebuild_geometry()
            return True
        if kind == 'low_obstacle' and 0 <= idx < len(self.low_obstacles):
            self.low_obstacles.pop(idx)
            self.rebuild_geometry()
            return True
        if kind == 'circle' and 0 <= idx < len(self.circles):
            self.circles.pop(idx)
            self.rebuild_geometry()
            return True
        return False

    def clear_blockers(self, target='all'):
        t = str(target or 'all').lower()
        if t in ('barriers', 'all'):
            self.barriers = []
        if t in ('obstacles', 'all'):
            self.obstacles = []
        if t in ('low_obstacles', 'obstacles', 'all'):
            self.low_obstacles = []
        if t == 'all':
            # Giu lai 4 chan khung sat mac dinh, chi xoa cac tru them tay (hoac xoa het neu target='circles')
            self.circles = [c for c in self.circles if c[3] == 'metal_leg']
        elif t == 'circles':
            self.circles = []
        elif t == 'traffic_lights':
            self.traffic_lights = []
        self.rebuild_geometry()

    def restore_default_blockers(self):
        self.barriers = list(self._default_barriers)
        self.obstacles = list(self._default_obstacles)
        self.low_obstacles = list(self._default_low_obstacles)
        self.circles = list(self._default_circles)
        self.traffic_lights = [dict(g) for g in self._default_traffic_lights]
        self.rebuild_geometry()

    def to_dict(self):
        return {
            'name': self.name,
            'description': self.description,
            'width_m': round(self.width_m, 3),
            'height_m': round(self.height_m, 3),
            'start_pose': [round(v, 3) for v in self.start_pose],
            'islands': [[round(v, 3) for v in r] for r in self.islands],
            'barriers': [[round(v, 3) for v in b] for b in self.barriers],
            'obstacles': [[round(v, 3) for v in o] for o in self.obstacles],
            'low_obstacles': [[round(v, 3) for v in o] for o in self.low_obstacles],
            'circles': [[round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3),
                         str(c[3]) if len(c) > 3 else 'pole'] for c in self.circles],
            'traffic_lights': [dict(g) for g in self.traffic_lights],
            'extra_segments': [[round(v, 3) for v in s] for s in self.extra_segments],
            'waypoints': [[round(float(w[0]), 3), round(float(w[1]), 3)] for w in self.waypoints],
            'preferred_route': [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in self.preferred_route],
        }


def _official_base_geometry(dims=None):
    """Tra ve kich thuoc 6 dao va toa do cac hanh lang cua Sa ban Smart City chinh thuc."""
    d = dict(DEFAULT_TRACK_DIMS)
    if dims:
        d.update(dims)
    ol = float(d['outer_lane_m'])
    il = float(d['inner_lane_m'])
    ih = float(d['island_h_m'])
    we = float(d['island_w_end_m'])
    wm = float(d['island_w_mid_m'])

    # Truc X (trai -> phai): [0..ol] | col0 | cross1 | col1 | cross2 | col2 | [..W]
    x_c0_0 = ol
    x_c0_1 = x_c0_0 + we
    x_c1_0 = x_c0_1 + il
    x_c1_1 = x_c1_0 + wm
    x_c2_0 = x_c1_1 + il
    x_c2_1 = x_c2_0 + we
    W = x_c2_1 + ol

    # Truc Y (duoi -> tren): [0..ol] | bot_row | mid_alley | top_row | [..H]
    y_b0 = ol
    y_b1 = y_b0 + ih
    y_t0 = y_b1 + il
    y_t1 = y_t0 + ih
    H = y_t1 + ol

    islands = [
        (x_c0_0, y_t0, x_c0_1, y_t1),  # 0: top-left  I_00
        (x_c1_0, y_t0, x_c1_1, y_t1),  # 1: top-mid   I_01
        (x_c2_0, y_t0, x_c2_1, y_t1),  # 2: top-right I_02
        (x_c0_0, y_b0, x_c0_1, y_b1),  # 3: bot-left  I_10
        (x_c1_0, y_b0, x_c1_1, y_b1),  # 4: bot-mid   I_11
        (x_c2_0, y_b0, x_c2_1, y_b1),  # 5: bot-right I_12
    ]
    meta = {
        'W': W, 'H': H, 'ol': ol, 'il': il, 'ih': ih,
        'x_c0_0': x_c0_0, 'x_c0_1': x_c0_1,
        'x_c1_0': x_c1_0, 'x_c1_1': x_c1_1,
        'x_c2_0': x_c2_0, 'x_c2_1': x_c2_1,
        'y_b0': y_b0, 'y_b1': y_b1, 'y_t0': y_t0, 'y_t1': y_t1,
        'x_mid_left': 0.5 * ol,
        'x_mid_cross1': 0.5 * (x_c0_1 + x_c1_0),
        'x_mid_cross2': 0.5 * (x_c1_1 + x_c2_0),
        'x_mid_right': W - 0.5 * ol,
        'y_mid_bot': 0.5 * ol,
        'y_mid_center': 0.5 * (y_b1 + y_t0),
        'y_mid_top': H - 0.5 * ol,
    }
    return islands, meta


def _metal_frame_poles(cx, cy, half_x=0.34, half_y=0.32, pole_r=0.014):
    """4 chan khung sat mong (~2.8cm duong kinh) dat ngay nga tu nhu anh sa ban thi."""
    return [
        (cx - half_x, cy - half_y, pole_r, 'metal_leg'),
        (cx + half_x, cy - half_y, pole_r, 'metal_leg'),
        (cx - half_x, cy + half_y, pole_r, 'metal_leg'),
        (cx + half_x, cy + half_y, pole_r, 'metal_leg'),
    ]


def _make_box(cx, cy, sx, sy):
    return (cx - 0.5 * sx, cy - 0.5 * sy, cx + 0.5 * sx, cy + 0.5 * sy)


def build_scenario(name='photo_single_loop', seed=42, dims=None):
    """Tao ban do kiem thu cho Bai 2 - SENSE (tuy chon seed cho Cap 3 ngau nhien)."""
    rng = np.random.RandomState(int(seed))
    islands, m = _official_base_geometry(dims=dims)
    W, H = m['W'], m['H']
    name = str(name).strip().lower()

    # Khung sat 4 chan tai giao lo phai (cross2 x mid_center) nhu anh thuc te
    frame_cx = m['x_mid_cross2'] + 0.04
    frame_cy = m['y_mid_center']
    frame_poles = _metal_frame_poles(frame_cx, frame_cy, half_x=0.33, half_y=0.30, pole_r=0.014)

    # 4 vach ngan chinh theo anh thuc te sa ban thi (media_1797931097814_91e48f4c.jpg):
    # - W1: Chan hanh lang giua ben trai (giua I_00 va I_10, cach mep phai I_00 ~0.35m)
    # - W2: Chan nhanh ngang tren-trai (giua I_00 va I_01)
    # - W3: Chan duong bao duoi (noi tu duoi I_11 xuong tuong bao duoi)
    # - W4: Chan nhanh ngang duoi-phai (giua I_11 va I_12, ngay duoi khung sat)
    w1_left_mid = (m['x_c0_1'] - 0.35, m['y_b1'], m['x_c0_1'] - 0.35, m['y_t0'])
    w2_top_c1 = (m['x_c0_1'], m['y_t0'] + 0.30, m['x_c1_0'], m['y_t0'] + 0.30)
    w3_bot_outer = (m['x_c1_0'] + 0.35, 0.0, m['x_c1_0'] + 0.35, m['y_b0'])
    w4_bot_c2 = (m['x_c1_1'], m['y_b1'] - 0.25, m['x_c2_0'], m['y_b1'] - 0.25)
    # Them vach chan tuy chon de ep 1 vong don duy nhat (khong bi re nham vao nhanh phu):
    w5_top_c2 = (m['x_c1_1'], m['y_t0'] + 0.30, m['x_c2_0'], m['y_t0'] + 0.30)
    w6_left_entry = (m['x_c0_0'], m['y_b1'], m['x_c0_0'], m['y_t0'])
    w7_right_mid_entry = (m['x_c2_0'], m['y_b1'], m['x_c2_0'], m['y_t0'])

    if name == 'decide_race_optimal':
        # Lo trinh thi dau toi uu (khop 100% ban do & duong vang cua nguoi dung):
        # - START tai duong bao TREN-PHAI (phia tren dao I_02), quay mui di TAY (-x)!
        # - 2 Khung den giao thong 15s DO <-> 15s XANH:
        #   * Khung 1 (cross1 x mid_center): 3 mat den (Tay + Dong + NAM cho xe tu cross1 len!).
        #   * Khung 2 (cross2 x mid_center, tren 4 chan khung sat hong): 2 mat den (Tay + Dong), lech pha Khung 1!
        # - Vat can CAO (do, LiDAR thay): cap hop tren I_01 (luon duoi) + cap hop tren I_00 (luon tren).
        # - Vat can THAP 6cm (vang, CHI Camera thay): cap hop duoi I_10 (luon tren), cap hop duoi I_01 (luon duoi), hop tren I_12 (luon tren).
        # - Lo trinh vang toi uu (CCW nhanh nhat): Start -> Tren (Tay) -> Trai (Nam) -> Duoi (Dong) -> re trai len cross1
        #   (bo qua nhanh cut w3) -> qua Den 1 (mat Nam) -> re phai hanh lang giua -> qua Den 2 (mat Tay) -> Phai (Bac) -> ve Start!
        ch = 0.42
        corner_chamfers = [
            (0.0, ch, ch, 0.0),
            (W - ch, 0.0, W, ch),
            (W, H - ch, W - ch, H),
            (ch, H, 0.0, H - ch),
        ]
        barriers = [
            (m['x_c0_0'] + 0.58, m['y_b1'], m['x_c0_0'] + 0.58, m['y_t0']),      # Vach giua I_00/I_10
            (m['x_c0_1'], m['y_t0'] + 0.05, m['x_c1_0'], m['y_t0'] + 0.05),      # w2 chan phia tren cross1
            (m['x_c1_1'] - 0.02, 0.0, m['x_c1_1'] - 0.02, m['y_b0']),            # w3 chan ngo cut duoi-phai
            w4_bot_c2,
            w5_top_c2,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),                              # Chan duong phai-duoi de ep len Bac
        ]
        # 2 Khung den giao thong (15s DO <-> 15s XANH, khong co vang):
        # - Khung 1 om sat 4 goc dao I_00/I_01/I_10/I_11 (de 4 chan khung khong thu hep hem 0.515m),
        #   co them mat den NAM (`extra_faces=('south',)`) cho xe tu cross1 len!
        # - Khung 2 dat tai cross2 (4 chan sat hong), lech pha 15s so voi Khung 1 (Khung 1 DO <-> Khung 2 XANH).
        tl_gantries = [
            make_traffic_light_gantry(
                cx=m['x_mid_cross1'],
                cy=m['y_mid_center'],
                length_m=m['il'] + 0.14,
                width_m=m['il'] + 0.14,
                orientation='horizontal',
                mode='auto',
                red_s=15.0,
                green_s=15.0,
                yellow_s=0.0,
                phase_s=2.0,
                pole_r=0.014,
                gid=1,
                extra_faces=('south',),
            ),
            make_traffic_light_gantry(
                cx=m['x_mid_cross2'] + 0.04,
                cy=m['y_mid_center'],
                length_m=0.66,
                width_m=m['il'] + 0.05,
                orientation='horizontal',
                mode='auto',
                red_s=15.0,
                green_s=15.0,
                yellow_s=0.0,
                phase_s=17.0,
                pole_r=0.014,
                gid=2,
            ),
        ]
        # Vat can CAO (do, LiDAR thay) — 2 cap hop chong nhu anh nguoi dung (con khe ~0.405m):
        obs = [
            # Cap 1: tren I_01 sat tuong tren -> luon ben DUOI
            _make_box(m['x_c1_0'] + 0.72, H - 0.085, 0.15, 0.15),
            _make_box(m['x_c1_0'] + 0.72, H - 0.245, 0.15, 0.15),
            # Cap 2: tren I_00 sat mep dao -> luon ben TREN
            _make_box(m['x_c0_0'] + 0.90, m['y_t1'] + 0.085, 0.15, 0.15),
            _make_box(m['x_c0_0'] + 0.90, m['y_t1'] + 0.245, 0.15, 0.15),
        ]
        # Vat can THAP 6cm (< LiDAR 15cm, CHI Camera thay & ne!):
        low_obs = [
            # Cap 3: duoi I_10 sat tuong duoi -> Camera luon ben TREN
            _make_box(m['x_c0_0'] + 0.44, 0.08, 0.14, 0.14) + (0.06,),
            _make_box(m['x_c0_0'] + 0.44, 0.23, 0.14, 0.14) + (0.06,),
            # Cap 4: hanh lang giua sat day I_01 -> Camera luon ben DUOI
            _make_box(m['x_c1_0'] + 0.88, m['y_t0'] - 0.08, 0.14, 0.14) + (0.06,),
            _make_box(m['x_c1_0'] + 1.04, m['y_t0'] - 0.08, 0.14, 0.14) + (0.06,),
            # Hop 5: hanh lang phai-giua sat dinh I_12 -> Camera luon ben TREN
            _make_box(m['x_c2_0'] + 0.82, m['y_b1'] + 0.08, 0.14, 0.14) + (0.06,),
        ]
        # Vi tri xuat phat MOI: TREN-PHAI (phia tren dao I_02), quay mui di TAY (-x)!
        start = (m['x_c2_0'] + 0.62, m['y_mid_top'], math.pi)
        wps = [
            (m['x_c1_0'] + 0.72, m['y_t1'] + 0.21),
            (m['x_c0_0'] + 0.90, H - 0.21),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
        ]
        # Duong vang uu tien (lo trinh chay nhanh nhat theo ban ve nguoi dung)
        pref_route = [
            (start[0], start[1]),
            (m['x_c1_1'] + 0.10, m['y_mid_top']),
            (m['x_c1_0'] + 1.08, m['y_mid_top'] - 0.05),
            (m['x_c1_0'] + 0.72, m['y_t1'] + 0.20),
            (m['x_c1_0'] + 0.25, m['y_t1'] + 0.22),
            (m['x_c0_1'] + 0.15, m['y_mid_top'] + 0.06),
            (m['x_c0_0'] + 0.90, H - 0.19),
            (m['x_c0_0'] + 0.20, m['y_mid_top'] + 0.05),
            (m['x_mid_left'] + 0.06, m['y_mid_top'] - 0.14),
            (m['x_mid_left'], m['y_mid_center']),
            (m['x_mid_left'] + 0.06, m['y_mid_bot'] + 0.12),
            (m['x_c0_0'] + 0.44, m['y_b0'] - 0.20),
            (m['x_c0_1'] - 0.10, m['y_mid_bot'] + 0.08),
            (m['x_mid_cross1'], m['y_mid_bot'] + 0.10),
            (m['x_mid_cross1'], m['y_mid_center'] - 0.04),
            (m['x_c1_0'] + 0.30, m['y_mid_center'] - 0.02),
            (m['x_c1_0'] + 0.96, m['y_b1'] + 0.18),
            (m['x_c1_1'] - 0.15, m['y_mid_center'] - 0.02),
            (m['x_mid_cross2'] + 0.04, m['y_mid_center']),
            (m['x_c2_0'] + 0.82, m['y_t0'] - 0.18),
            (m['x_mid_right'] - 0.04, m['y_mid_center'] + 0.06),
            (m['x_mid_right'], m['y_t0'] + 0.45),
            (m['x_mid_right'] - 0.10, m['y_mid_top'] - 0.08),
            (start[0], start[1]),
        ]
        return TrackMap(
            name='decide_race_optimal', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, obstacles=obs, low_obstacles=low_obs,
            circles=list(frame_poles), extra_segments=corner_chamfers,
            waypoints=wps, traffic_lights=tl_gantries, preferred_route=pref_route,
            description='Lo trinh thi dau toi uu: Start Tren-Phai + 2 Khung den (3 chieu tai cross1) + Vat cao & Vat thap 6cm.'
        )

    if name == 'decide_lidar_tl_weave':
        # Bai 3 - DECIDE (khop 100% ban ve nguoi dung):
        # - Khung den DO + 2 den doi chieu (hinh tron/oval) dat ngay hanh lang giua I_01 / I_11!
        # - LiDAR 2D do duong + ne vat can luon sang TRAI / PHAI tuy vat can (ca duong ngoai 0.725m & hem 0.515m)!
        # - Camera CHI nhan dien den xanh/do de DUNG truoc khung den khi DO va DI khi XANH!
        ch = 0.42
        corner_chamfers = [
            (0.0, ch, ch, 0.0),
            (W - ch, 0.0, W, ch),
            (W, H - ch, W - ch, H),
            (ch, H, 0.0, H - ch),
        ]
        barriers = [
            w1_left_mid,
            (m['x_c0_1'], m['y_t0'] + 0.12, m['x_c1_0'], m['y_t0'] + 0.12),
            (m['x_c1_0'] + 1.25, 0.0, m['x_c1_0'] + 1.25, m['y_b0']),
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        # Khung den giao thong DO dat giua I_01 va I_11 (dung vi tri trong anh ve cua nguoi dung!)
        # CHI CO DO (15s) <-> XANH (15s). phase_s=28.0 -> DO trong [2..17s] & [32..47s] -> ca Express lan Formex deu gap DEN DO!
        tl_gantries = [
            make_traffic_light_gantry(
                cx=0.5 * (m['x_c1_0'] + m['x_c1_1']),
                cy=m['y_mid_center'],
                length_m=0.66,
                width_m=m['il'],
                orientation='horizontal',
                mode='auto',
                red_s=15.0,
                green_s=15.0,
                yellow_s=0.0,
                phase_s=28.0,
                pole_r=0.014,
                gid=1,
            ),
        ]
        # Vat can ep luon ca ben TRAI lan ben PHAI + giua lan (nhung KHONG chan kin loi di):
        obs = [
            # 1. Hem trong giua I_02/I_12 (sau khung den): hop sat mep phai -> luon sang TRAI trong hem 0.515m
            _make_box(m['x_c2_0'] + 0.65, m['y_b1'] + 0.08, 0.14, 0.14),
            # 2. Duong tren (di Tay -x): hop sat mep phai (tuong tren) -> luon sang TRAI
            _make_box(m['x_c1_1'] - 0.15, H - 0.13, 0.16, 0.20),
            # 3. Duong tren (di Tay -x): hop sat mep trai (dao I_01) -> luon sang PHAI
            _make_box(m['x_c1_0'] + 0.15, m['y_t1'] + 0.13, 0.16, 0.20),
            # 4. Duong tren-trai (di Tay -x): hop chinh giua lan -> tu chon ben luon TRAI/PHAI
            _make_box(m['x_c0_0'] + 0.55, m['y_mid_top'], 0.16, 0.16),
        ]
        # 5. Duong ngoai trai (di Nam -y): tru tron sat mep phai -> luon sang TRAI
        circs = list(frame_poles) + [
            (0.14, m['y_mid_center'] + 0.05, 0.075, 'cylinder'),
        ]
        # 6. Vat can THAP (cao 6cm < LiDAR 15cm): LiDAR ban xuyen qua, CHI Camera nhin thay & ne!
        low_obs = [
            _make_box(W - 0.14, m['y_mid_center'] + 0.55, 0.16, 0.16) + (0.06,),
            _make_box(m['x_c2_0'] + 0.45, m['y_t1'] + 0.14, 0.16, 0.18) + (0.06,),
        ]
        start = (m['x_mid_left'] + 0.45, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='decide_lidar_tl_weave', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, obstacles=obs, low_obstacles=low_obs, circles=circs,
            extra_segments=corner_chamfers, waypoints=wps, traffic_lights=tl_gantries,
            description='Bai 3 DECIDE: Camera dan duong nhanh + Den 15s + Ne vat can thap 6cm + LiDAR luon vat can cao.'
        )

    if name == 'decide_cam_low_obstacles':
        # Kich ban chuyen biet kiem thu VAT CAN THAP (< LiDAR 15cm):
        # 5 vat can thap (cao 6cm) trai deu Trai / Phai / Giua lan / Hem 0.515m — LiDAR HOAN TOAN KHONG THAY!
        base = build_scenario('decide_lidar_tl_weave', seed=seed, dims=dims)
        low_only = [
            # 1. Hem giua 0.515m (sau khung den): vat thap sat mep phai -> Camera ne sang TRAI
            _make_box(m['x_c2_0'] + 0.60, m['y_b1'] + 0.09, 0.14, 0.14) + (0.06,),
            # 2. Duong phai di Bac: vat thap sat mep phai -> Camera ne sang TRAI
            _make_box(W - 0.14, m['y_mid_center'] + 0.55, 0.16, 0.16) + (0.06,),
            # 3. Duong tren di Tay: vat thap sat mep trai -> Camera ne sang PHAI
            _make_box(m['x_c2_0'] + 0.35, m['y_t1'] + 0.14, 0.16, 0.18) + (0.06,),
            # 4. Duong tren giua (di Tay): vat thap nam CHINH GIUA LAN -> Camera tu chon ben ne!
            _make_box(m['x_c1_0'] + 0.70, m['y_mid_top'], 0.16, 0.16) + (0.06,),
            # 5. Duong ngoai trai (di Nam): vat thap sat mep phai -> Camera ne sang TRAI
            _make_box(0.14, m['y_mid_center'] + 0.10, 0.16, 0.16) + (0.06,),
        ]
        return TrackMap(
            name='decide_cam_low_obstacles', width_m=W, height_m=H, start_pose=base.start_pose,
            islands=base.islands, barriers=base.barriers, obstacles=[], low_obstacles=low_only,
            circles=list(frame_poles), extra_segments=base.extra_segments,
            waypoints=base.waypoints, traffic_lights=base.traffic_lights,
            description='Kiem thu vat can THAP (6cm < LiDAR 15cm): 5 khoi vat can thap Trai/Phai/Giua — CHI Camera thay & ne!'
        )

    if name == 'decide_slalom_two_lights':
        # Bai 3 DECIDE nang cao: 2 KHUNG DEN (hem giua di Dong + duong tren di Tay) + slalom vat can day dac!
        base = build_scenario('decide_lidar_tl_weave', seed=seed, dims=dims)
        tl2 = list(base.traffic_lights) + [
            make_traffic_light_gantry(
                cx=m['x_c1_0'] + 0.40,
                cy=m['y_mid_top'],
                length_m=0.66,
                width_m=m['ol'],
                orientation='horizontal',
                mode='auto',
                red_s=15.0,
                green_s=15.0,
                yellow_s=0.0,
                phase_s=17.0,
                pole_r=0.014,
                gid=2,
            ),
        ]
        obs2 = [
            _make_box(m['x_c2_0'] + 0.65, m['y_t0'] - 0.08, 0.14, 0.14),
            _make_box(m['x_c2_0'] + 0.35, H - 0.13, 0.16, 0.20),
            _make_box(m['x_c0_0'] + 0.55, m['y_t1'] + 0.13, 0.16, 0.20),
            _make_box(m['x_c0_0'] - 0.15, m['y_mid_center'] - 0.20, 0.16, 0.18),
        ]
        return TrackMap(
            name='decide_slalom_two_lights', width_m=W, height_m=H, start_pose=base.start_pose,
            islands=base.islands, barriers=base.barriers, obstacles=obs2, circles=base.circles,
            extra_segments=base.extra_segments, waypoints=base.waypoints, traffic_lights=tl2,
            description='Bai 3 DECIDE nang cao: 2 khung den giao thong (giua + tren) & slalom vat can Trai/Phai.'
        )

    if name == 'clean_outer':
        # Vong ngoai tron tru (dong tat ca nhanh ngang vao trong)
        barriers = [
            (m['x_c0_0'], m['y_b1'], m['x_c0_0'], m['y_t0']),
            (m['x_c2_1'], m['y_b1'], m['x_c2_1'], m['y_t0']),
            (m['x_c0_1'], m['y_t1'], m['x_c1_0'], m['y_t1']),
            (m['x_c1_1'], m['y_t1'], m['x_c2_0'], m['y_t1']),
            (m['x_c0_1'], m['y_b0'], m['x_c1_0'], m['y_b0']),
            (m['x_c1_1'], m['y_b0'], m['x_c2_0'], m['y_b0']),
        ]
        start = (m['x_c1_0'] + 0.5, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_right'], m['y_mid_bot']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='clean_outer', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, waypoints=wps,
            description='Vong ngoai tron tru (hanh lang 0.725m, dong het nhanh trong).'
        )

    if name == 'photo_single_loop':
        # Bo cuc giong anh sa ban thi, ep thanh 1 vong lien tuc duy nhat di xuyen hanh lang trong 0.515m + khung sat!
        # Duong di CCW: Xuat phat duoi-phai (ben phai W3) -> di phai -> len tren qua phai -> di trai duong tren ->
        # xuong ben trai (W6 chan vao ngo cut) -> di phai duong duoi den W3 -> re len qua cross1 ->
        # di thang vao hanh lang giua 0.515m -> qua khung sat 4 chan (W4 & W5 dong) ->
        # ra duong phai giua I_02/I_12 -> re xuong quanh I_12 ve dich!
        barriers = [
            w1_left_mid, w2_top_c1, w3_bot_outer, w4_bot_c2, w5_top_c2, w6_left_entry,
            # Chan doan tren cua duong bao phai khong can, xe ra khoi I_02/I_12 se re xuong ve start:
            # nhung neu xe di tu start (duoi-phai) di len phia ngoai phai, no can di thang len tren!
            # Vi vay KHONG chan w7; thay vao do de di het 1 vong khep kin khong re nham:
            # Start o duoi-trai -> len cross1 -> hanh lang giua -> qua khung sat -> ra phai -> len tren -> trai -> xuong -> ve start!
        ]
        # Kiem tra topo cua bo vach [w1, w2, w3, w4, w5, w6]:
        # - Phia duoi W3: ben phai W3 thong sang duong phai, di len gap nga 3 o (x_mid_right, y_mid_center).
        #   De la 1 vong DON tuyet doi khong co nga 3: ta chan luon doan duong phai duoi (hoac duong phai tren)
        #   hoac dat w_right_upper chan giua duong phai va duong tren -> KHONG, neu chan giua duong phai & duong tren
        #   thi khong len duong tren duoc.
        #   Xem ky anh that:
        #   Tu duong bao tren (top) -> di xuong ben phai -> vao giua I_02/I_12? Hay di qua cross2 tren (w5 MO) ->
        #   ra hanh lang giua -> qua cross1 duoi -> duong bao duoi-trai -> len ben trai -> ve duong bao tren!
        #   YES!! KIEM TRA VONG DO:
        #   Vong don khong co bat ky nga 3 nao:
        #   Chan [w2_top_c1, w3_bot_outer, w4_bot_c2, w6_left_entry, w7_right_mid_exit]!
        #   Trace vong CCW bat dau o top-mid (di sang TRAI):
        #     1. Top lane (di TRAI qua I_01, I_00)
        #     2. Left outer lane (di XUONG qua I_00, I_10; w6 chan loi vao giua)
        #     3. Bottom-left lane (di PHAI duoi I_10; w3 chan di tiep duoi I_11)
        #     4. Cross1 lower (di LEN giua I_10 va I_11; w1 chan ben trai, w2 chan len tren!)
        #     5. Center alley (di PHAI giua I_01 va I_11 -> qua KHUNG SAT 4 CHAN! w4 chan xuong duoi, w7 chan ra phai!)
        #     6. Cross2 upper (di LEN giua I_01 va I_02) -> HOAC mo w7 va dong w5 + dong doan duoi ben phai!
        #   Cach 2 (di xuyen ca phia phai): dong [w1, w2, w3, w4, w5, w6] va them vach chan duong phai phia duoi I_12?
        #   Khong, cach 1 di qua ca: outer top, outer left, outer bot-left, inner cross1, inner center + 4-leg metal frame, inner cross2 -> ve top!
        #   Va cach 2 (dung nhu anh): bat dau o bot-right -> len outer right -> top -> left -> bot-left -> cross1 -> center -> khung sat -> cross2(w5 mo) hoac right-mid -> ve!
        #   Chon topo 1 vong don TUYET DOI (0 nga 3) di qua ca hanh lang rong 0.725m + hanh lang hep 0.515m + khung sat 4 chan!
        barriers = [
            w1_left_mid,
            w2_top_c1,
            w3_bot_outer,
            w4_bot_c2,
            w6_left_entry,
            # Dong duong phai phia tren (tu I_02 sang tuong phai) de xe di:
            # Start (duoi-phai) -> len outer-right -> re TRAI vao giua I_02/I_12 -> qua KHUNG SAT ->
            # qua hanh lang giua -> re XUONG cross1 (w1, w2 chan) -> bot-left -> len outer-left ->
            # top lane (qua I_00, I_01, I_02) -> ... oh can noi lai top->right!
            # Vay cach sach nhat 100% khong nga 3:
            # Dong: w1_left_mid, w2_top_c1, w3_bot_outer, w4_bot_c2, w6_left_entry,
            #       va dong cua vao ben phai o giua (x_c2_1..W tai y_t0? Khong, dong giua I_02/I_12 o w7_right_mid_exit)
            #       va dong phia tren cross2? Khong -> mo cross2 len top, dong phia phai cua cross2 o top: (x_c2_0, y_t1, x_c2_0, H)!
            #   Hay tot hon: dung duong ngoai ben phai!
            #   Mo w7 (giua I_02/I_12), dong w5 (giua I_01/I_02), dong doan duong phai phia tren I_02? Khong can!
            #   Xem: neu dong [w1, w2, w3, w4, w6, w7_right_mid_exit] + (x_c2_0, y_t1, x_c2_0, H) -> bo I_02/I_12 (nho qua).
            #   Con neu dong [w1, w2, w3, w4, w5, w6] + chan tren-phai (m['x_c2_1'], m['y_t0'], W, m['y_t0']) ->
            #   Trace: Khong, luc do top khong noi sang right.
            #   Vay cach 100% di het 6 dao thanh 1 VONG LON DUY NHAT (17m!):
            #     Start (x_mid_cross1 + 0.5, y_mid_top, pi) di TRAI tren top lane:
            #     top (trai) -> outer-left (xuong) -> bot-left (phai) -> cross1 (len) ->
            #     center alley (phai, qua KHUNG SAT) -> giua I_02/I_12 (phai) ->
            #     outer-right (len, dong doan xuong duoi I_12 tai y=y_b1!) -> top (trai) -> VE START!
        ]
        barriers = [
            w1_left_mid,
            w2_top_c1,
            w3_bot_outer,
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),  # Dong nhanh cut ben duoi phai de thanh 1 vong don hoan hao
        ]
        start = (m['x_c1_0'] + 0.80, m['y_mid_top'], math.pi)
        wps = [
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_c1_0'] + 0.80, m['y_mid_top']),
        ]
        return TrackMap(
            name='photo_single_loop', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, circles=frame_poles, waypoints=wps,
            description='Bo cuc anh sa ban thi (1 vong don khep kin ~15.5m: hanh lang 0.725m + 0.515m + khung sat 4 chan).'
        )

    if name == 'reallife_formex_track':
        # Tai tao 1:1 sa ban thuc te trong bo anh `data_lidar_reallife`:
        # - 4 goc ngoai vat cheo 45 deg (tuong formex trang goc do-trang nhu anh chup thuc te),
        # - Vach chan ngan sau nga ba duoi (w3 ~0.68m), w1 & w2 chan cross1, w4/w5/w6/w_rb.
        ch = 0.42
        corner_chamfers = [
            (0.0, ch, ch, 0.0),
            (W - ch, 0.0, W, ch),
            (W, H - ch, W - ch, H),
            (ch, H, 0.0, H - ch),
        ]
        barriers = [
            w1_left_mid,
            (m['x_c0_1'], m['y_t0'] + 0.12, m['x_c1_0'], m['y_t0'] + 0.12),
            (m['x_c1_0'] + 0.68, 0.0, m['x_c1_0'] + 0.68, m['y_b0']),
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        start = (m['x_mid_left'] + 0.45, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='reallife_formex_track', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, extra_segments=corner_chamfers,
            circles=frame_poles, waypoints=wps,
            description='Sa ban Formex thuc te (data_lidar_reallife): 4 goc ngoai vat 45 deg + vach chan that.'
        )

    if name == 'photo_t_deadend_branch2':
        # Tai tao 1:1 tinh huong anh chup thuc te (Nhanh 1 phia truoc bi chan ~1.25m sau cua vao Duong so 2 ben trai):
        # Xe di thang ngang qua Duong so 2 -> luu Checkpoint A1 + BAN DO LIDAR DA VE CUA DUONG SO 2 ->
        # vao Nhanh 1 thay bi chan kin -> lui theo vet ve A1 -> nap lai ban do da luu -> khoa Nhanh 1 & re vao Duong so 2!
        ch = 0.42
        corner_chamfers = [
            (0.0, ch, ch, 0.0),
            (W - ch, 0.0, W, ch),
            (W, H - ch, W - ch, H),
            (ch, H, 0.0, H - ch),
        ]
        barriers = [
            w1_left_mid,
            (m['x_c0_1'], m['y_t0'] + 0.12, m['x_c1_0'], m['y_t0'] + 0.12),
            (m['x_c1_0'] + 1.25, 0.0, m['x_c1_0'] + 1.25, m['y_b0']),  # Vach chan Nhanh 1 (~1.25m sau cua Duong 2)
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        start = (m['x_mid_left'] + 0.45, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='photo_t_deadend_branch2', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, extra_segments=corner_chamfers,
            circles=frame_poles, waypoints=wps,
            description='Anh thuc te: Nhanh 1 bi chan ~1.25m -> luu map LiDAR tai Duong so 2 (A1) & quay lai re vao Duong 2.'
        )

    if name == 'photo_layout':
        # Chinh xac 4 vach ngan + 4 chan khung sat nhu anh chup thuc te (co ca nga 3 + tui ngo cut ben trai!)
        barriers = [w1_left_mid, w2_top_c1, w3_bot_outer, w4_bot_c2]
        start = (m['x_c1_1'] - 0.30, m['y_mid_top'], math.pi)
        wps = [
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
        ]
        return TrackMap(
            name='photo_layout', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, circles=frame_poles, waypoints=wps,
            description='Bo cuc goc 100% theo anh chup sa ban thi (4 vach chan + khung sat 4 chan + nhanh ngo cut).'
        )

    if name == 'cap1_static':
        base = build_scenario('photo_single_loop', seed=seed, dims=dims)
        # 1 vat can tinh 0.16x0.16m dat lech mep tren duong thang top (chua khe ~0.52m de lach)
        obs = [
            _make_box(m['x_c0_0'] + 0.55, m['y_t1'] + 0.14, 0.16, 0.16),
        ]
        return TrackMap(
            name='cap1_static', width_m=W, height_m=H, start_pose=base.start_pose,
            islands=base.islands, barriers=base.barriers, obstacles=obs,
            circles=base.circles, waypoints=base.waypoints,
            description='Cap 1: Vong sa ban chinh thuc + 1 vat can tinh + khung sat 4 chan.'
        )

    if name == 'cap2_multi':
        base = build_scenario('photo_single_loop', seed=seed, dims=dims)
        # 3 vat can tinh bo tri so le (chicane tren top + vat can o duong trai + vat can gan cua phai)
        obs = [
            _make_box(m['x_c1_0'] + 0.10, m['y_t1'] + 0.14, 0.15, 0.15),
            _make_box(m['x_c0_0'] + 0.35, H - 0.14, 0.15, 0.15),
            _make_box(0.14, m['y_mid_center'] + 0.10, 0.15, 0.16),
        ]
        return TrackMap(
            name='cap2_multi', width_m=W, height_m=H, start_pose=base.start_pose,
            islands=base.islands, barriers=base.barriers, obstacles=obs,
            circles=base.circles, waypoints=base.waypoints,
            description='Cap 2: Vong sa ban chinh thuc + 3 vat can so le (chicane) + khung sat 4 chan.'
        )

    if name == 'cap3_unseen':
        # Cap 3: Chon ngau nhien 1 trong 3 topo vong don + dat 3-4 vat can ngau nhien (unseen!) + tru tron
        topo_idx = int(rng.randint(0, 3))
        if topo_idx == 0:
            base = build_scenario('photo_single_loop', seed=seed, dims=dims)
            candidates = [
                (m['x_c1_0'] + 0.15, m['y_t1'] + 0.13),
                (m['x_c0_0'] + 0.45, H - 0.13),
                (0.13, m['y_mid_center'] + 0.05),
                (m['x_c0_0'] + 0.45, 0.13),
                (W - 0.13, m['y_t0'] + 0.35),
            ]
        elif topo_idx == 1:
            # Vong nguoc chieu (di duong duoi qua I_12/I_11 -> len cross1 -> center -> qua cross2 len top -> phai)
            barriers = [
                w1_left_mid,
                w2_top_c1,
                w4_bot_c2,
                w6_left_entry,
                w7_right_mid_entry,
                (m['x_c0_1'], 0.0, m['x_c0_1'], m['y_b0']),      # Chan bot-left
                (m['x_c1_0'], m['y_t1'], m['x_c1_0'], H),        # Chan top-left
            ]
            start = (m['x_c2_0'] + 0.55, m['y_mid_bot'], math.pi)
            base = TrackMap(
                name='cap3_topo1', width_m=W, height_m=H, start_pose=start,
                islands=islands, barriers=barriers, circles=frame_poles,
            )
            candidates = [
                (m['x_c1_0'] + 0.70, 0.13),
                (m['x_c1_0'] + 1.20, m['y_b0'] - 0.13),
                (m['x_c2_0'] + 0.50, H - 0.13),
                (W - 0.13, m['y_mid_center'] - 0.10),
            ]
        else:
            # Vong ngoai lon + luon hinh chu U vao trong cross1 -> center -> cross2 -> top
            barriers = [
                w1_left_mid,
                w2_top_c1,
                w4_bot_c2,
                w6_left_entry,
                w7_right_mid_entry,
                (m['x_c1_0'] + 0.80, 0.0, m['x_c1_0'] + 0.80, m['y_b0']),
                (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
                (m['x_c2_0'], m['y_t1'], m['x_c2_0'], H),
            ]
            start = (m['x_c1_0'] + 0.60, m['y_mid_top'], math.pi)
            base = TrackMap(
                name='cap3_topo2', width_m=W, height_m=H, start_pose=start,
                islands=islands, barriers=barriers, circles=frame_poles,
            )
            candidates = [
                (m['x_c0_0'] + 0.50, H - 0.13),
                (0.13, m['y_mid_center']),
                (m['x_c0_0'] + 0.50, 0.13),
                (m['x_c1_0'] + 0.30, m['y_t1'] + 0.13),
            ]

        n_obs = min(len(candidates), int(rng.randint(3, 5)))
        pick = rng.choice(len(candidates), size=n_obs, replace=False)
        obs = []
        extra_c = list(base.circles)
        for idx in pick:
            cx, cy = candidates[int(idx)]
            cx += float(rng.uniform(-0.12, 0.12))
            if rng.rand() < 0.25:
                extra_c.append((cx, cy, float(rng.uniform(0.06, 0.085)), 'cylinder'))
            else:
                sz = float(rng.uniform(0.12, 0.16))
                obs.append(_make_box(cx, cy, sz, sz))
        return TrackMap(
            name='cap3_unseen', width_m=W, height_m=H, start_pose=base.start_pose,
            islands=base.islands, barriers=base.barriers, obstacles=obs,
            circles=extra_c, waypoints=base.waypoints,
            description='Cap 3 (Unseen seed=%d, topo=%d): %d vat can ngau nhien + khung sat.' % (
                seed, topo_idx, len(pick))
        )

    if name == 'dead_end_trap':
        # Bai test ngo cut & lui thoat: dat xe o cua vao tui ngo cut giua I_00 & I_10, quay mui THANG vao
        # ngo cut hep 0.515m bi chan boi W1 -> xe se lao vao ngo cut, tu phat hien & LUI THOAT ra duong bao trai,
        # sau do chay tron 1 vong sa ban quay ve cua ngo cut (start)!
        base = build_scenario('photo_single_loop', seed=seed, dims=dims)
        barriers = [b for b in base.barriers if b != w6_left_entry]
        start = (m['x_mid_left'] + 0.25, m['y_mid_center'], 0.0)
        return TrackMap(
            name='dead_end_trap', width_m=W, height_m=H, start_pose=start,
            islands=base.islands, barriers=barriers, circles=base.circles,
            description='Bai test NGO CUT: xe khoi dau huong thang vao ngo cut hep 0.515m -> phai tu lui thoat & chay vong.'
        )

    if name == 'slalom_narrow':
        # Chuoi cua 90 deg lien tiep trong hanh lang hep 0.515m + vat can nho
        barriers = [
            w1_left_mid,
            w2_top_c1,
            w3_bot_outer,
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        # Dat 2 vat can nho 0.11m ngay giua hanh lang trong 0.515m (con khe ~0.38m -> test do chinh xac cuc cao)
        obs = [
            _make_box(m['x_c1_0'] + 0.55, m['y_b1'] + 0.06, 0.12, 0.10),
            _make_box(m['x_c1_0'] + 1.20, m['y_t0'] - 0.06, 0.12, 0.10),
        ]
        start = (m['x_mid_cross1'], m['y_mid_bot'] + 0.05, 0.5 * math.pi)
        return TrackMap(
            name='slalom_narrow', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, obstacles=obs, circles=frame_poles,
            description='Bai test cua hep 90 deg + slalom trong hanh lang trong 0.515m.'
        )

    if name == 't_junction_deep_deadend':
        # Bai test NGA BA + NGO CUT SAU 2.0m:
        # Xe xuat phat duong bao duoi-trai -> gap nga ba tai cross1 (dat Diem Neo #1):
        #   - Di thang sang Dong mo rong 2.0m nhung bi tuong chan kin o cuoi (x = x_c1_1)!
        #   - Nhanh re TRAI (len cross1) moi la duong vong that!
        # Xe se di vao ngo cut 2.0m -> phat hien cut -> LUI BAM DIEM NEO ve dung nga ba cross1 ->
        # cam Tuong Ao bit nhanh Dong -> re TRAI len cross1 chay tron 1 vong ve dich!
        barriers = [
            w1_left_mid,
            w2_top_c1,
            (m['x_c1_1'] + 0.05, 0.0, m['x_c1_1'] + 0.05, m['y_b0']),   # Tuong ngo cut sau 2.0m!
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        start = (m['x_mid_left'] + 0.35, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='t_junction_deep_deadend', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, circles=frame_poles, waypoints=wps,
            description='Nga ba + ngo cut sau 2.0m: xe phai dat Diem Neo, lui ve nga ba, cam Tuong Ao & re nhanh con lai.'
        )

    if name in ('obstacle_blocked_reroute', A2_LEFT_DEADEND):
        # Bai test VAT CAN CHAN KIN LOI (khong du khe di qua):
        # Tuong tu nga ba cross1, nhung sau 1.4m trong nhanh Dong co 2 thung vat can chan kin duong
        # (chi con khe 8cm khong the lot qua!) -> xe di vao moi thay bi chan -> lui ve Diem Neo & doi duong!
        barriers = [
            w1_left_mid,
            w2_top_c1,
            w4_bot_c2,
            w5_top_c2,
            w6_left_entry,
            (m['x_c2_1'], m['y_b1'], W, m['y_b1']),
        ]
        # 2 hop vat can lon chan kin chieu rong 0.725m cua hanh lang duoi (dat sau 1.8m sau nga ba cross1
        # de tu nga ba xe chua thay bit kin -> di vao roi moi phat hien vat can chan -> lui ve Diem Neo!)
        obs = [
            _make_box(m['x_c1_0'] + 1.55, 0.17, 0.24, 0.32),
            _make_box(m['x_c1_0'] + 1.55, m['y_b0'] - 0.17, 0.24, 0.32),
        ]
        start = (m['x_mid_left'] + 0.35, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_right'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        description = (
            'Thu re trai tai A2 vao nhanh ngan co vach chan giua ben trai.'
            if name == A2_LEFT_DEADEND else
            'Vat can chan kin loi sau nga ba (khe 8cm): xe vao kiem tra -> lui ve Diem Neo & re nhanh thay the.'
        )
        return TrackMap(
            name=name, width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, obstacles=obs, circles=frame_poles, waypoints=wps,
            description=description,
        )

    if name == 'multi_deadend_maze':
        # Me cung 2 NGO CUT LIEN TIEP tren sa ban Smart City:
        #   - Ngo cut #1: Nhanh duoi-Dong (sau 1.5m) -> lui ve nga ba cross1, cam Tuong Ao #1, re len cross1.
        #   - Ngo cut #2: Nhanh giua-Dong giua I_02/I_12 (sau 1.3m, bi chan o x_c2_1) -> lui ve nga ba cross2,
        #     cam Tuong Ao #2, re TRAI len cross2 (mo w5!) -> ve duong bao tren -> ve dich!
        barriers = [
            w1_left_mid,
            w2_top_c1,
            (m['x_c1_0'] + 1.62, 0.0, m['x_c1_0'] + 1.62, m['y_b0']),   # Ngo cut #1 (1.85m sau cross1)
            w4_bot_c2,
            w6_left_entry,
            (m['x_c2_1'] - 0.08, m['y_b1'], m['x_c2_1'] - 0.08, m['y_t0']),  # Ngo cut #2 (1.50m sau cross2)
            (m['x_c2_0'], m['y_t1'], m['x_c2_0'], H),                   # Ep re trai tren top ve dich
        ]
        start = (m['x_mid_left'] + 0.35, m['y_mid_bot'], 0.0)
        wps = [
            (m['x_mid_cross1'], m['y_mid_bot']),
            (m['x_mid_cross1'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_center']),
            (m['x_mid_cross2'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_top']),
            (m['x_mid_left'], m['y_mid_bot']),
        ]
        return TrackMap(
            name='multi_deadend_maze', width_m=W, height_m=H, start_pose=start,
            islands=islands, barriers=barriers, circles=frame_poles, waypoints=wps,
            description='Me cung 2 ngo cut sau lien tiep: xe phai dat 2 Diem Neo, cam 2 Tuong Ao & ve dich.'
        )

    if name == 'l_bend_deadend_map':
        # BAN DO HOAN TOAN KHAC (KHONG phai 2x3 Smart City!): 5.40m x 4.00m
        # Co nga ba dan vao NGO CUT CHU L (di thang 2.2m, cua 90 deg trai 1.2m moi gap tuong cut!)
        # -> kiem tra kha nang lui bam dau vet quay nguoc qua goc cua L ve Diem Neo & chay vong ben trai!
        Wm, Hm = 5.40, 4.00
        custom_islands = [
            (0.72, 0.72, 2.25, 3.28),   # Khoi trai lon
            (2.90, 2.20, 4.68, 3.28),   # Khoi tren-phai
            (2.90, 0.72, 4.68, 1.55),   # Khoi duoi-phai
        ]
        custom_barriers = [
            (4.68, 2.05, 5.40, 2.05),   # Tuong ngo cut o cuoi nhanh chu L (phai-giua)!
            (2.90, 1.55, 2.90, 2.20),   # Dong khe giua 2 khoi phai
            (2.90, 3.28, 2.90, 4.00),   # Dong nhanh top-phai de vong trai la vong don
        ]
        custom_obs = [
            _make_box(0.16, 2.00, 0.16, 0.16),   # 1 vat can lech ben hanh lang trai
        ]
        custom_circles = [
            (2.58, 2.70, 0.035, 'pole'),
        ]
        start = (1.10, 0.36, 0.0)
        wps = [
            (2.58, 0.36),
            (2.58, 2.00),
            (2.58, 3.64),
            (0.36, 3.64),
            (0.36, 0.36),
        ]
        return TrackMap(
            name='l_bend_deadend_map', width_m=Wm, height_m=Hm, start_pose=start,
            islands=custom_islands, barriers=custom_barriers,
            obstacles=custom_obs, circles=custom_circles, waypoints=wps,
            description='Ban do la 5.4x4.0m co NGO CUT CHU L sau goc khuat + cot tru + vat can.'
        )

    if name == 'random_maze_unseen':
        # BAN DO ME CUNG NGAU NHIEN HOAN TOAN LA (tao dong theo seed):
        # Kich thuoc thay doi, be rong hanh lang thay doi (0.58..0.74m), 1 ngo cut sau ngau nhien + 2-3 vat can!
        cw = float(rng.uniform(0.60, 0.74))
        mid_w = float(rng.uniform(0.56, 0.68))
        blk_l = float(rng.uniform(1.35, 1.85))
        blk_r = float(rng.uniform(1.25, 1.75))
        blk_h = float(rng.uniform(1.60, 2.20))
        Wm = cw + blk_l + mid_w + blk_r + cw
        Hm = cw + blk_h + cw

        x_mid0 = cw + blk_l
        x_mid1 = x_mid0 + mid_w
        x_midc = 0.5 * (x_mid0 + x_mid1)
        dead_depth = float(rng.uniform(0.95, blk_r + 0.35))
        dead_x = min(Wm - 0.18, x_mid1 + dead_depth)

        # 2 khoi dao lon + 1 vach ngo cut ngau nhien o nhanh phai-duoi + nhanh top-phai dong
        custom_islands = [
            (cw, cw, x_mid0, cw + blk_h),
            (x_mid1, cw, x_mid1 + blk_r, cw + blk_h),
        ]
        custom_barriers = [
            (dead_x, 0.0, dead_x, cw),              # Ngo cut ngau nhien ben phai duoi
            (x_mid1, cw + blk_h, x_mid1, Hm),       # Dong nhanh tren-phai -> vong chinh di qua giua & trai
        ]
        # 2 vat can ngau nhien tren duong bao trai va tren (chua khe >= 0.42m)
        obs = [
            _make_box(0.14 if rng.rand() < 0.5 else cw - 0.14, cw + float(rng.uniform(0.35, blk_h - 0.35)), 0.14, 0.14),
            _make_box(cw + float(rng.uniform(0.35, blk_l - 0.35)), Hm - 0.14, 0.14, 0.14),
        ]
        circles = [
            (x_midc + float(rng.uniform(-0.08, 0.08)), cw + 0.5 * blk_h, 0.03, 'pole'),
        ]
        start = (cw + 0.35, 0.5 * cw, 0.0)
        wps = [
            (x_midc, 0.5 * cw),
            (x_midc, cw + 0.5 * blk_h),
            (x_midc, Hm - 0.5 * cw),
            (0.5 * cw, Hm - 0.5 * cw),
            (0.5 * cw, 0.5 * cw),
        ]
        return TrackMap(
            name='random_maze_unseen', width_m=Wm, height_m=Hm, start_pose=start,
            islands=custom_islands, barriers=custom_barriers,
            obstacles=obs, circles=circles, waypoints=wps,
            description='Me cung ngau nhien seed=%d (%.1fx%.1fm, hanh lang %.2fm, ngo cut sau %.2fm).' % (
                seed, Wm, Hm, cw, dead_depth)
        )

    raise ValueError('Khong ho tro kich ban: %s (chon trong %s)' % (name, SCENARIO_NAMES))


def load_pgm_map(yaml_path, max_segments=2500):
    """Nap ban do SLAM `.yaml` + `.pgm` (tu map_server / slam.launch) thanh TrackMap."""
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(yaml_path)
    meta = {}
    with open(yaml_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or ':' not in line:
                continue
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip()
    img_rel = meta.get('image', '')
    img_path = img_rel if os.path.isabs(img_rel) else os.path.join(os.path.dirname(yaml_path), img_rel)
    res = float(meta.get('resolution', 0.05))
    occ_th = float(meta.get('occupied_thresh', 0.65))

    import cv2
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError('Khong doc duoc anh map: %s' % img_path)
    h_px, w_px = img.shape[:2]
    occ = (1.0 - img.astype(np.float32) / 255.0) >= occ_th
    occ_u8 = (occ.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(occ_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    segs = []
    for cnt in contours:
        if len(cnt) < 2:
            continue
        approx = cv2.approxPolyDP(cnt, 1.5, True)
        pts = approx.reshape(-1, 2)
        for i in range(len(pts)):
            p0 = pts[i]
            p1 = pts[(i + 1) % len(pts)]
            x0, y0 = p0[0] * res, (h_px - 1 - p0[1]) * res
            x1, y1 = p1[0] * res, (h_px - 1 - p1[1]) * res
            if math.hypot(x1 - x0, y1 - y0) >= 0.03:
                segs.append((x0, y0, x1, y1))
            if len(segs) >= max_segments:
                break
        if len(segs) >= max_segments:
            break
    W, H = w_px * res, h_px * res
    return TrackMap(
        name=os.path.splitext(os.path.basename(yaml_path))[0],
        width_m=W, height_m=H, start_pose=(0.5 * W, 0.5 * H, 0.0),
        extra_segments=segs,
        description='Ban do SLAM nhap tu %s (res=%.3fm/px, %d doan tuong)' % (
            os.path.basename(yaml_path), res, len(segs))
    )


# =============================================================================
# 3. TU DONG HIEU CHUAN THONG SO SIM TU DATASET THAT `02_SENSE/data/sense_lidar`
# =============================================================================

def calibrate_from_dataset(data_dir, out_json_path=None):
    """Doc tat ca cac phien `scans.npz` trong `data_dir` va trich xuat profile LiDAR + xe that."""
    dirs = sorted([d for d in glob.glob(os.path.join(data_dir, '*'))
                   if os.path.isdir(d) and os.path.isfile(os.path.join(d, 'scans.npz'))])
    if not dirs:
        return None

    all_hz, all_static_std, all_drop = [], [], []
    cw_narrow, cw_wide = [], []
    v_fwd_list, v_rev_list = [], []
    total_frames = 0
    moving_frames = 0
    reverse_frames = 0
    sessions_summary = []

    for d in dirs:
        npz = np.load(os.path.join(d, 'scans.npz'), allow_pickle=True)
        ts = npz['timestamps_mono'].astype(np.float64)
        r180 = npz['ranges_180'].astype(np.float32)
        v180 = npz['valid_180'].astype(np.uint8)
        cmd = npz['cmd'].astype(np.float32)
        n = len(ts)
        total_frames += n
        if n < 5:
            continue
        dt = np.diff(ts)
        dt = dt[(dt > 0.01) & (dt < 1.0)]
        hz = float(1.0 / np.median(dt)) if len(dt) else 7.8
        all_hz.append(hz)
        all_drop.append(float(1.0 - v180.mean()))

        moving = np.abs(cmd[:, 1]) > 0.02
        moving_frames += int(moving.sum())
        reverse_frames += int((cmd[:, 1] < -0.02).sum())

        # Be rong hanh lang
        lmin = np.where(v180[:, 128:142] > 0, r180[:, 128:142], 9.9).min(axis=1)
        rmin = np.where(v180[:, 38:52] > 0, r180[:, 38:52], 9.9).min(axis=1)
        cw = lmin + rmin
        straight = (np.abs(cmd[:, 0]) < 0.15) & (lmin < 1.25) & (rmin < 1.25)
        for val in cw[straight]:
            if 0.35 <= val < 0.62:
                cw_narrow.append(float(val))
            elif 0.62 <= val < 0.88:
                cw_wide.append(float(val))

        # Do nhieu tinh
        st_idx = np.where((~moving[:-1]) & (~moving[1:]))[0]
        if len(st_idx) > 10:
            d1, d2 = r180[st_idx], r180[st_idx + 1]
            both = (v180[st_idx] > 0) & (v180[st_idx + 1] > 0) & (d1 < 3.0) & (d2 < 3.0)
            diffs = np.abs(d2[both] - d1[both])
            diffs = diffs[diffs < 0.10]
            if len(diffs):
                all_static_std.append(float(np.std(diffs) / math.sqrt(2.0)))

        # He so toc do thuc (m/s moi 1.0 throttle)
        f_med = np.full(n, np.nan, dtype=np.float32)
        for i in range(n):
            m_f = v180[i, 87:94] > 0
            if int(m_f.sum()) >= 3:
                f_med[i] = float(np.median(r180[i, 87:94][m_f]))
        for i in range(n - 5):
            if np.all(np.abs(cmd[i:i + 6, 0]) < 0.05) and np.all(cmd[i:i + 6, 1] > 0.22):
                if np.isfinite(f_med[i]) and np.isfinite(f_med[i + 5]) and 0.4 < f_med[i] < 2.8:
                    df = float(f_med[i] - f_med[i + 5])
                    dts = float(ts[i + 5] - ts[i])
                    if dts > 0.2 and 0.05 < df / dts < 0.85:
                        v_fwd_list.append(df / dts / float(np.mean(cmd[i:i + 6, 1])))
            if np.all(np.abs(cmd[i:i + 6, 0]) < 0.05) and np.all(cmd[i:i + 6, 1] < -0.15):
                if np.isfinite(f_med[i]) and np.isfinite(f_med[i + 5]) and 0.2 < f_med[i] < 2.5:
                    df = float(f_med[i + 5] - f_med[i])
                    dts = float(ts[i + 5] - ts[i])
                    if dts > 0.2 and 0.05 < df / dts < 0.85:
                        v_rev_list.append(df / dts / abs(float(np.mean(cmd[i:i + 6, 1]))))

        sessions_summary.append({
            'session': os.path.basename(d),
            'n_samples': n,
            'duration_s': round(float(ts[-1] - ts[0]), 1),
            'hz': round(hz, 2),
            'valid_pct': round(100.0 * float(v180.mean()), 1),
            'moving_pct': round(100.0 * float(moving.mean()), 1),
            'reverse_pct': round(100.0 * float((cmd[:, 1] < -0.02).mean()), 1),
        })

    profile = {
        'n_sessions': len(sessions_summary),
        'total_frames': total_frames,
        'moving_frames': moving_frames,
        'reverse_frames': reverse_frames,
        'sensor': {
            'hz': round(float(np.median(all_hz)), 2) if all_hz else 7.81,
            'range_noise_std_m': round(float(np.median(all_static_std)), 4) if all_static_std else 0.006,
            'mean_dropout_180': round(float(np.mean(all_drop)), 3) if all_drop else 0.38,
        },
        'track': {
            'inner_lane_m': round(float(np.median(cw_narrow)), 3) if cw_narrow else 0.515,
            'outer_lane_m': round(float(np.median(cw_wide)), 3) if cw_wide else 0.725,
        },
        'vehicle': {
            'v_gain_fwd': round(float(np.median(v_fwd_list)), 3) if v_fwd_list else 0.867,
            'v_gain_rev': round(float(np.median(v_rev_list)), 3) if v_rev_list else 0.844,
        },
        'sessions': sessions_summary,
    }
    if out_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
        with open(out_json_path, 'w') as f:
            json.dump(profile, f, indent=2)
    return profile


# =============================================================================
# 4. RAYCASTER 2D VECTOR HOA + KIEM TRA VA CHAM OBB + MOI TRUONG GYM
# =============================================================================

def _point_to_segments_min_dist(px, py, segments):
    """Khoang cach nho nhat tu tap diem (K,) toi tap doan tuong (S, 4)."""
    if len(segments) == 0:
        return 9.9
    ax = segments[:, 0][None, :]
    ay = segments[:, 1][None, :]
    dx = (segments[:, 2] - segments[:, 0])[None, :]
    dy = (segments[:, 3] - segments[:, 1])[None, :]
    len2 = np.maximum(dx * dx + dy * dy, 1e-12)
    t = np.clip(((px[:, None] - ax) * dx + (py[:, None] - ay) * dy) / len2, 0.0, 1.0)
    cx = ax + t * dx
    cy = ay + t * dy
    d2 = (px[:, None] - cx) ** 2 + (py[:, None] - cy) ** 2
    return float(np.sqrt(np.min(d2)))


def _segments_intersect_any(edge_segs, wall_segs):
    """Kiem tra xem 4 canh OBB cua xe (4, 4) co cat bat ky doan tuong nao (S, 4) khong."""
    if len(wall_segs) == 0:
        return False
    p = edge_segs[:, None, 0:2]
    r = edge_segs[:, None, 2:4] - p
    q = wall_segs[None, :, 0:2]
    s = wall_segs[None, :, 2:4] - q
    rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = q - p
    qpxr = qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]
    qpxs = qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]
    valid = np.abs(rxs) > 1e-9
    t = np.where(valid, qpxs / np.where(valid, rxs, 1.0), -1.0)
    u = np.where(valid, qpxr / np.where(valid, rxs, 1.0), -1.0)
    hit = valid & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
    return bool(np.any(hit))


class LidarSimEnv(object):
    """Moi truong gia lap 2D LiDAR Ackermann (Gym-style, nhanh cho RL & Interactive Web UI)."""

    def __init__(self, scenario='photo_single_loop', seed=42, track_map=None,
                 vehicle_spec=None, sensor_spec=None, domain_randomization=False,
                 max_steps=900, loop_min_dist_m=8.0, loop_goal_radius_m=0.48):
        self.scenario = str(scenario)
        self.seed = int(seed)
        self.domain_randomization = bool(domain_randomization)
        self.max_steps = int(max_steps)
        self.loop_min_dist_m = float(loop_min_dist_m)
        self.loop_goal_radius_m = float(loop_goal_radius_m)
        self.cam_deadend_min_dist_m = 0.45
        self.cam_deadend_max_dist_m = 2.25

        self.base_vehicle = dict(DEFAULT_VEHICLE_SPEC)
        if vehicle_spec:
            self.base_vehicle.update(vehicle_spec)
        self.base_sensor = dict(DEFAULT_SENSOR_SPEC)
        self._explicit_sensor_keys = set()
        if sensor_spec:
            if 'sensor_profile' in sensor_spec and sensor_spec['sensor_profile'] in SENSOR_PROFILES:
                for k, v in SENSOR_PROFILES[sensor_spec['sensor_profile']].items():
                    if k != 'label':
                        self.base_sensor[k] = v
            self.base_sensor.update(sensor_spec)
            self._explicit_sensor_keys = set(k for k in sensor_spec.keys() if k != 'sensor_profile')
        self.last_raw_pts = 0

        self._custom_map = track_map
        self.rng = np.random.RandomState(self.seed)
        self._angles_180_deg = canonical_angles_deg(int(self.base_sensor['n_canonical']))
        self.reset(scenario=self.scenario, seed=self.seed)

    def apply_sensor_profile(self, profile_name):
        prof = SENSOR_PROFILES.get(str(profile_name or 'reallife_formex'))
        if prof is None:
            return False
        self.base_sensor['sensor_profile'] = str(profile_name)
        for k, v in prof.items():
            if k != 'label':
                self.base_sensor[k] = v
        self.sen = dict(self.base_sensor)
        return True

    def _apply_domain_randomization(self):
        self.veh = dict(self.base_vehicle)
        self.sen = dict(self.base_sensor)
        prof_name = self.sen.get('sensor_profile')
        if prof_name in SENSOR_PROFILES:
            for k, v in SENSOR_PROFILES[prof_name].items():
                if k != 'label' and k not in self._explicit_sensor_keys:
                    self.sen[k] = v
        if self.domain_randomization:
            self.veh['v_gain_fwd'] *= float(self.rng.uniform(0.88, 1.12))
            self.veh['v_gain_rev'] *= float(self.rng.uniform(0.88, 1.12))
            self.veh['max_steer_deg'] *= float(self.rng.uniform(0.92, 1.08))
            self.veh['tau_v_s'] = float(self.rng.uniform(0.08, 0.22))
            self.veh['tau_steer_s'] = float(self.rng.uniform(0.05, 0.15))
            self.sen['range_noise_std_m'] = float(self.rng.uniform(0.007, 0.018))
            self.sen['base_keep_prob'] = float(self.rng.uniform(0.62, 0.84))
            self.sen['grazing_angle_deg'] = float(self.rng.uniform(36.0, 46.0))
            self.sen['grazing_drop_max'] = float(self.rng.uniform(0.88, 0.98))
            self.sen['range_fade_start_m'] = float(self.rng.uniform(1.90, 2.65))
            self.sen['sector_drop_prob'] = float(self.rng.uniform(0.03, 0.12))
            self.sen['angle_offset_deg'] = float(self.rng.uniform(-2.5, 2.5))

    def reset(self, scenario=None, seed=None, start_pose=None, keep_track=False):
        if scenario is not None:
            self.scenario = str(scenario)
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.RandomState(self.seed)

        self._apply_domain_randomization()
        if keep_track and getattr(self, 'track', None) is not None:
            self.track.rebuild_geometry()
        elif self._custom_map is not None and scenario is None:
            self.track = self._custom_map
        else:
            self.track = build_scenario(self.scenario, seed=self.seed)

        pose = start_pose if start_pose is not None else self.track.start_pose
        self.x = float(pose[0])
        self.y = float(pose[1])
        self.yaw = float(pose[2])
        if self.domain_randomization and start_pose is None:
            self.x += float(self.rng.uniform(-0.04, 0.04))
            self.y += float(self.rng.uniform(-0.04, 0.04))
            self.yaw += float(self.rng.uniform(-0.08, 0.08))

        self.start_x = self.x
        self.start_y = self.y
        self.start_yaw = self.yaw
        self.v = 0.0
        self.steer_actual = 0.0
        self.last_cmd = (0.0, 0.0)
        self.dt = 1.0 / max(1.0, float(self.sen['hz']))
        self.sim_t = 0.0
        self.step_count = 0
        self.travel_dist_m = 0.0
        self.max_dist_from_start_m = 0.0
        self.collision_count = 0
        self.in_collision = False
        self.red_violation_count = 0
        self.min_clearance_m = 9.9
        self.curr_clearance_m = 9.9
        self.loop_completed = False
        self.stuck_time_s = 0.0
        self.trajectory = [(round(self.x, 3), round(self.y, 3))]
        self._wp_visited = [False] * len(self.track.waypoints)
        self.wp_progress = 0.0

        # Precompute goc tia tho [-pi, +pi)
        n_raw = int(self.sen['n_raw_rays'])
        self._raw_rel_angles = np.linspace(-math.pi, math.pi, n_raw, endpoint=False, dtype=np.float32)

        self.curr_clearance_m, self.in_collision = self._check_pose_clearance(self.x, self.y, self.yaw)
        self.min_clearance_m = self.curr_clearance_m
        r180, v180 = self.scan_lidar()
        self.last_ranges_180 = r180
        self.last_valid_180 = v180
        self.last_tl_dets, self.last_cam_scene = self.scan_traffic_light_camera()
        self.last_cam_deadend = self.last_cam_scene.get('deadend', None)
        return self._get_obs()

    def refresh_sensor_after_map_edit(self):
        """Cap nhat ngay tia LiDAR & Camera den/goc cut sau khi nguoi dung chinh sua vat can / khung den."""
        self.curr_clearance_m, self.in_collision = self._check_pose_clearance(self.x, self.y, self.yaw)
        r180, v180 = self.scan_lidar()
        self.last_ranges_180 = r180
        self.last_valid_180 = v180
        self.last_tl_dets, self.last_cam_scene = self.scan_traffic_light_camera()
        self.last_cam_deadend = self.last_cam_scene.get('deadend', None)

    def _car_obb_corners(self, x, y, yaw):
        hl = 0.5 * float(self.veh['length_m'])
        hw = 0.5 * float(self.veh['width_m'])
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([
            [hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw],
        ], dtype=np.float32)
        wx = x + local[:, 0] * c - local[:, 1] * s
        wy = y + local[:, 0] * s + local[:, 1] * c
        return wx, wy

    def _check_pose_clearance(self, x, y, yaw):
        """Tinh khoang cach an toan nho nhat tu khung xe OBB (0.25x0.16m) toi tuong & cot."""
        wx, wy = self._car_obb_corners(x, y, yaw)
        mx = 0.5 * (wx + np.roll(wx, -1))
        my = 0.5 * (wy + np.roll(wy, -1))
        pts_x = np.concatenate([wx, mx, np.array([x], dtype=np.float32)])
        pts_y = np.concatenate([wy, my, np.array([y], dtype=np.float32)])

        hit = (x < 0.02 or x > self.track.width_m - 0.02 or y < 0.02 or y > self.track.height_m - 0.02)
        if not hit:
            for rx0, ry0, rx1, ry1 in self.track.islands:
                if rx0 <= x <= rx1 and ry0 <= y <= ry1:
                    hit = True
                    break
        if not hit:
            for ox0, oy0, ox1, oy1 in self.track.obstacles:
                if ox0 <= x <= ox1 and oy0 <= y <= oy1:
                    hit = True
                    break
        if not hit:
            for lo in getattr(self.track, 'low_obstacles', []):
                if lo[0] <= x <= lo[2] and lo[1] <= y <= lo[3]:
                    hit = True
                    break

        # Loc nhanh nhung doan tuong nam trong hop lan can +-0.80m quanh xe (tang toc ~4x)
        d_wall = 9.9
        edges = None
        if len(self.track.segments) > 0:
            pad = 0.80
            near_m = ((self.track._s_xmax >= x - pad) & (self.track._s_xmin <= x + pad)
                      & (self.track._s_ymax >= y - pad) & (self.track._s_ymin <= y + pad))
            near_segs = self.track.segments[near_m]
            if len(near_segs) > 0:
                d_wall = _point_to_segments_min_dist(pts_x, pts_y, near_segs)
                if not hit and d_wall < 0.18:
                    edges = np.stack([wx, wy, np.roll(wx, -1), np.roll(wy, -1)], axis=1)
                    hit = _segments_intersect_any(edges, near_segs)

        # Kiem tra va cham vat ly voi VAT CAN THAP (< LiDAR 15cm): xe dam vao van bi tinh VA CHAM THAT!
        d_low = 9.9
        low_segs = getattr(self.track, 'low_obs_segments', None)
        if low_segs is not None and len(low_segs) > 0:
            d_low = _point_to_segments_min_dist(pts_x, pts_y, low_segs)
            if not hit and d_low < 0.18:
                if edges is None:
                    edges = np.stack([wx, wy, np.roll(wx, -1), np.roll(wy, -1)], axis=1)
                hit = _segments_intersect_any(edges, low_segs)
        d_wall = min(d_wall, d_low)

        d_circ = 9.9
        if len(self.track.circles_arr) > 0:
            c_arr = self.track.circles_arr
            c, s = math.cos(yaw), math.sin(yaw)
            dx = c_arr[:, 0] - x
            dy = c_arr[:, 1] - y
            lx = dx * c + dy * s
            ly = -dx * s + dy * c
            hl = 0.5 * float(self.veh['length_m'])
            hw = 0.5 * float(self.veh['width_m'])
            qx = np.maximum(np.abs(lx) - hl, 0.0)
            qy = np.maximum(np.abs(ly) - hw, 0.0)
            dist_c = np.hypot(qx, qy) - c_arr[:, 2]
            d_circ = float(np.min(dist_c))
            if d_circ <= 0.0:
                hit = True

        clearance = 0.0 if hit else max(0.0, min(d_wall, d_circ))
        return clearance, bool(hit or clearance <= 0.005)

    def scan_lidar(self):
        """Ban tia 2D vector hoa (NumPy) + mo phong nhieu/mat tia RPLIDAR A1M8 that."""
        lx = self.x + float(self.veh['lidar_x_offset_m']) * math.cos(self.yaw)
        ly = self.y + float(self.veh['lidar_x_offset_m']) * math.sin(self.yaw)
        rmax = float(self.sen['max_range_m'])
        rmin = float(self.sen['min_range_m'])
        offset_rad = math.radians(float(self.sen['angle_offset_deg']))

        world_ang = self.yaw + self._raw_rel_angles + offset_rad
        dx = np.cos(world_ang)  # (R,)
        dy = np.sin(world_ang)  # (R,)
        n_rays = len(world_ang)

        best_t = np.full(n_rays, rmax + 1.0, dtype=np.float32)
        best_sin_inc = np.ones(n_rays, dtype=np.float32)

        # 1. Giao diem tia - doan tuong (vector hoa R x S)
        if len(self.track.segments) > 0:
            ax = self.track._s_ax[None, :] - lx
            ay = self.track._s_ay[None, :] - ly
            sx = self.track._s_dx[None, :]
            sy = self.track._s_dy[None, :]
            denom = dx[:, None] * sy - dy[:, None] * sx
            ok = np.abs(denom) > 1e-7
            safe_d = np.where(ok, denom, 1.0)
            t = (ax * sy - ay * sx) / safe_d
            u = (ax * dy[:, None] - ay * dx[:, None]) / safe_d
            hit = ok & (t > 0.01) & (t <= rmax) & (u >= 0.0) & (u <= 1.0)
            t_mat = np.where(hit, t, rmax + 2.0)
            idx_min = np.argmin(t_mat, axis=1)
            t_seg = t_mat[np.arange(n_rays), idx_min]
            has_seg = t_seg <= rmax
            best_t = np.where(has_seg, t_seg, best_t)
            # sin(goc toi) = |dir x wall_tangent| (0 = song song/liec, 1 = vuong goc)
            sin_inc = np.abs(dx * self.track._s_ty[idx_min] - dy * self.track._s_tx[idx_min])
            best_sin_inc = np.where(has_seg, sin_inc, best_sin_inc)

        # 2. Giao diem tia - tru tron (4 chan khung sat 2 cm + vat can tru!)
        if len(self.track.circles_arr) > 0:
            ocx = self.track.circles_arr[:, 0][None, :] - lx
            ocy = self.track.circles_arr[:, 1][None, :] - ly
            rad = self.track.circles_arr[:, 2][None, :]
            proj = ocx * dx[:, None] + ocy * dy[:, None]
            oc2 = ocx * ocx + ocy * ocy
            disc = proj * proj - (oc2 - rad * rad)
            ok_c = (disc >= 0.0) & (proj > 0.0)
            t_c = proj - np.sqrt(np.maximum(disc, 0.0))
            hit_c = ok_c & (t_c > 0.01) & (t_c <= rmax)
            t_cmat = np.where(hit_c, t_c, rmax + 2.0)
            t_cmin = np.min(t_cmat, axis=1)
            closer = t_cmin < best_t
            best_t = np.where(closer, t_cmin, best_t)
            best_sin_inc = np.where(closer, 1.0, best_sin_inc)

        raw = np.where((best_t >= rmin) & (best_t <= rmax), best_t, np.inf).astype(np.float32)

        # 3. Mo phong nhieu & mat tia thuc te cua RPLIDAR A1M8 tren formex trang (khop data_lidar_reallife!)
        if bool(self.sen.get('realistic_noise', True)):
            sigma = float(self.sen.get('range_noise_std_m', 0.010))
            if sigma > 0.0:
                valid_mask = np.isfinite(raw)
                noise = self.rng.normal(0.0, sigma, size=n_rays).astype(np.float32)
                raw = np.where(valid_mask, np.clip(raw + noise, rmin, rmax), np.inf)

            # (a) Mat tia phan xa guong goc liec tren tuong formex trang bong (sigmoid doc quanh ~41-45 deg)
            g_deg = float(self.sen.get('grazing_angle_deg', 41.0))
            g_wid = max(1.0, float(self.sen.get('grazing_width_deg', 4.2)))
            g_max = float(self.sen.get('grazing_drop_max', 0.96))
            if g_deg > 1.0 and g_max > 0.0:
                inc_deg = np.degrees(np.arcsin(np.clip(best_sin_inc, 0.0, 1.0)))
                p_graz = g_max / (1.0 + np.exp(np.clip((inc_deg - g_deg) / g_wid, -20.0, 20.0)))
            else:
                p_graz = np.zeros(n_rays, dtype=np.float32)

            # (b) Suy hao tin hieu theo khoang cach (> 2.3m bat dau thua tia)
            rf_start = float(self.sen.get('range_fade_start_m', 2.30))
            rf_span = max(0.2, float(self.sen.get('range_fade_span_m', 1.55)))
            rf_max = float(self.sen.get('range_fade_max', 0.65))
            if rf_max > 0.0:
                safe_r = np.where(np.isfinite(raw), raw, rmax)
                p_range = np.clip((safe_r - rf_start) / rf_span, 0.0, rf_max)
            else:
                p_range = np.zeros(n_rays, dtype=np.float32)

            # (c) Ty le giu tia goc vuong + tong hop xac suat mat tia tung tia tho
            base_keep = float(self.sen.get('base_keep_prob', self.sen.get('poisson_keep_prob', 0.72)))
            drop_p = 1.0 - base_keep * (1.0 - p_graz) * (1.0 - p_range)
            drop_mask = self.rng.rand(n_rays) < drop_p

            # (d) Rung sector ngau nhien (26-50 deg) mo phong loi goi/motor RPLIDAR A1M8 (vd scan 87 pts)
            sec_p = float(self.sen.get('sector_drop_prob', 0.05))
            if sec_p > 0.0 and self.rng.rand() < sec_p:
                s0 = int(self.rng.randint(0, n_rays))
                slen = int(self.rng.randint(26, 52))
                for k in range(slen):
                    drop_mask[(s0 + k) % n_rays] = True

            raw = np.where(drop_mask, np.inf, raw)

        self.last_raw_pts = int(np.sum(np.isfinite(raw)))

        r180, v180 = resample_scan_minpool(
            raw,
            angle_min=-math.pi,
            angle_increment=2.0 * math.pi / float(n_rays),
            n_beams=int(self.sen['n_canonical']),
            range_min=rmin,
            range_max=rmax,
            angle_offset_deg=0.0,
            invert_angle=False,
        )
        return r180, v180

    def _has_line_of_sight_walls(self, x0, y0, x1, y1):
        """Kiem tra duong nhin tu camera toi vat can co bi tuong/dao/vach chan che khuat khong."""
        if len(self.track.wall_segments) == 0:
            return True
        ray_seg = np.array([[x0, y0, x1, y1]], dtype=np.float32)
        p = ray_seg[:, None, 0:2]
        r = ray_seg[:, None, 2:4] - p
        q = self.track.wall_segments[None, :, 0:2]
        s = self.track.wall_segments[None, :, 2:4] - q
        rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        qp = q - p
        qpxr = qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]
        qpxs = qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]
        valid = np.abs(rxs) > 1e-8
        safe = np.where(valid, rxs, 1.0)
        t = np.where(valid, qpxs / safe, -1.0)
        u = np.where(valid, qpxr / safe, -1.0)
        blocked = valid & (t > 0.03) & (t < 0.94) & (u >= 0.0) & (u <= 1.0)
        return not bool(np.any(blocked))

    def _has_line_of_sight(self, x0, y0, x1, y1):
        """Kiem tra duong nhin camera tu (x0,y0) toi den (x1,y1) co bi dao/tuong chan khong."""
        if len(self.track.segments) == 0:
            return True
        ray_seg = np.array([[x0, y0, x1, y1]], dtype=np.float32)
        p = ray_seg[:, None, 0:2]
        r = ray_seg[:, None, 2:4] - p
        q = self.track.segments[None, :, 0:2]
        s = self.track.segments[None, :, 2:4] - q
        rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        qp = q - p
        qpxr = qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]
        qpxs = qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]
        valid = np.abs(rxs) > 1e-8
        safe = np.where(valid, rxs, 1.0)
        t = np.where(valid, qpxs / safe, -1.0)
        u = np.where(valid, qpxr / safe, -1.0)
        blocked = valid & (t > 0.03) & (t < 0.96) & (u >= 0.0) & (u <= 1.0)
        return not bool(np.any(blocked))

    def _raycast_segments(self, ox, oy, angles_rad, max_dist=4.2, walls_only=False, return_idx=False):
        """Ban tia quang hoc vector hoa tu `(ox, oy)` theo `angles_rad` toi `segments` (hoac chi tuong hanh lang)."""
        ang = np.asarray(angles_rad, dtype=np.float32)
        dx = np.cos(ang)
        dy = np.sin(ang)
        out = np.full(ang.shape, float(max_dist), dtype=np.float32)
        src_segs = self.track.wall_segments if walls_only else self.track.segments
        if len(src_segs) == 0:
            if return_idx:
                return out, np.full(ang.shape, -1, dtype=np.int32)
            return out
        ax = (self.track._w_ax if walls_only else self.track._s_ax)[None, :] - float(ox)
        ay = (self.track._w_ay if walls_only else self.track._s_ay)[None, :] - float(oy)
        sx = (self.track._w_dx if walls_only else self.track._s_dx)[None, :]
        sy = (self.track._w_dy if walls_only else self.track._s_dy)[None, :]
        denom = dx[:, None] * sy - dy[:, None] * sx
        ok = np.abs(denom) > 1e-7
        safe_d = np.where(ok, denom, 1.0)
        t = (ax * sy - ay * sx) / safe_d
        u = (ax * dy[:, None] - ay * dx[:, None]) / safe_d
        hit = ok & (t > 0.02) & (t <= float(max_dist)) & (u >= 0.0) & (u <= 1.0)
        t_mat = np.where(hit, t, float(max_dist) + 1.0)
        idx_min = np.argmin(t_mat, axis=1)
        t_min = t_mat[np.arange(len(ang)), idx_min]
        hit_any = t_min <= float(max_dist)
        res = np.where(hit_any, t_min, float(max_dist)).astype(np.float32)
        if return_idx:
            return res, np.where(hit_any, idx_min, -1).astype(np.int32)
        return res

    def _scan_camera_deadend(self, cam_x, cam_y, proj_3d):
        """Mo phong Camera quang hoc nhin thay GOC CUT (vach chan kin 2 goc) kem nguong khoang cach.

        Phan biet chinh xac:
          - Goc cut 3 mat kin (`w3`, nhanh cut) -> `detected=True`, va chi `in_range=True` khi trong `[min_d, max_d]`!
          - Goc chu L cuoi duong thang (1 ben mo) -> `detected=False` (khong bao nham tren duong thang dai!).
          - Hop vat can nho co the luon qua -> `detected=False` (de LiDAR luon trai/phai!).
        """
        cyaw, syaw = math.cos(self.yaw), math.sin(self.yaw)
        min_d = float(getattr(self, 'cam_deadend_min_dist_m', 0.45))
        max_d = float(getattr(self, 'cam_deadend_max_dist_m', 2.25))
        fov_half = math.radians(28.0)
        rel_ang = np.linspace(-fov_half, fov_half, 41, dtype=np.float32)
        world_ang = self.yaw + rel_ang
        dists = self._raycast_segments(cam_x, cam_y, world_ang, max_dist=4.2)
        px = dists * np.cos(rel_ang)
        py = dists * np.sin(rel_ang)

        # 2 tia bien vung nhin camera (line vang minh hoa goc nhin & nguong)
        vis_cap = min(max_d, 3.5)
        cone_l_d = min(float(dists[-1]), vis_cap)
        cone_r_d = min(float(dists[0]), vis_cap)
        def _loc_to_w(lx, ly):
            return [round(float(cam_x + lx * cyaw - ly * syaw), 3),
                    round(float(cam_y + lx * syaw + ly * cyaw), 3)]

        res = {
            'detected': False,
            'in_range': False,
            'dist_m': None,
            'width_m': 0.0,
            'coverage': 0.0,
            'reason': 'DUONG MO',
            'wall_y_px': None,
            'cam_box_px': None,
            'threshold_m': round(max_d, 2),
            'cam_xy': [round(float(cam_x), 3), round(float(cam_y), 3)],
            'cone_left_xy': [round(float(cam_x + cone_l_d * math.cos(float(world_ang[-1]))), 3),
                             round(float(cam_y + cone_l_d * math.sin(float(world_ang[-1]))), 3)],
            'cone_right_xy': [round(float(cam_x + cone_r_d * math.cos(float(world_ang[0]))), 3),
                              round(float(cam_y + cone_r_d * math.sin(float(world_ang[0]))), 3)],
            'corner_left_xy': None,
            'corner_right_xy': None,
        }

        center_m = np.abs(rel_ang) <= math.radians(10.0)
        d_wall = float(np.percentile(px[center_m], 85)) if np.any(center_m) else 4.2
        if not (0.32 <= d_wall <= 3.65):
            return res

        # 1. Neu co khe/lan thong sau hon `d_wall + 0.35m` trong vung lan truoc mat -> vat can luon duoc / duong mo!
        deeper_m = (px > d_wall + 0.35) & (np.abs(py) <= 0.36)
        if int(np.sum(deeper_m)) >= 2:
            res['reason'] = 'VAT CAN LUON DUOC'
            return res

        # 2. Doan vach ngang phia truoc tai `d_wall` phai phu lien tuc qua truc giua lan
        front_m = (np.abs(px - d_wall) <= 0.16)
        f_idx = np.flatnonzero(front_m)
        if f_idx.size < 4:
            return res
        # Lay cum tia lien tuc lon nhat chua tia tam (index ~20)
        mid_idx = len(rel_ang) // 2
        best_run = None
        i = 0
        while i < f_idx.size:
            j = i
            while j + 1 < f_idx.size and f_idx[j + 1] <= f_idx[j] + 2:
                j += 1
            if f_idx[i] <= mid_idx + 2 and f_idx[j] >= mid_idx - 2:
                best_run = f_idx[i:j + 1]
                break
            i = j + 1
        if best_run is None or best_run.size < 4:
            return res

        fy_l = float(np.max(py[best_run]))
        fy_r = float(np.min(py[best_run]))
        wall_w = fy_l - fy_r
        lane_half_ang = min(math.radians(12.0), max(math.radians(4.5), math.atan2(0.24, d_wall)))
        lane_m = np.abs(rel_ang) <= lane_half_ang
        cov = float(np.mean(front_m[lane_m])) if np.any(lane_m) else 0.0
        res['coverage'] = round(cov, 2)
        if fy_l < 0.14 or fy_r > -0.14 or not (0.36 <= wall_w <= 0.98) or cov < 0.70:
            return res

        # 3. Kiem tra KIN CA 2 GOC (goc cut 3 mat vs goc chu L mo ben):
        #    Do 2 tuong ben ngay truoc vach `d_wall` tai 2 mat cat `d_wall - 0.10m` & `d_wall - 0.26m`!
        y_mid = 0.5 * (fy_l + fy_r)
        stations = [max(0.12, d_wall - 0.10), max(0.12, d_wall - 0.26)]
        probe_ang = np.array([self.yaw + 0.5 * math.pi, self.yaw - 0.5 * math.pi], dtype=np.float32)
        dl1, dr1 = 0.0, 0.0
        for st_i, sx_loc in enumerate(stations):
            swx = cam_x + sx_loc * cyaw - y_mid * syaw
            swy = cam_y + sx_loc * syaw + y_mid * cyaw
            lr = self._raycast_segments(swx, swy, probe_ang, max_dist=0.80)
            dl, dr = float(lr[0]), float(lr[1])
            if dl > 0.54 or dr > 0.54 or not (0.38 <= (dl + dr) <= 0.90):
                res['reason'] = 'GOC CHU L (MO BEN)'
                return res
            if st_i == 0:
                dl1, dr1 = dl, dr

        # Xac nhan GOC CUT KIN 3 MAT! Tinh toa do 2 goc kin & chieu len Camera FPV
        cl_w = _loc_to_w(d_wall, y_mid + dl1)
        cr_w = _loc_to_w(d_wall, y_mid - dr1)
        in_range = bool(min_d <= d_wall <= max_d)

        # Chieu vach goc cut 3D (z = 0..0.26m) len khung Camera FPV 320x240
        p_bl = proj_3d(cl_w[0], cl_w[1], 0.0)
        p_br = proj_3d(cr_w[0], cr_w[1], 0.0)
        p_tl = proj_3d(cl_w[0], cl_w[1], 0.26)
        p_tr = proj_3d(cr_w[0], cr_w[1], 0.26)
        pts_ok = [p for p in (p_bl, p_br, p_tl, p_tr) if p is not None]
        cam_box = None
        wall_y = None
        if len(pts_ok) >= 2:
            xs = [max(2.0, min(318.0, p[0])) for p in pts_ok]
            ys = [max(2.0, min(238.0, p[1])) for p in pts_ok]
            cam_box = [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
            bot_ys = [p[1] for p in (p_bl, p_br) if p is not None]
            if bot_ys:
                wall_y = round(float(np.mean(bot_ys)), 1)

        res.update({
            'detected': True,
            'in_range': in_range,
            'dist_m': round(d_wall, 2),
            'width_m': round(dl1 + dr1, 2),
            'reason': (
                ('GOC CUT %.2fm <= %.2fm' % (d_wall, max_d)) if in_range
                else ('GOC CUT QUA XA (%.2fm > %.2fm)' % (d_wall, max_d))
            ),
            'wall_y_px': wall_y,
            'cam_box_px': cam_box,
            'corner_left_xy': cl_w,
            'corner_right_xy': cr_w,
        })
        return res

    def scan_traffic_light_camera(self):
        """Mo phong Camera phia truoc (320x240, IMX219 goc rong) CHI nhan dien den xanh/do/vang.

        Tra ve `(tl_dets, cam_scene)`:
          - `tl_dets`: danh sach bbox giong het `SeeYoloModel.detect()` (`tl_red`/`tl_yellow`/`tl_green`).
          - `cam_scene`: du lieu chieu 3D khung den & vat can gan de ve khung Camera FPV truc quan tren Web UI!
        """
        img_w, img_h = 320.0, 240.0
        fx, fy = 132.0, 165.0
        cam_z = 0.14
        pitch = math.radians(-4.0)  # Camera IMX219 hoi chuc nhe xuong mat duong (giong anh thuc te 033100!)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cyaw, syaw = math.cos(self.yaw), math.sin(self.yaw)
        cam_x = self.x + 0.10 * cyaw
        cam_y = self.y + 0.10 * syaw

        def _proj_3d(wx, wy, wz):
            dx = wx - cam_x
            dy = wy - cam_y
            dz = wz - cam_z
            xf = dx * cyaw + dy * syaw
            yl = -dx * syaw + dy * cyaw
            x_rot = xf * cp + dz * sp
            z_rot = dz * cp - xf * sp
            if x_rot <= 0.12:
                return None
            u = img_w * 0.5 - (yl / x_rot) * fx
            v = img_h * 0.5 - (z_rot / x_rot) * fy
            return u, v, xf, x_rot

        tl_dets = []
        gantry_vis = []
        for g in getattr(self.track, 'traffic_lights', []):
            color, rem_s = eval_gantry_light(g, self.sim_t)
            # Chieu 4 tru + khung ngang tren cao de ve Camera FPV (neu o phia truoc <= 2.6m)
            x0, y0, x1, y1 = float(g['x0']), float(g['y0']), float(g['x1']), float(g['y1'])
            gh = float(g.get('height_m', 0.38))
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            p_bot = [_proj_3d(cx_, cy_, 0.0) for cx_, cy_ in corners]
            p_top = [_proj_3d(cx_, cy_, gh) for cx_, cy_ in corners]
            if any(p is not None and 0.15 <= p[2] <= 2.65 for p in p_top):
                gantry_vis.append({
                    'id': g['id'],
                    'color': color,
                    'rem_s': round(rem_s, 1),
                    'bot': [[round(p[0], 1), round(p[1], 1)] if p else None for p in p_bot],
                    'top': [[round(p[0], 1), round(p[1], 1)] if p else None for p in p_top],
                })

            for lamp in g.get('lights', []):
                lx, ly, lz = float(lamp['x']), float(lamp['y']), float(lamp.get('z', gh - 0.04))
                pr = _proj_3d(lx, ly, lz)
                if pr is None:
                    continue
                u, v, xf, x_rot = pr
                if not (0.18 <= xf <= 2.40):
                    continue
                if not (4.0 <= u <= img_w - 4.0 and 2.0 <= v <= img_h * 0.70):
                    continue
                # Kiem tra huong mat den: chi nhin thay mat den quay ve phia xe (khong thay lung den nguoc chieu!)
                dist2d = max(1e-4, math.hypot(cam_x - lx, cam_y - ly))
                to_car_x = (cam_x - lx) / dist2d
                to_car_y = (cam_y - ly) / dist2d
                fyaw = float(lamp.get('facing_yaw', 0.0))
                cos_face = math.cos(fyaw) * to_car_x + math.sin(fyaw) * to_car_y
                if cos_face < 0.42:
                    continue
                if not self._has_line_of_sight(cam_x, cam_y, lx, ly):
                    continue
                r_px = max(4.0, min(26.0, 0.046 * fy / max(0.18, x_rot)))
                # Mo phong do tin cay YOLO theo cu ly & nhieu nhe
                conf = float(np.clip(0.95 - 0.12 * max(0.0, xf - 0.50), 0.58, 0.96))
                tl_dets.append({
                    'class_name': 'tl_' + color,
                    'conf': round(conf, 3),
                    'bbox': [
                        round(max(0.0, u - r_px), 1), round(max(0.0, v - r_px), 1),
                        round(min(img_w, u + r_px), 1), round(min(img_h, v + r_px), 1),
                    ],
                    'cx': round(u, 1),
                    'cy': round(v, 1),
                    'w': round(2.0 * r_px, 1),
                    'h': round(2.0 * r_px, 1),
                    'dist_m': round(xf, 3),
                    'gantry_id': int(g['id']),
                    'face': str(lamp.get('face', '')),
                    'color': color,
                    'rem_s': round(rem_s, 1),
                })

        # Chieu vat can gan (<= 2.6m) co kiem tra che khuat sau tuong de ve 3D chinh xac trong Camera FPV!
        obs_vis = []
        for ox0, oy0, ox1, oy1 in self.track.obstacles:
            ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
            pr = _proj_3d(ocx, ocy, 0.09)
            if pr is None or not (0.16 <= pr[2] <= 2.60):
                continue
            if not (0.0 <= pr[0] <= img_w) or not self._has_line_of_sight_walls(cam_x, cam_y, ocx, ocy):
                continue
            p_top = _proj_3d(ocx, ocy, 0.20)
            p_bot = _proj_3d(ocx, ocy, 0.0)
            bw = max(8.0, min(160.0, (max(ox1 - ox0, oy1 - oy0)) * fx / max(0.18, pr[3])))
            y_t = p_top[1] if p_top is not None else (pr[1] - 0.10 * fy / max(0.18, pr[3]))
            y_b = p_bot[1] if p_bot is not None else (pr[1] + 0.09 * fy / max(0.18, pr[3]))
            bh = max(8.0, min(140.0, y_b - y_t))
            obs_vis.append({
                'cx': round(pr[0], 1), 'cy': round(0.5 * (y_t + y_b), 1),
                'w': round(bw, 1), 'h': round(bh, 1), 'd': round(pr[2], 2), 'circ': False,
            })
        for ccx, ccy, crad, ckind in self.track.circles:
            if ckind in ('metal_leg', 'gantry_leg'):
                continue
            pr = _proj_3d(ccx, ccy, 0.10)
            if pr is None or not (0.16 <= pr[2] <= 2.60):
                continue
            if not (0.0 <= pr[0] <= img_w) or not self._has_line_of_sight_walls(cam_x, cam_y, ccx, ccy):
                continue
            p_top = _proj_3d(ccx, ccy, 0.22)
            p_bot = _proj_3d(ccx, ccy, 0.0)
            bw = max(6.0, min(110.0, 2.0 * crad * fx / max(0.18, pr[3])))
            y_t = p_top[1] if p_top is not None else (pr[1] - 0.11 * fy / max(0.18, pr[3]))
            y_b = p_bot[1] if p_bot is not None else (pr[1] + 0.10 * fy / max(0.18, pr[3]))
            bh = max(8.0, min(140.0, y_b - y_t))
            obs_vis.append({
                'cx': round(pr[0], 1), 'cy': round(0.5 * (y_t + y_b), 1),
                'w': round(bw, 1), 'h': round(bh, 1), 'd': round(pr[2], 2), 'circ': True,
            })
        # Vat can THAP (< LiDAR 15cm): LiDAR khong thay nhung Camera IMX219 nhin thay ro tren mat duong
        # (co mo phong vung mu duoi mui xe xf < 0.22m & mep FOV ngang!)
        cam_low_obs = []
        for ox0, oy0, ox1, oy1, hz in getattr(self.track, 'low_obstacles', []):
            ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
            pr = _proj_3d(ocx, ocy, 0.5 * hz)
            if pr is None or not (0.20 <= pr[2] <= 2.55):
                continue
            if not (2.0 <= pr[0] <= img_w - 2.0) or not self._has_line_of_sight_walls(cam_x, cam_y, ocx, ocy):
                continue
            p_top = _proj_3d(ocx, ocy, hz)
            p_bot = _proj_3d(ocx, ocy, 0.0)
            w_box = max(ox1 - ox0, oy1 - oy0)
            bw = max(8.0, min(160.0, w_box * fx / max(0.18, pr[3])))
            y_t = p_top[1] if p_top is not None else (pr[1] - 0.5 * hz * fy / max(0.18, pr[3]))
            y_b = p_bot[1] if p_bot is not None else (pr[1] + 0.5 * hz * fy / max(0.18, pr[3]))
            bh = max(5.0, min(90.0, y_b - y_t))
            obs_vis.append({
                'cx': round(pr[0], 1), 'cy': round(0.5 * (y_t + y_b), 1),
                'w': round(bw, 1), 'h': round(bh, 1), 'd': round(pr[2], 2),
                'circ': False, 'low': True, 'hz_cm': int(round(hz * 100)),
            })
            # Phat hien quang hoc cua Camera (chi khi chan vat con trong khung hinh y_b <= 238 va xf >= 0.22m!)
            if 0.22 <= pr[2] <= 2.35 and 4.0 <= pr[0] <= img_w - 4.0 and 100.0 <= y_b <= img_h + 6.0:
                dx_v = ocx - self.x
                dy_v = ocy - self.y
                xm_v = dx_v * cyaw + dy_v * syaw
                ym_v = -dx_v * syaw + dy_v * cyaw
                # Ban kinh hieu dung khop be rong thuc te cua vat can thap (tranh phong qua lo 1.41x nhu hinh tron ngoai tiep)
                rad_v = 0.5 * w_box
                if self.sen.get('realistic_noise', False):
                    xm_v += float(self.rng.normal(0.0, 0.015))
                    ym_v += float(self.rng.normal(0.0, 0.012))
                conf_v = float(np.clip(0.95 - 0.10 * max(0.0, pr[2] - 0.50), 0.68, 0.96))
                cam_low_obs.append({
                    'x_m': round(float(xm_v), 3),
                    'y_m': round(float(ym_v), 3),
                    'radius_m': round(float(rad_v), 3),
                    'w_m': round(float(w_box), 3),
                    'h_m': round(float(hz), 3),
                    'bbox': [
                        round(max(0.0, pr[0] - 0.5 * bw), 1),
                        round(max(0.0, y_t), 1),
                        round(min(img_w, pr[0] + 0.5 * bw), 1),
                        round(min(img_h, y_b), 1),
                    ],
                    'label': 'cam_low_obs',
                    'conf': round(conf_v, 3),
                })
        cam_low_obs.sort(key=lambda d: d['x_m'])
        self.last_cam_low_obs = cam_low_obs

        # Sap xep tu xa den gan (painter's algorithm) de vat can gan che vat can xa
        obs_vis.sort(key=lambda o: -o['d'])

        # Raycast 3D 80 cot cho tuong Formex trang + dao xanh + vach chan (khop tung pixel voi _proj_3d!)
        n_cols = 80
        u_cols = np.linspace(2.0, img_w - 2.0, n_cols, dtype=np.float32)
        col_rel_a = np.arctan2(img_w * 0.5 - u_cols, fx).astype(np.float32)
        col_d, col_idx = self._raycast_segments(
            cam_x, cam_y, self.yaw + col_rel_a, max_dist=5.0, walls_only=True, return_idx=True
        )
        col_xf = np.maximum(0.12, col_d * np.cos(col_rel_a))
        wall_h_m = 0.28
        xr_b = np.maximum(0.12, col_xf * cp + (0.0 - cam_z) * sp)
        zr_b = (0.0 - cam_z) * cp - col_xf * sp
        v_bot = np.clip(img_h * 0.5 - (zr_b / xr_b) * fy, 0.0, img_h + 40.0)
        xr_t = np.maximum(0.12, col_xf * cp + (wall_h_m - cam_z) * sp)
        zr_t = (wall_h_m - cam_z) * cp - col_xf * sp
        v_top = np.clip(img_h * 0.5 - (zr_t / xr_t) * fy, -40.0, img_h)
        w_kinds = getattr(self.track, '_w_kind', np.zeros(0, dtype=np.int32))
        col_kind = [int(w_kinds[i]) if (0 <= int(i) < len(w_kinds)) else 0 for i in col_idx]
        fpv_walls = {
            'n': n_cols,
            'y_top': [round(float(v), 1) for v in v_top],
            'y_bot': [round(float(v), 1) for v in v_bot],
            'd': [round(float(v), 2) for v in col_d],
            'kind': col_kind,
        }

        deadend_info = self._scan_camera_deadend(cam_x, cam_y, _proj_3d)
        # 61 tia quang hoc ranh gioi mat duong (chi tuong & vach chan, khong bi rung tia goc liec Formex) cho Camera BEV!
        cam_wall_ang = np.linspace(-math.radians(72.0), math.radians(72.0), 61, dtype=np.float32)
        cam_wall_r = self._raycast_segments(cam_x, cam_y, self.yaw + cam_wall_ang, max_dist=3.6, walls_only=True)
        self.last_cam_wall_angles = cam_wall_ang
        self.last_cam_wall_rays = cam_wall_r
        cam_scene = {
            'w': int(img_w), 'h': int(img_h),
            'gantries': gantry_vis,
            'obstacles': obs_vis[:14],
            'dets': tl_dets,
            'low_obs_dets': cam_low_obs,
            'deadend': deadend_info,
            'walls': fpv_walls,
        }
        return tl_dets, cam_scene

    def _check_red_light_crossing(self, prev_x, prev_y, nx, ny):
        """Kiem tra xe co vuot qua mep vao cua khung den khi den quay mat ve xe dang DO khong."""
        for g in getattr(self.track, 'traffic_lights', []):
            color, rem_s = eval_gantry_light(g, self.sim_t)
            if color != 'red':
                continue
            # Do khong co den vang (chuyen tuc thi XANH -> DO): xe da tien vao sat gam khung khi con XANH duoc 0.65s thoat an toan
            if str(g.get('mode', 'auto')).lower() == 'auto':
                r_s = max(0.5, float(g.get('red_s', 15.0)))
                if (r_s - float(rem_s)) < 0.65:
                    continue
            x0, y0, x1, y1 = float(g['x0']), float(g['y0']), float(g['x1']), float(g['y1'])
            faces = [str(lp.get('face', '')).lower() for lp in g.get('lights', [])]
            if not faces:
                faces = ['west', 'east'] if g.get('orientation', 'horizontal') == 'horizontal' else ['south', 'north']
            crossed = False
            if 'west' in faces and y0 <= ny <= y1 and prev_x < x0 <= nx:
                crossed = True
            if 'east' in faces and y0 <= ny <= y1 and prev_x > x1 >= nx:
                crossed = True
            if 'south' in faces and x0 <= nx <= x1 and prev_y < y0 <= ny:
                crossed = True
            if 'north' in faces and x0 <= nx <= x1 and prev_y > y1 >= ny:
                crossed = True
            if crossed:
                self.red_violation_count += 1

    def _get_obs(self):
        dx, dy = self.x - self.start_x, self.y - self.start_y
        c, s = math.cos(self.start_yaw), math.sin(self.start_yaw)
        return {
            'ranges_180': self.last_ranges_180.copy(),
            'valid_180': self.last_valid_180.copy(),
            'tl_dets': list(getattr(self, 'last_tl_dets', [])),
            'cam_low_obs': list(getattr(self, 'last_cam_low_obs', [])),
            'cam_deadend': dict(getattr(self, 'last_cam_deadend', {}) or {}),
            'cam_wall_rays': getattr(self, 'last_cam_wall_rays', None),
            'cam_wall_angles': getattr(self, 'last_cam_wall_angles', None),
            'cam_scene': dict(getattr(self, 'last_cam_scene', {})),
            'pose': (self.x, self.y, self.yaw),
            'odom': np.array([dx * c + dy * s, -dx * s + dy * c,
                              self.yaw - self.start_yaw, self.v, 0.0], dtype=np.float32),
            'v': self.v,
            'steer_actual': self.steer_actual,
            'sim_t': self.sim_t,
        }

    def step(self, action):
        """Buoc gia lap Ackermann 1 chu ky LiDAR (`dt = 1/7.81s`).

        action: (steer, throttle) theo quy uoc JetRacer:
          steer in [-1, +1] (<0 re TRAI, >0 re PHAI),
          throttle in [-1, +1] (>0 tien, <0 lui).
        """
        cmd_steer = float(np.clip(action[0], -1.0, 1.0))
        cmd_thr = float(np.clip(action[1], -1.0, 1.0))
        self.last_cmd = (cmd_steer, cmd_thr)

        # Sub-step 3 buoc con (~1cm/sub-step, nhanh va chinh xac khong xuyen tuong)
        n_sub = 3
        sub_dt = self.dt / float(n_sub)
        max_delta = math.radians(float(self.veh['max_steer_deg']))
        wb = float(self.veh['wheelbase_m'])
        tau_v = max(0.01, float(self.veh['tau_v_s']))
        tau_s = max(0.01, float(self.veh['tau_steer_s']))

        v_target = (cmd_thr * float(self.veh['v_gain_fwd']) if cmd_thr >= 0.0
                    else cmd_thr * float(self.veh['v_gain_rev']))
        step_dist = 0.0
        hit_this_step = False
        min_cl_step = 9.9

        for _ in range(n_sub):
            self.v += (v_target - self.v) * min(1.0, sub_dt / tau_v)
            self.steer_actual += (cmd_steer - self.steer_actual) * min(1.0, sub_dt / tau_s)
            # Quy uoc JetRacer: steer < 0 = re TRAI (+yaw), steer > 0 = re PHAI (-yaw)
            delta = -self.steer_actual * max_delta
            nx = self.x + self.v * math.cos(self.yaw) * sub_dt
            ny = self.y + self.v * math.sin(self.yaw) * sub_dt
            nyaw = self.yaw + (self.v / wb) * math.tan(delta) * sub_dt
            nyaw = math.atan2(math.sin(nyaw), math.cos(nyaw))

            cl, collided = self._check_pose_clearance(nx, ny, nyaw)
            min_cl_step = min(min_cl_step, cl)
            if collided:
                hit_this_step = True
                # Thu truot nhe tai cho (khong xuyen tuong, giam van toc ve 0)
                self.v = 0.0
                # Cho phep xoay nhe neu khong cham them
                cl_rot, col_rot = self._check_pose_clearance(self.x, self.y, nyaw)
                if not col_rot:
                    self.yaw = nyaw
                    min_cl_step = min(min_cl_step, cl_rot)
            else:
                self._check_red_light_crossing(self.x, self.y, nx, ny)
                step_dist += math.hypot(nx - self.x, ny - self.y)
                self.x, self.y, self.yaw = nx, ny, nyaw

        self.sim_t += self.dt
        self.step_count += 1
        self.travel_dist_m += step_dist
        if hit_this_step and not self.in_collision:
            self.collision_count += 1
        self.in_collision = hit_this_step
        self.curr_clearance_m = min_cl_step
        if min_cl_step < self.min_clearance_m:
            self.min_clearance_m = min_cl_step

        # Quet Camera den giao thong truoc de biet xe co dang dung hop le cho den do khong!
        r180, v180 = self.scan_lidar()
        self.last_ranges_180 = r180
        self.last_valid_180 = v180
        self.last_tl_dets, self.last_cam_scene = self.scan_traffic_light_camera()
        self.last_cam_deadend = self.last_cam_scene.get('deadend', None)
        waiting_at_red = any(
            d['class_name'] == 'tl_red' and float(d.get('dist_m', 9.0)) <= 1.25
            for d in self.last_tl_dets
        )
        if step_dist < 0.005 and not waiting_at_red:
            self.stuck_time_s += self.dt
        else:
            self.stuck_time_s = max(0.0, self.stuck_time_s - 0.5 * self.dt)

        dist_start = math.hypot(self.x - self.start_x, self.y - self.start_y)
        if dist_start > self.max_dist_from_start_m:
            self.max_dist_from_start_m = dist_start

        if self.track.waypoints:
            for idx_w, wp in enumerate(self.track.waypoints):
                if not self._wp_visited[idx_w]:
                    if math.hypot(self.x - wp[0], self.y - wp[1]) <= 0.65:
                        self._wp_visited[idx_w] = True
            self.wp_progress = float(sum(1 for v in self._wp_visited if v)) / float(len(self._wp_visited))
        else:
            self.wp_progress = min(1.0, self.travel_dist_m / max(1.0, self.loop_min_dist_m))

        wp_ok = (self.wp_progress >= 0.75) if self.track.waypoints else (self.max_dist_from_start_m >= 2.2)
        if (not self.loop_completed
                and wp_ok
                and self.travel_dist_m >= self.loop_min_dist_m
                and dist_start <= self.loop_goal_radius_m):
            self.loop_completed = True

        if len(self.trajectory) == 0 or math.hypot(
                self.x - self.trajectory[-1][0], self.y - self.trajectory[-1][1]) >= 0.04:
            self.trajectory.append((round(self.x, 3), round(self.y, 3)))
            if len(self.trajectory) > 1200:
                self.trajectory = self.trajectory[-1200:]

        # Reward shaping san sang cho Buoc 3 (RL / PPO):
        # thuong tien ve truoc + giu khe an toan, phat va cham / giat lai / dung im
        reward = 0.0
        reward += 2.2 * (step_dist if self.v >= 0.0 else -0.35 * step_dist)
        if self.curr_clearance_m < 0.14:
            reward -= 0.40 * (0.14 - self.curr_clearance_m) / 0.14
        if hit_this_step:
            reward -= 4.0
        if self.loop_completed:
            reward += 25.0

        done = bool(self.loop_completed or self.step_count >= self.max_steps or self.stuck_time_s >= 12.0)
        info = {
            'sim_t': round(self.sim_t, 2),
            'step': self.step_count,
            'travel_dist_m': round(self.travel_dist_m, 2),
            'dist_start_m': round(dist_start, 2),
            'curr_clearance_m': round(self.curr_clearance_m, 3),
            'min_clearance_m': round(self.min_clearance_m, 3),
            'collision': hit_this_step,
            'collision_count': self.collision_count,
            'red_violation_count': self.red_violation_count,
            'loop_completed': self.loop_completed,
            'wp_progress': round(self.wp_progress, 2),
            'stuck_time_s': round(self.stuck_time_s, 2),
        }
        return self._get_obs(), float(reward), done, info

    def state_dict(self):
        wx, wy = self._car_obb_corners(self.x, self.y, self.yaw)
        tl_states = []
        for g in getattr(self.track, 'traffic_lights', []):
            col, rem = eval_gantry_light(g, self.sim_t)
            tl_states.append({
                'id': int(g['id']),
                'color': col,
                'rem_s': round(rem, 1),
                'mode': str(g.get('mode', 'auto')),
            })
        return {
            'scenario': self.scenario,
            'seed': self.seed,
            'sim_t': round(self.sim_t, 2),
            'step': self.step_count,
            'x': round(self.x, 3),
            'y': round(self.y, 3),
            'yaw': round(self.yaw, 4),
            'v': round(self.v, 3),
            'steer_actual': round(self.steer_actual, 3),
            'cmd_steer': round(self.last_cmd[0], 3),
            'cmd_throttle': round(self.last_cmd[1], 3),
            'obb': [[round(float(wx[i]), 3), round(float(wy[i]), 3)] for i in range(4)],
            'travel_dist_m': round(self.travel_dist_m, 2),
            'dist_start_m': round(math.hypot(self.x - self.start_x, self.y - self.start_y), 2),
            'curr_clearance_m': round(self.curr_clearance_m, 3),
            'min_clearance_m': round(self.min_clearance_m, 3),
            'collision_count': self.collision_count,
            'in_collision': self.in_collision,
            'red_violation_count': self.red_violation_count,
            'loop_completed': self.loop_completed,
            'ranges_180': [round(float(v), 3) for v in self.last_ranges_180],
            'valid_180': [int(v) for v in self.last_valid_180],
            'raw_pts': int(getattr(self, 'last_raw_pts', 0)),
            'sensor_profile': str(self.sen.get('sensor_profile', 'reallife_formex')),
            'trajectory': self.trajectory[-500:],
            'traffic_light_states': tl_states,
            'cam_scene': getattr(self, 'last_cam_scene', {}),
            'cam_deadend': getattr(self, 'last_cam_deadend', None),
            'cam_low_obs': list(getattr(self, 'last_cam_low_obs', [])),
        }
