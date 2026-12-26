# -*- coding: utf-8 -*-
"""Interactive 2D LiDAR Simulator Web UI + Real Dataset Replay + Headless Benchmark (Bai 2 - SENSE).

Chay Web UI (mo trinh duyet http://127.0.0.1:8769):
    python 02_SENSE/sim/sim_sense_app.py

Chay Benchmark tu dong nhieu kich ban & xuat JSON cho bao cao / paper:
    python 02_SENSE/sim/sim_sense_app.py --headless --seeds 3

Chay Kiem thu Replay tren 5,647 frame thuc te `jetracer_04`:
    python 02_SENSE/sim/sim_sense_app.py --replay-audit
"""

from __future__ import print_function

import argparse
import glob
import io
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import urlparse

import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(SIM_DIR)
WORKSPACE_DIR = os.path.dirname(SENSE_DIR)
DEPLOY_DIR = os.path.join(WORKSPACE_DIR, 'JetsonRacer_SS2_SEE_SENSE_DECIDE')
DEPLOY_SRC = os.path.join(DEPLOY_DIR, 'src')

for p in (SENSE_DIR, DEPLOY_SRC):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from sim.lidar_sim_env import (  # noqa: E402
    A2_LEFT_DEADEND,
    DEFAULT_SENSOR_SPEC,
    SCENARIO_NAMES,
    SENSOR_PROFILES,
    LidarSimEnv,
    calibrate_from_dataset,
)
from smart_city.decide import (  # noqa: E402
    CameraLowObstacleTracker,
    DecideCamPrimaryArbitrator,
    DecideTrafficLightGate,
    load_decide_config,
)
from smart_city.lidar_io import load_sense_config, save_sense_config  # noqa: E402
from smart_city.sense import LidarGapNavigator  # noqa: E402

DEFAULT_HTML = os.path.join(SIM_DIR, 'sim_sense_app.html')
DEFAULT_DATA_DIR = os.path.join(SENSE_DIR, 'data', 'sense_lidar')
DEFAULT_CALIB_JSON = os.path.join(SENSE_DIR, 'configs', 'sim_calibration.json')
DEFAULT_BENCH_JSON = os.path.join(SIM_DIR, 'benchmark_sense_results.json')
DEFAULT_CUSTOM_LAYOUT_JSON = os.path.join(SENSE_DIR, 'configs', 'custom_track_layout.json')
SIM_SCENARIO_NAMES = SCENARIO_NAMES + [A2_LEFT_DEADEND]


# =============================================================================
# 1. REAL SESSION LOADER FOR REPLAY MODE
# =============================================================================

def list_real_sessions(data_dir=DEFAULT_DATA_DIR):
    if not os.path.isdir(data_dir):
        return []
    out = []
    for d in sorted(glob.glob(os.path.join(data_dir, '*'))):
        npz_path = os.path.join(d, 'scans.npz')
        if os.path.isdir(d) and os.path.isfile(npz_path):
            meta_path = os.path.join(d, 'metadata.json')
            n_frames = 0
            dur = 0.0
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, 'r') as f:
                        m = json.load(f)
                    n_frames = int(m.get('n_samples', 0))
                    dur = float(m.get('duration_s', 0.0))
                except Exception:
                    pass
            out.append({
                'name': os.path.basename(d),
                'path': d,
                'n_samples': n_frames,
                'duration_s': round(dur, 1),
            })
    return out


class RealSessionReplayer(object):
    """Phat lai phien thu thuc te `scans.npz` va so sanh Human WASD vs LidarGapNavigator v2."""

    def __init__(self, session_dir, nav_params=None):
        self.session_dir = session_dir
        self.name = os.path.basename(session_dir)
        npz = np.load(os.path.join(session_dir, 'scans.npz'), allow_pickle=True)
        self.ts = npz['timestamps_mono'].astype(np.float64)
        self.r180 = npz['ranges_180'].astype(np.float32)
        self.v180 = npz['valid_180'].astype(np.uint8)
        self.cmd = npz['cmd'].astype(np.float32)
        self.tags = [str(t) for t in npz['event_tag']] if 'event_tag' in npz else ['clean'] * len(self.ts)
        self.n = int(len(self.ts))
        self.idx = 0
        self.nav = LidarGapNavigator(params=nav_params)
        self.est_traj = [(0.0, 0.0)]
        self.last_out = None
        self.reset()

    def reset(self, nav_params=None):
        if nav_params:
            self.nav.update_params(nav_params)
        self.nav.reset()
        self.idx = 0
        self.est_traj = [(0.0, 0.0)]
        self._eval_current()

    def _eval_current(self):
        i = max(0, min(self.n - 1, self.idx))
        dt = float(self.ts[i] - self.ts[i - 1]) if i > 0 else 0.128
        dt = max(0.03, min(0.30, dt))
        sim_t = float(self.ts[i] - self.ts[0])
        self.last_out = self.nav.step(self.r180[i], self.v180[i], dt, sim_t, odom=None, odom_valid=False)
        ex, ey, _ = self.last_out['est_pose']
        if len(self.est_traj) == 0 or math.hypot(ex - self.est_traj[-1][0], ey - self.est_traj[-1][1]) >= 0.03:
            self.est_traj.append((round(ex, 3), round(ey, 3)))
            if len(self.est_traj) > 600:
                self.est_traj = self.est_traj[-600:]

    def step(self):
        if self.idx + 1 < self.n:
            self.idx += 1
            self._eval_current()
            return True
        return False

    def seek(self, frame_idx):
        frame_idx = max(0, min(self.n - 1, int(frame_idx)))
        # Chay lai nhanh scan matcher tu dau neu tua nguoc
        if frame_idx < self.idx:
            self.nav.reset()
            self.est_traj = [(0.0, 0.0)]
            start_i = 0
        else:
            start_i = self.idx + 1
        for k in range(start_i, frame_idx + 1):
            self.idx = k
            self._eval_current()

    def state_dict(self):
        i = max(0, min(self.n - 1, self.idx))
        out = self.last_out or {}
        recon_r = self.nav.last_recon_r if self.nav.last_recon_r is not None else self.r180[i]
        recon_m = self.nav.last_recon_mask if self.nav.last_recon_mask is not None else self.v180[i]
        return {
            'session': self.name,
            'frame': i,
            'total_frames': self.n,
            'sim_t': round(float(self.ts[i] - self.ts[0]), 2),
            'human_steer': round(float(self.cmd[i, 0]), 3),
            'human_throttle': round(float(self.cmd[i, 1]), 3),
            'tag': self.tags[i],
            'nav_mode': out.get('mode', 'IDLE'),
            'nav_steer': out.get('steer', 0.0),
            'nav_throttle': out.get('throttle', 0.0),
            'target_deg': out.get('target_deg', 0.0),
            'stats': out.get('stats', {}),
            'est_pose': out.get('est_pose', [0.0, 0.0, 0.0]),
            'est_travel_m': out.get('travel_dist_m', 0.0),
            'ranges_180': [round(float(v), 3) for v in self.r180[i]],
            'valid_180': [int(v) for v in self.v180[i]],
            'recon_180': [round(float(v), 3) for v in recon_r],
            'recon_mask': [int(v) for v in recon_m],
            'est_traj': self.est_traj[-500:],
            'event_log': list(self.nav.event_log[-10:]),
        }


# =============================================================================
# 2. SIMULATION CONTROLLER THREAD (AUTO + MANUAL WASD + REAL REPLAY)
# =============================================================================

class SimSenseEngine(object):
    def __init__(self, data_dir=DEFAULT_DATA_DIR, scenario='photo_single_loop', seed=42):
        self.lock = threading.RLock()
        self.data_dir = data_dir
        self.sessions = list_real_sessions(data_dir)
        self.calib = self._load_or_build_calib()
        self.policy_path = ''
        self.policies = self._discover_policies()

        # Nap config tu repo deploy (neu co)
        try:
            cfg = load_sense_config()
            init_nav = dict(cfg.get('sense_nav', {}))
        except Exception:
            init_nav = {}

        self.mode = 'auto'  # 'auto' | 'manual' | 'replay'
        self.running = True
        self.speed_mult = 1.5
        self.sensor_profile = 'reallife_formex'
        self.realistic_noise = True
        self.domain_rand = False
        self.use_true_odom = False  # Mac dinh False de mo phong dung Jetson Odom=NO!

        self.env = LidarSimEnv(
            scenario=scenario, seed=seed,
            sensor_spec={'sensor_profile': self.sensor_profile, 'realistic_noise': self.realistic_noise},
            domain_randomization=self.domain_rand,
            max_steps=1800,
        )
        self.nav = LidarGapNavigator(params=init_nav)
        try:
            dcfg = load_decide_config()
            init_tl = dict(dcfg.get('traffic_light_gate', {}))
        except Exception:
            init_tl = {}
        self.tl_gate = DecideTrafficLightGate(params=init_tl)
        self.cam_arb = DecideCamPrimaryArbitrator(params=init_tl)
        self.low_obs_tracker = CameraLowObstacleTracker(params=init_tl)
        for k_cd in ('use_cam_deadend', 'cam_deadend_min_dist_m', 'cam_deadend_max_dist_m', 'cam_deadend_confirm_hits'):
            if k_cd in init_tl:
                self.nav.update_params({k_cd: init_tl[k_cd]})
        self.env.cam_deadend_min_dist_m = float(self.nav.params.get('cam_deadend_min_dist_m', 0.45))
        self.env.cam_deadend_max_dist_m = float(self.nav.params.get('cam_deadend_max_dist_m', 2.25))
        self._last_tl_ev_n = 0
        self._last_tl_gate_out = None
        self.replayer = None
        self._last_nav_out = None
        self._last_infer_ms = 0.0
        self._est_world_traj = []
        self._undo_stack = []
        self._track_rev = 0

        # Manual WASD state
        self._manual_keys = {'w': False, 's': False, 'a': False, 'd': False, 'shift': False}
        self._manual_steer = 0.0
        self._manual_thr = 0.0

        self._reset_sim_locked()
        self._apply_scenario_nav_profile_locked(self.env.scenario)
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _apply_scenario_nav_profile_locked(self, sc):
        """Tu dong chon chien luoc uu tien cho tung kich ban (dac biet `decide_race_optimal`)."""
        if sc == 'photo_layout' and abs(self.nav.params.get('junction_bias', 0.0)) < 0.01:
            self.nav.update_params({'junction_bias': 0.8})
        elif sc == 'decide_race_optimal':
            self.nav.update_params({
                'junction_bias': 0.0,
                'use_cam_deadend': 1.0,
                'v_cruise': 0.38,
            })
            self.tl_gate.update_params({'use_cam_deadend': 1.0, 'use_cam_primary': 1.0, 'use_cam_low_obs': 1.0})
            self.cam_arb.update_params({
                'use_cam_primary': 1.0,
                'v_cam_fast': 0.85,
                'v_cam_corner': 0.42,
                'v_cam_avoid': 0.36,
            })
            self.low_obs_tracker.update_params({'use_cam_low_obs': 1.0})
        else:
            if abs(self.nav.params.get('junction_bias', 0.0) - 0.8) < 0.01 or abs(self.nav.params.get('junction_bias', 0.0) - 0.6) < 0.01:
                self.nav.update_params({'junction_bias': 0.0})
        if sc == A2_LEFT_DEADEND:
            self.nav.update_params({'use_deadend_lookahead': 0.0, 'use_cam_deadend': 0.0})
            self.cam_arb.update_params({'use_cam_primary': 0.0})
        elif sc != 'decide_race_optimal':
            self.nav.update_params({'use_cam_deadend': float(self.tl_gate.params.get('use_cam_deadend', 1.0))})
            self.cam_arb.update_params({'use_cam_primary': float(self.tl_gate.params.get('use_cam_primary', 1.0))})

    def _discover_policies(self):
        opts = [{'name': 'Hybrid v3 (FTG + TemporalMap + Centering + DWA)', 'path': ''}]
        seen = set()
        for folder in (os.path.join(DEPLOY_DIR, 'models'), os.path.join(SENSE_DIR, 'models')):
            if not os.path.isdir(folder):
                continue
            for p in sorted(glob.glob(os.path.join(folder, 'sense_lidar_*.onnx'))):
                bn = os.path.basename(p)
                if bn not in seen:
                    seen.add(bn)
                    opts.append({'name': 'ONNX: %s' % bn, 'path': p})
        return opts

    def _load_or_build_calib(self):
        if os.path.isfile(DEFAULT_CALIB_JSON):
            try:
                with open(DEFAULT_CALIB_JSON, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        if os.path.isdir(self.data_dir):
            return calibrate_from_dataset(self.data_dir, DEFAULT_CALIB_JSON)
        return None

    def _push_undo_locked(self):
        self._undo_stack.append(self.env.track.snapshot_blockers())
        if len(self._undo_stack) > 40:
            self._undo_stack = self._undo_stack[-40:]

    def _track_edit_resp_locked(self, ok=True, extra=None):
        self._track_rev += 1
        self.env.refresh_sensor_after_map_edit()
        resp = {
            'ok': bool(ok),
            'track': self.env.track.to_dict(),
            'track_rev': self._track_rev,
            'undo_count': len(self._undo_stack),
        }
        if extra:
            resp.update(extra)
        return resp

    def _reset_sim_locked(self, keep_track=False):
        self.env.apply_sensor_profile(self.sensor_profile)
        self.env.base_sensor['realistic_noise'] = self.realistic_noise
        self.env.domain_randomization = self.domain_rand
        obs = self.env.reset(scenario=self.env.scenario, seed=self.env.seed, keep_track=keep_track)
        if not keep_track:
            self._undo_stack = []
            self._track_rev += 1
        self.nav.reset()
        self.tl_gate.reset()
        self.cam_arb.reset()
        self.low_obs_tracker.reset()
        self._last_tl_ev_n = 0
        self._demo_turn_pending = self.env.scenario == A2_LEFT_DEADEND
        self._est_world_traj = [(round(self.env.start_x, 3), round(self.env.start_y, 3))]
        t0 = time.perf_counter()
        gate0 = self.tl_gate.update(obs.get('tl_dets', []), self.env.dt, obs['sim_t'])
        self._last_tl_gate_out = gate0
        fused_r0, fused_v0, cam_obs0 = self.low_obs_tracker.update_and_fuse(
            obs.get('cam_low_obs', []), obs['ranges_180'], obs['valid_180'],
            self.nav.est_pose, obs['sim_t'],
            max_range_m=float(self.nav.params.get('max_range_m', 4.0)),
        )
        lidar_out0 = self.nav.step(
            fused_r0, fused_v0, self.env.dt, obs['sim_t'],
            odom=obs['odom'] if self.use_true_odom else None,
            odom_valid=self.use_true_odom,
            external_stop=gate0['stop'],
            external_speed_cap=gate0['speed_cap'],
            external_mode=gate0['mode'] if gate0['state'] != 'GO' else None,
            cam_deadend=obs.get('cam_deadend'),
        )
        self._last_nav_out = self.cam_arb.arbitrate(
            self.nav, lidar_out0, gate0, self.env.dt, obs['sim_t'],
            cam_wall_rays=obs.get('cam_wall_rays'),
            cam_wall_angles=obs.get('cam_wall_angles'),
            cam_low_obs_veh=cam_obs0,
        )
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0

    def _request_demo_turn(self, sim_t):
        if not self._demo_turn_pending or self.mode != 'auto' or not self.nav.anchors:
            return
        if self.nav.mode not in ('FTG_CRUISE', 'FTG_AVOID', 'ONNX_POLICY'):
            return
        anchor = self.nav.anchors[-1]
        ex, ey, _ = self.nav.est_pose
        if math.hypot(ex - anchor['x'], ey - anchor['y']) > 0.25:
            return
        jx, jy = anchor['junction_xy']
        c0, s0 = math.cos(self.env.start_yaw), math.sin(self.env.start_yaw)
        wx = self.env.start_x + jx * c0 - jy * s0
        wy = self.env.start_y + jx * s0 + jy * c0
        gx, gy = self.env.track.waypoints[1]
        if math.hypot(wx - gx, wy - gy) > 0.25 or math.sin(anchor['yaw'] + self.env.start_yaw) < 0.85:
            return
        # Chi yeu cau mot lan. Sau cua re, navigator tu xu ly bang scan LiDAR va vet da ghi.
        self.nav._aim_at_branch(anchor, 1)
        self.nav.mode = 'BRANCH_TURN'
        self.nav._log(sim_t, 'MO PHONG: thu re trai tai A%d theo mui ten' % anchor['id'])
        self._demo_turn_pending = False

    def _step_sim_locked(self):
        obs = self.env._get_obs()
        self._request_demo_turn(obs['sim_t'])
        t0 = time.perf_counter()
        gate = self.tl_gate.update(obs.get('tl_dets', []), self.env.dt, obs['sim_t'])
        self._last_tl_gate_out = gate
        if len(self.tl_gate.event_log) > self._last_tl_ev_n:
            for ev in self.tl_gate.event_log[self._last_tl_ev_n:]:
                self.nav._log(ev['t'], ev['msg'])
            self._last_tl_ev_n = len(self.tl_gate.event_log)
        fused_r, fused_v, cam_obs_veh = self.low_obs_tracker.update_and_fuse(
            obs.get('cam_low_obs', []), obs['ranges_180'], obs['valid_180'],
            self.nav.est_pose, obs['sim_t'],
            max_range_m=float(self.nav.params.get('max_range_m', 4.0)),
        )
        lidar_out = self.nav.step(
            fused_r, fused_v, self.env.dt, obs['sim_t'],
            odom=obs['odom'] if self.use_true_odom else None,
            odom_valid=self.use_true_odom,
            external_stop=gate['stop'],
            external_speed_cap=gate['speed_cap'],
            external_mode=gate['mode'] if gate['state'] != 'GO' else None,
            cam_deadend=obs.get('cam_deadend'),
        )
        nav_out = self.cam_arb.arbitrate(
            self.nav, lidar_out, gate, self.env.dt, obs['sim_t'],
            cam_wall_rays=obs.get('cam_wall_rays'),
            cam_wall_angles=obs.get('cam_wall_angles'),
            cam_low_obs_veh=cam_obs_veh,
        )
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_nav_out = nav_out

        # Chuyen est_pose (he xe ban dau) sang toa do ban do world de ve song song voi true_traj
        ex_l, ey_l, _ = nav_out['est_pose']
        c0, s0 = math.cos(self.env.start_yaw), math.sin(self.env.start_yaw)
        ex_w = self.env.start_x + ex_l * c0 - ey_l * s0
        ey_w = self.env.start_y + ex_l * s0 + ey_l * c0
        if len(self._est_world_traj) == 0 or math.hypot(
                ex_w - self._est_world_traj[-1][0], ey_w - self._est_world_traj[-1][1]) >= 0.04:
            self._est_world_traj.append((round(ex_w, 3), round(ey_w, 3)))
            if len(self._est_world_traj) > 600:
                self._est_world_traj = self._est_world_traj[-600:]

        if self.mode == 'manual':
            k = self._manual_keys
            scale = 0.75 if k['shift'] else 1.0
            tgt_thr = (0.30 if k['w'] else (-0.22 if k['s'] else 0.0)) * scale
            tgt_st = (-0.86 if k['a'] else (0.86 if k['d'] else 0.0)) * scale
            self._manual_steer += (tgt_st - self._manual_steer) * 0.55
            self._manual_thr = tgt_thr
            action = (self._manual_steer, self._manual_thr)
        else:
            action = (nav_out['steer'], nav_out['throttle'])

        _obs, _rew, done, _info = self.env.step(action)
        if done and self.mode == 'auto':
            self.running = False

    def _loop(self):
        while not self._stop_evt.is_set():
            with self.lock:
                run_now = self.running
                mult = max(0.25, min(8.0, float(self.speed_mult)))
                dt = self.env.dt
                if run_now:
                    if self.mode == 'replay':
                        if self.replayer is not None:
                            if not self.replayer.step():
                                self.running = False
                    else:
                        self._step_sim_locked()
            sleep_s = (dt / mult) if run_now else 0.05
            time.sleep(max(0.012, min(0.15, sleep_s)))

    def stop(self):
        self._stop_evt.set()

    def init_payload(self):
        with self.lock:
            self.policies = self._discover_policies()
            merged_params = dict(self.nav.params)
            for k_c in ('use_cam_primary', 'v_cam_fast', 'v_cam_corner', 'v_cam_avoid', 'lidar_avoid_trigger_m', 'use_cam_low_obs'):
                if k_c in self.cam_arb.params:
                    merged_params[k_c] = self.cam_arb.params[k_c]
            return {
                'scenarios': SIM_SCENARIO_NAMES,
                'sessions': self.sessions,
                'policies': self.policies,
                'policy_path': self.policy_path,
                'params': merged_params,
                'tl_params': dict(self.tl_gate.params),
                'calib': self.calib,
                'track': self.env.track.to_dict(),
                'track_rev': self._track_rev,
                'undo_count': len(self._undo_stack),
                'has_saved_layout': os.path.isfile(DEFAULT_CUSTOM_LAYOUT_JSON),
                'mode': self.mode,
                'scenario': self.env.scenario,
                'seed': self.env.seed,
                'sensor_profile': self.sensor_profile,
                'sensor_profiles': [
                    {'id': k, 'label': v['label']} for k, v in SENSOR_PROFILES.items()
                ],
                'realistic_noise': self.realistic_noise,
                'domain_rand': self.domain_rand,
                'use_true_odom': self.use_true_odom,
            }

    def state_payload(self):
        with self.lock:
            if self.mode == 'replay' and self.replayer is not None:
                return {
                    'mode': 'replay',
                    'running': self.running,
                    'speed_mult': self.speed_mult,
                    'replay': self.replayer.state_dict(),
                }
            st = self.env.state_dict()
            out = self._last_nav_out or {}
            recon_r = self.nav.last_recon_r if self.nav.last_recon_r is not None else self.env.last_ranges_180
            recon_m = self.nav.last_recon_mask if self.nav.last_recon_mask is not None else self.env.last_valid_180
            st['recon_180'] = [round(float(v), 3) for v in recon_r]
            st['recon_mask'] = [int(v) for v in recon_m]
            st['nav_mode'] = out.get('mode', 'IDLE')
            st['nav_steer'] = out.get('steer', 0.0)
            st['nav_throttle'] = out.get('throttle', 0.0)
            st['target_deg'] = out.get('target_deg', 0.0)
            st['speed_state'] = out.get('speed_state', 'CRUISE')
            st['speed_conf'] = out.get('speed_conf', 0.5)
            st['speed_reason'] = out.get('speed_reason', '')
            st['dwa_active'] = bool(out.get('dwa_active', False))
            st['temporal_pts'] = int(out.get('temporal_pts', 0))
            st['pinned_cells'] = int(out.get('pinned_cells', 0))
            st['stats'] = out.get('stats', {})
            st['nav_travel_m'] = out.get('travel_dist_m', 0.0)
            st['nav_loop_completed'] = out.get('loop_completed', False)
            st['odom_source'] = out.get('odom_source', 'scan_match')
            st['checkpoint'] = out.get('checkpoint')
            st['checkpoint_half_width_m'] = self.nav.CHECKPOINT_HALF_WIDTH_M
            st['wp_progress'] = round(self.env.wp_progress, 2)
            st['infer_ms'] = round(self._last_infer_ms, 2)
            st['est_traj'] = self._est_world_traj[-500:]
            st['event_log'] = list(self.nav.event_log[-10:])
            # Chuyen Diem Neo Nga Ba (anchors), dau vet (breadcrumbs) & Tuong Ao (virtual_walls) sang toa do ban do
            c0, s0 = math.cos(self.env.start_yaw), math.sin(self.env.start_yaw)
            sx0, sy0 = self.env.start_x, self.env.start_y
            def _to_w(lx, ly):
                return (round(sx0 + lx * c0 - ly * s0, 3), round(sy0 + lx * s0 + ly * c0, 3))
            st['anchors'] = []
            saved_map_world = []
            for anchor in self.nav.anchors:
                ax, ay = _to_w(anchor['x'], anchor['y'])
                snap_list = anchor.get('map_snapshot') or []
                st['anchors'].append({
                    'id': anchor['id'], 'x': ax, 'y': ay,
                    'junction_id': anchor.get('junction_id'),
                    'yaw': self.env.start_yaw + anchor['yaw'], 'uses': anchor['uses'],
                    'map_pts': len(snap_list),
                })
                if snap_list:
                    step_s = max(1, len(snap_list) // 180)
                    for px, py, lo in snap_list[::step_s]:
                        wx_s, wy_s = _to_w(px, py)
                        saved_map_world.append([wx_s, wy_s, round(float(lo), 1)])
            st['saved_map_pts'] = saved_map_world[:420]
            junction_map = self.nav.junction_map
            st['junctions'] = []
            st['current_junction_id'] = junction_map.current_id
            for node in junction_map.nodes.values():
                jx, jy = _to_w(node['x'], node['y'])
                st['junctions'].append({
                    'id': node['id'], 'x': jx, 'y': jy,
                    'branches': [
                        dict(branch, yaw=self.env.start_yaw + junction_map.branch_yaw(node, slot))
                        for slot, branch in sorted(node['branches'].items())
                    ],
                })
            st['breadcrumbs'] = [_to_w(b[0], b[1]) for b in self.nav.breadcrumbs[-120:]]
            st['virtual_walls'] = [
                [_to_w(vw[0], vw[1])[0], _to_w(vw[0], vw[1])[1],
                 _to_w(vw[2], vw[3])[0], _to_w(vw[2], vw[3])[1]]
                for vw in self.nav.virtual_walls
            ]
            st['active_anchor'] = (
                list(_to_w(self.nav._active_anchor['x'], self.nav._active_anchor['y']))
                if self.nav._active_anchor is not None else None
            )
            pinned_local = self.nav.temporal_map.export_pinned_points(
                self.nav.est_pose, self.env.sim_t,
                travel_dist_m=self.nav.travel_dist_m,
                has_true_odom=(self.nav.odom_source == 'odom'),
                max_pts=320,
            ) if float(self.nav.params.get('use_temporal_map', 1.0)) >= 0.5 else []
            st['pinned_map_pts'] = [
                [_to_w(px, py)[0], _to_w(px, py)[1], lo]
                for px, py, lo in pinned_local
            ]
            # Chuyen cac doan tuong thang Manhattan (0/90 deg) da noi tu he xe sang toa do ban do 2D
            cx_v, cy_v, cyaw_v = self.env.x, self.env.y, self.env.yaw
            cv_c, sv_c = math.cos(cyaw_v), math.sin(cyaw_v)
            def _veh_to_w(vx, vy):
                return (round(cx_v + vx * cv_c - vy * sv_c, 3), round(cy_v + vx * sv_c + vy * cv_c, 3))
            st['manhattan_segs'] = [
                [_veh_to_w(s[0], s[1])[0], _veh_to_w(s[0], s[1])[1],
                 _veh_to_w(s[2], s[3])[0], _veh_to_w(s[2], s[3])[1], s[4]]
                for s in getattr(self.nav, 'last_manhattan_segs', [])
            ]
            st['manhattan_segs_ego'] = [
                [round(float(s[0]), 3), round(float(s[1]), 3),
                 round(float(s[2]), 3), round(float(s[3]), 3), s[4]]
                for s in getattr(self.nav, 'last_manhattan_segs', [])
            ]
            st['u_pocket_segs'] = [
                [_veh_to_w(s[0], s[1])[0], _veh_to_w(s[0], s[1])[1],
                 _veh_to_w(s[2], s[3])[0], _veh_to_w(s[2], s[3])[1]]
                for s in getattr(self.nav, 'last_u_pocket_segs', [])
            ]
            st['u_pocket_segs_ego'] = [
                [round(float(s[0]), 3), round(float(s[1]), 3),
                 round(float(s[2]), 3), round(float(s[3]), 3)]
                for s in getattr(self.nav, 'last_u_pocket_segs', [])
            ]
            st['tl_gate'] = dict(self._last_tl_gate_out) if self._last_tl_gate_out else {
                'state': 'GO', 'mode': 'GO', 'stop': False, 'light_color': 'none', 'stop_count': 0, 'dist_m': None, 'det': None
            }
            st['use_tl_camera'] = float(self.tl_gate.params.get('use_tl_camera', 1.0)) >= 0.5
            st['use_cam_deadend'] = float(self.nav.params.get('use_cam_deadend', 1.0)) >= 0.5
            st['cam_deadend_max_dist_m'] = float(self.nav.params.get('cam_deadend_max_dist_m', 2.25))
            st['cam_deadend_active'] = bool(getattr(self.nav, 'last_cam_deadend_active', False))
            st['cam_deadend_triggers'] = int(getattr(self.nav, 'cam_deadend_triggers', 0))
            st['use_cam_primary'] = float(self.cam_arb.params.get('use_cam_primary', 1.0)) >= 0.5
            st['use_cam_low_obs'] = float(self.low_obs_tracker.params.get('use_cam_low_obs', 1.0)) >= 0.5
            st['cam_low_obs_veh'] = list(self.low_obs_tracker.last_veh_obs)
            st['cam_low_obs_world'] = [
                list(_veh_to_w(o['lx'], o['ly'])) + [o['r']]
                for o in self.low_obs_tracker.last_veh_obs
            ]
            st['control_owner'] = str(out.get('control_owner', self.cam_arb.owner))
            cd = out.get('cam_drive') or self.cam_arb.last_cam_drive
            # Chieu 61 tia ranh gioi mat duong BEV (he xe) + duong tam Pure Pursuit de ve man hinh Camera BEV & FPV 3D!
            cw_r = getattr(self.env, 'last_cam_wall_rays', None)
            cw_a = getattr(self.env, 'last_cam_wall_angles', None)
            if cw_r is not None and cw_a is not None:
                st['cam_bev_poly_ego'] = [
                    [round(0.10 + float(cw_r[k]) * math.cos(float(cw_a[k])), 3),
                     round(float(cw_r[k]) * math.sin(float(cw_a[k])), 3)]
                    for k in range(len(cw_r))
                ]
            else:
                st['cam_bev_poly_ego'] = []
            # Chieu Tuong Ao sang he xe de ve tren man hinh Camera BEV
            vw_ego = []
            if self.nav.virtual_walls:
                ex_l0, ey_l0, eyaw_l0 = self.nav.est_pose
                ce0, se0 = math.cos(eyaw_l0), math.sin(eyaw_l0)
                for wx0, wy0, wx1, wy1 in self.nav.virtual_walls:
                    dx0, dy0 = wx0 - ex_l0, wy0 - ey_l0
                    dx1, dy1 = wx1 - ex_l0, wy1 - ey_l0
                    vw_ego.append([
                        round(dx0 * ce0 + dy0 * se0, 3), round(-dx0 * se0 + dy0 * ce0, 3),
                        round(dx1 * ce0 + dy1 * se0, 3), round(-dx1 * se0 + dy1 * ce0, 3),
                    ])
            st['virtual_walls_ego'] = vw_ego
            if cd and cd.get('valid') and cd.get('path_local'):
                st['cam_bev_path'] = [
                    list(_veh_to_w(p[0], p[1])) for p in cd['path_local']
                ]
                st['cam_bev_path_ego'] = cd['path_local']
                la_l = cd.get('lookahead_local')
                st['cam_bev_lookahead'] = list(_veh_to_w(la_l[0], la_l[1])) if la_l else None
                st['cam_bev_lookahead_ego'] = la_l
                st['cam_road_depth_m'] = cd.get('road_depth_m', 0.0)
                st['cam_curvature_deg'] = cd.get('curvature_deg', 0.0)
                # Chieu duong tam Pure Pursuit (z=0) len khung Camera FPV 320x240!
                fx_c, fy_c, cz_c = 132.0, 165.0, 0.14
                cp_c, sp_c = math.cos(math.radians(-4.0)), math.sin(math.radians(-4.0))
                fpv_path = []
                for plx, ply in cd['path_local']:
                    xf = float(plx) - 0.10
                    yl = float(ply)
                    xr = xf * cp_c + (-cz_c) * sp_c
                    zr = (-cz_c) * cp_c - xf * sp_c
                    if xr > 0.12:
                        u_p = 160.0 - (yl / xr) * fx_c
                        v_p = 120.0 - (zr / xr) * fy_c
                        if -20.0 <= u_p <= 340.0 and 60.0 <= v_p <= 250.0:
                            fpv_path.append([round(u_p, 1), round(v_p, 1)])
                st['cam_fpv_path_px'] = fpv_path
            else:
                st['cam_bev_path'] = []
                st['cam_bev_path_ego'] = []
                st['cam_bev_lookahead'] = None
                st['cam_bev_lookahead_ego'] = None
                st['cam_road_depth_m'] = 0.0
                st['cam_curvature_deg'] = 0.0
                st['cam_fpv_path_px'] = []
            return {
                'mode': self.mode,
                'running': self.running,
                'speed_mult': self.speed_mult,
                'realistic_noise': self.realistic_noise,
                'domain_rand': self.domain_rand,
                'use_true_odom': self.use_true_odom,
                'track_rev': self._track_rev,
                'undo_count': len(self._undo_stack),
                'sim': st,
            }

    def handle_action(self, body):
        act = str(body.get('action', ''))
        with self.lock:
            if act == 'toggle_run':
                self.running = not self.running
            elif act == 'start':
                self.running = True
            elif act == 'pause':
                self.running = False
            elif act == 'step':
                self.running = False
                if self.mode == 'replay' and self.replayer is not None:
                    self.replayer.step()
                else:
                    self._step_sim_locked()
            elif act == 'reset':
                if self.mode == 'replay' and self.replayer is not None:
                    self.replayer.reset(nav_params=self.nav.params)
                else:
                    keep_track = bool(body.get('keep_track', True))
                    self._reset_sim_locked(keep_track=keep_track)
                self.running = True
                return {'ok': True, 'track': self.env.track.to_dict(), 'track_rev': self._track_rev,
                        'undo_count': len(self._undo_stack)}
            elif act == 'set_mode':
                m = str(body.get('mode', 'auto'))
                if m in ('auto', 'manual', 'replay'):
                    self.mode = m
                    if m == 'replay' and self.replayer is None and self.sessions:
                        self.replayer = RealSessionReplayer(self.sessions[0]['path'], self.nav.params)
                    self.running = (m != 'manual')
            elif act == 'set_scenario':
                sc = str(body.get('scenario', self.env.scenario))
                seed = int(body.get('seed', self.env.seed))
                if sc in SIM_SCENARIO_NAMES:
                    self.env.scenario = sc
                    self.env.seed = seed
                    self._apply_scenario_nav_profile_locked(sc)
                    self._reset_sim_locked(keep_track=False)
                    self.running = (self.mode == 'auto')
                merged_p = dict(self.nav.params)
                for k_c in ('use_cam_primary', 'v_cam_fast', 'v_cam_corner', 'v_cam_avoid', 'lidar_avoid_trigger_m', 'use_cam_low_obs'):
                    if k_c in self.cam_arb.params:
                        merged_p[k_c] = self.cam_arb.params[k_c]
                return {'ok': True, 'track': self.env.track.to_dict(), 'track_rev': self._track_rev,
                        'undo_count': len(self._undo_stack), 'params': merged_p}
            elif act == 'set_policy':
                p = str(body.get('path', ''))
                if p and os.path.isfile(p):
                    ok = self.nav.load_onnx_policy(p)
                    if ok:
                        self.policy_path = p
                        if self.replayer is not None:
                            self.replayer.nav.load_onnx_policy(p)
                        return {'ok': True, 'policy_path': p}
                    return {'ok': False, 'error': 'Khong nap duoc ONNX'}
                self.nav.load_onnx_policy('')
                self.policy_path = ''
                if self.replayer is not None:
                    self.replayer.nav.load_onnx_policy('')
                return {'ok': True, 'policy_path': ''}
            elif act == 'set_params':
                updates = body.get('params', {})
                self.nav.update_params(updates)
                self.tl_gate.update_params(updates)
                self.cam_arb.update_params(updates)
                self.low_obs_tracker.update_params(updates)
                if 'cam_deadend_max_dist_m' in updates or 'cam_deadend_min_dist_m' in updates:
                    self.env.cam_deadend_min_dist_m = float(self.nav.params.get('cam_deadend_min_dist_m', 0.45))
                    self.env.cam_deadend_max_dist_m = float(self.nav.params.get('cam_deadend_max_dist_m', 2.25))
                    self.env.refresh_sensor_after_map_edit()
                if self.replayer is not None:
                    self.replayer.nav.update_params(updates)
            elif act == 'set_flags':
                if 'sensor_profile' in body:
                    sp = str(body['sensor_profile'])
                    if sp in SENSOR_PROFILES:
                        self.sensor_profile = sp
                        self.realistic_noise = bool(SENSOR_PROFILES[sp]['realistic_noise'])
                        self.env.apply_sensor_profile(sp)
                elif 'realistic_noise' in body:
                    self.realistic_noise = bool(body['realistic_noise'])
                    self.sensor_profile = 'reallife_formex' if self.realistic_noise else 'ideal'
                    self.env.apply_sensor_profile(self.sensor_profile)
                if 'domain_rand' in body:
                    self.domain_rand = bool(body['domain_rand'])
                if 'use_true_odom' in body:
                    self.use_true_odom = bool(body['use_true_odom'])
                if 'use_anchor_memory' in body:
                    self.nav.update_params({'use_anchor_memory': 1.0 if body['use_anchor_memory'] else 0.0})
                if 'use_deadend_lookahead' in body:
                    self.nav.update_params({'use_deadend_lookahead': 1.0 if body['use_deadend_lookahead'] else 0.0})
                if 'use_adaptive_speed' in body:
                    self.nav.update_params({'use_adaptive_speed': 1.0 if body['use_adaptive_speed'] else 0.0})
                if 'use_temporal_map' in body:
                    self.nav.update_params({'use_temporal_map': 1.0 if body['use_temporal_map'] else 0.0})
                if 'use_manhattan_lines' in body:
                    self.nav.update_params({'use_manhattan_lines': 1.0 if body['use_manhattan_lines'] else 0.0})
                if 'use_corridor_centering' in body:
                    self.nav.update_params({'use_corridor_centering': 1.0 if body['use_corridor_centering'] else 0.0})
                if 'use_dwa_critic' in body:
                    self.nav.update_params({'use_dwa_critic': 1.0 if body['use_dwa_critic'] else 0.0})
                if 'use_tl_camera' in body:
                    self.tl_gate.update_params({'use_tl_camera': 1.0 if body['use_tl_camera'] else 0.0})
                if 'use_cam_deadend' in body:
                    val_cd = 1.0 if body['use_cam_deadend'] else 0.0
                    self.nav.update_params({'use_cam_deadend': val_cd})
                    self.tl_gate.update_params({'use_cam_deadend': val_cd})
                if 'use_cam_primary' in body:
                    val_cp = 1.0 if body['use_cam_primary'] else 0.0
                    self.tl_gate.update_params({'use_cam_primary': val_cp})
                    self.cam_arb.update_params({'use_cam_primary': val_cp})
                if 'use_cam_low_obs' in body:
                    val_lo = 1.0 if body['use_cam_low_obs'] else 0.0
                    self.tl_gate.update_params({'use_cam_low_obs': val_lo})
                    self.cam_arb.update_params({'use_cam_low_obs': val_lo})
                    self.low_obs_tracker.update_params({'use_cam_low_obs': val_lo})
                if 'speed_mult' in body:
                    self.speed_mult = float(body['speed_mult'])
                self.env.base_sensor['realistic_noise'] = self.realistic_noise
                self.env.sen['realistic_noise'] = self.realistic_noise
                self.env.domain_randomization = self.domain_rand
            elif act == 'manual_keys':
                keys = body.get('keys', {})
                for k in self._manual_keys:
                    if k in keys:
                        self._manual_keys[k] = bool(keys[k])
                if self.mode == 'manual':
                    self.running = True
            elif act == 'load_replay':
                name = str(body.get('session', ''))
                for s in self.sessions:
                    if s['name'] == name:
                        self.replayer = RealSessionReplayer(s['path'], self.nav.params)
                        self.mode = 'replay'
                        self.running = True
                        break
            elif act == 'replay_seek':
                if self.replayer is not None:
                    self.replayer.seek(int(body.get('frame', 0)))
            elif act == 'add_barrier':
                if body.get('snap', False):
                    seg = self.env.track.compute_corridor_barrier(
                        body.get('x', 0.0), body.get('y', 0.0),
                        orientation=body.get('orientation', 'auto'),
                    )
                    if seg is None:
                        return {'ok': False, 'error': 'Diem chon nam trong dao'}
                    self._push_undo_locked()
                    idx = self.env.track.add_barrier(*seg)
                else:
                    x0, y0 = float(body.get('x0', 0.0)), float(body.get('y0', 0.0))
                    x1, y1 = float(body.get('x1', 0.0)), float(body.get('y1', 0.0))
                    if math.hypot(x1 - x0, y1 - y0) < 0.06:
                        return {'ok': False, 'error': 'Vach chan qua ngan (< 6cm)'}
                    self._push_undo_locked()
                    idx = self.env.track.add_barrier(x0, y0, x1, y1)
                if idx is None:
                    self._undo_stack.pop()
                    return {'ok': False, 'error': 'Khong them duoc vach chan'}
                return self._track_edit_resp_locked(True, {'kind': 'barrier', 'index': idx})
            elif act == 'add_obstacle':
                self._push_undo_locked()
                idx = self.env.track.add_obstacle(
                    body.get('cx', 0.0), body.get('cy', 0.0),
                    w=body.get('w', 0.20), h=body.get('h', 0.20),
                )
                return self._track_edit_resp_locked(True, {'kind': 'obstacle', 'index': idx})
            elif act == 'add_low_obstacle':
                self._push_undo_locked()
                idx = self.env.track.add_low_obstacle(
                    body.get('cx', 0.0), body.get('cy', 0.0),
                    w=body.get('w', 0.16), h=body.get('h', 0.16),
                    height_m=body.get('height_m', 0.06),
                )
                return self._track_edit_resp_locked(True, {'kind': 'low_obstacle', 'index': idx})
            elif act == 'add_circle':
                self._push_undo_locked()
                idx = self.env.track.add_circle(
                    body.get('cx', 0.0), body.get('cy', 0.0),
                    r=body.get('r', 0.07), kind=body.get('kind', 'cylinder'),
                )
                return self._track_edit_resp_locked(True, {'kind': 'circle', 'index': idx})
            elif act == 'add_traffic_light':
                self._push_undo_locked()
                idx = self.env.track.add_traffic_light(
                    body.get('cx', 0.0), body.get('cy', 0.0),
                    orientation=body.get('orientation', 'auto'),
                    mode=body.get('mode', 'auto'),
                    red_s=body.get('red_s', 15.0),
                    green_s=body.get('green_s', 15.0),
                )
                if idx is None:
                    self._undo_stack.pop()
                    return {'ok': False, 'error': 'Khong dat duoc khung den ben trong dao'}
                return self._track_edit_resp_locked(True, {'kind': 'traffic_light', 'index': idx})
            elif act == 'set_traffic_light_mode':
                mode_tl = str(body.get('mode', 'auto')).lower()
                idx_tl = body.get('index', None)
                targets = (
                    [int(idx_tl)] if idx_tl is not None and 0 <= int(idx_tl) < len(self.env.track.traffic_lights)
                    else list(range(len(self.env.track.traffic_lights)))
                )
                for ti in targets:
                    g = self.env.track.traffic_lights[ti]
                    g['mode'] = mode_tl
                    if 'red_s' in body:
                        g['red_s'] = max(1.0, float(body['red_s']))
                    if 'green_s' in body:
                        g['green_s'] = max(1.0, float(body['green_s']))
                self.env.refresh_sensor_after_map_edit()
                return self._track_edit_resp_locked(True)
            elif act == 'update_blocker':
                kind = str(body.get('kind', ''))
                idx = int(body.get('index', -1))
                data = body.get('data', {})
                record_undo = bool(body.get('record_undo', True))
                prev = self.env.track.snapshot_blockers() if record_undo else None
                ok = self.env.track.update_blocker(kind, idx, data)
                if not ok:
                    return {'ok': False, 'error': 'Khong cap nhat duoc vat can'}
                if record_undo and prev is not None:
                    self._undo_stack.append(prev)
                    if len(self._undo_stack) > 40:
                        self._undo_stack = self._undo_stack[-40:]
                return self._track_edit_resp_locked(True, {'kind': kind, 'index': idx})
            elif act == 'delete_blocker':
                kind = str(body.get('kind', ''))
                idx = int(body.get('index', -1))
                prev = self.env.track.snapshot_blockers()
                if not self.env.track.delete_blocker(kind, idx):
                    return {'ok': False, 'error': 'Khong tim thay vat can de xoa'}
                self._undo_stack.append(prev)
                if len(self._undo_stack) > 40:
                    self._undo_stack = self._undo_stack[-40:]
                return self._track_edit_resp_locked(True)
            elif act == 'clear_blockers':
                self._push_undo_locked()
                self.env.track.clear_blockers(target=body.get('target', 'all'))
                return self._track_edit_resp_locked(True)
            elif act == 'restore_track':
                self._push_undo_locked()
                self.env.track.restore_default_blockers()
                return self._track_edit_resp_locked(True)
            elif act == 'undo_track':
                if not self._undo_stack:
                    return {'ok': False, 'error': 'Khong con thao tac de hoan tac'}
                snap = self._undo_stack.pop()
                self.env.track.load_blockers(snap)
                return self._track_edit_resp_locked(True)
            elif act == 'save_layout':
                try:
                    os.makedirs(os.path.dirname(DEFAULT_CUSTOM_LAYOUT_JSON), exist_ok=True)
                    payload = {
                        'scenario': self.env.scenario,
                        'seed': self.env.seed,
                        'blockers': self.env.track.snapshot_blockers(),
                    }
                    with open(DEFAULT_CUSTOM_LAYOUT_JSON, 'w', encoding='utf-8') as f:
                        json.dump(payload, f, indent=2)
                    return {'ok': True, 'saved_to': DEFAULT_CUSTOM_LAYOUT_JSON}
                except Exception as exc:
                    return {'ok': False, 'error': str(exc)}
            elif act == 'load_layout':
                if not os.path.isfile(DEFAULT_CUSTOM_LAYOUT_JSON):
                    return {'ok': False, 'error': 'Chua co file bo cuc da luu'}
                try:
                    with open(DEFAULT_CUSTOM_LAYOUT_JSON, 'r', encoding='utf-8') as f:
                        payload = json.load(f)
                    self._push_undo_locked()
                    self.env.track.load_blockers(payload.get('blockers', {}))
                    return self._track_edit_resp_locked(True)
                except Exception as exc:
                    return {'ok': False, 'error': str(exc)}
            elif act == 'save_config':
                try:
                    cfg = load_sense_config()
                    cfg['sense_nav'] = dict(self.nav.params)
                    p = save_sense_config(cfg, os.path.join(SENSE_DIR, 'configs', 'sense_tuned.json'))
                    return {'ok': True, 'saved_to': p}
                except Exception as exc:
                    return {'ok': False, 'error': str(exc)}
            return {'ok': True}


# =============================================================================
# 3. HTTP SERVER (MULTI-THREADED, LOCALHOST)
# =============================================================================

class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(engine, html_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj, code=200):
            raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                with io.open(html_path, 'r', encoding='utf-8') as f:
                    raw = f.read().encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == '/api/init':
                self._send_json(engine.init_payload())
            elif path == '/api/state':
                self._send_json(engine.state_payload())
            elif path == '/api/track':
                with engine.lock:
                    self._send_json({
                        'track': engine.env.track.to_dict(),
                        'track_rev': engine._track_rev,
                        'undo_count': len(engine._undo_stack),
                    })
            else:
                self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            if path == '/api/action':
                n = int(self.headers.get('Content-Length', '0') or 0)
                body = json.loads(self.rfile.read(n).decode('utf-8')) if n > 0 else {}
                self._send_json(engine.handle_action(body))
            else:
                self.send_error(404)

    return Handler


# =============================================================================
# 4. HEADLESS MULTI-SCENARIO BENCHMARK & REAL REPLAY AUDIT (FOR PAPER!)
# =============================================================================

def run_headless_benchmark(seeds=3, domain_rand=False, max_steps=1450, out_path=DEFAULT_BENCH_JSON):
    """Chay benchmark so sanh v1 (khong recon) vs v2 (Grazing-Recon + Diem Neo Nga Ba + Tuong Ao)."""
    seed_list = [42 + 17 * i for i in range(int(seeds))]
    results = {'seeds': seed_list, 'domain_randomization': bool(domain_rand), 'configs': {}}

    configs = [
        ('v1_baseline_no_recon', {'use_scan_recon': 0.0, 'use_anchor_memory': 0.0, 'fov_deg': 110.0, 'junction_bias': 0.0}),
        ('v2_ftg_anchor_virtual_wall', {'use_scan_recon': 1.0, 'use_anchor_memory': 1.0, 'fov_deg': 90.0, 'junction_bias': 0.0}),
    ]

    for cname, base_p in configs:
        print('\n=== BENCHMARK: %s (seeds=%d, DR=%s, Odom=NO) ===' % (cname, len(seed_list), domain_rand))
        print('%-18s %8s %8s %9s %8s %9s %9s %8s' % (
            'Scenario', 'Loop%', 'ZeroCol%', 'MinCl(m)', 'LapT(s)', 'OdomErr', 'YawErr', 'InferMs'))
        sc_rows = []
        for sc in SCENARIO_NAMES:
            loops, zero_cols, min_cls, lap_ts, odom_errs, yaw_errs, infers = [], [], [], [], [], [], []
            for sd in seed_list:
                p = dict(base_p)
                if sc == 'photo_layout' and cname.startswith('v2'):
                    p['junction_bias'] = 0.8
                env = LidarSimEnv(sc, seed=sd, domain_randomization=domain_rand, max_steps=max_steps)
                nav = LidarGapNavigator(params=p)
                obs = env.reset(sc, seed=sd)
                t_inf = 0.0
                steps_run = 0
                for _ in range(max_steps):
                    t0 = time.perf_counter()
                    out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                                   odom=None, odom_valid=False)
                    t_inf += (time.perf_counter() - t0) * 1000.0
                    steps_run += 1
                    obs, _r, done, info = env.step((out['steer'], out['throttle']))
                    if done:
                        break
                loops.append(1.0 if info['loop_completed'] else 0.0)
                zero_cols.append(1.0 if info['collision_count'] == 0 else 0.0)
                min_cls.append(float(info['min_clearance_m']))
                lap_ts.append(float(info['sim_t']))
                infers.append(t_inf / max(1, steps_run))

                c0, s0 = math.cos(env.start_yaw), math.sin(env.start_yaw)
                ex_l, ey_l, eyaw_l = out['est_pose']
                ex_w = ex_l * c0 - ey_l * s0
                ey_w = ex_l * s0 + ey_l * c0
                odom_errs.append(math.hypot((env.x - env.start_x) - ex_w, (env.y - env.start_y) - ey_w))
                tyaw = math.atan2(math.sin(env.yaw - env.start_yaw), math.cos(env.yaw - env.start_yaw))
                yaw_errs.append(abs(math.degrees(math.atan2(math.sin(eyaw_l - tyaw), math.cos(eyaw_l - tyaw)))))

            row = {
                'scenario': sc,
                'loop_rate_pct': round(100.0 * float(np.mean(loops)), 1),
                'zero_collision_pct': round(100.0 * float(np.mean(zero_cols)), 1),
                'avg_min_clearance_m': round(float(np.mean(min_cls)), 3),
                'avg_lap_time_s': round(float(np.mean(lap_ts)), 1),
                'avg_odom_err_m': round(float(np.mean(odom_errs)), 2),
                'avg_yaw_err_deg': round(float(np.mean(yaw_errs)), 1),
                'avg_infer_ms': round(float(np.mean(infers)), 2),
            }
            sc_rows.append(row)
            print('%-18s %7.1f%% %7.1f%% %8.3fm %7.1fs %8.2fm %7.1fd %7.2fms' % (
                sc, row['loop_rate_pct'], row['zero_collision_pct'], row['avg_min_clearance_m'],
                row['avg_lap_time_s'], row['avg_odom_err_m'], row['avg_yaw_err_deg'], row['avg_infer_ms']))

        overall = {
            'overall_loop_rate_pct': round(float(np.mean([r['loop_rate_pct'] for r in sc_rows])), 1),
            'overall_zero_col_pct': round(float(np.mean([r['zero_collision_pct'] for r in sc_rows])), 1),
            'overall_min_clearance_m': round(float(np.mean([r['avg_min_clearance_m'] for r in sc_rows])), 3),
            'overall_odom_err_m': round(float(np.mean([r['avg_odom_err_m'] for r in sc_rows])), 2),
            'overall_yaw_err_deg': round(float(np.mean([r['avg_yaw_err_deg'] for r in sc_rows])), 1),
            'overall_infer_ms': round(float(np.mean([r['avg_infer_ms'] for r in sc_rows])), 2),
            'scenarios': sc_rows,
        }
        results['configs'][cname] = overall
        print('--> OVERALL %-22s: Loop=%5.1f%% | ZeroCol=%5.1f%% | MinCl=%.3fm | OdomErr=%.2fm | YawErr=%.1fd | Infer=%.2fms' % (
            cname, overall['overall_loop_rate_pct'], overall['overall_zero_col_pct'],
            overall['overall_min_clearance_m'], overall['overall_odom_err_m'],
            overall['overall_yaw_err_deg'], overall['overall_infer_ms']))

    if out_path:
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print('\nDa luu ket qua benchmark -> %s' % out_path)
    return results


def run_replay_audit(data_dir=DEFAULT_DATA_DIR):
    """So sanh v1 vs v2 khi phat lai toan bo du lieu thuc te thu tren jetracer_04."""
    sessions = list_real_sessions(data_dir)
    if not sessions:
        print('Khong tim thay phien du lieu thuc te trong: %s' % data_dir)
        return None
    print('\n=== REAL DATASET OFFLINE REPLAY AUDIT (%d sessions) ===' % len(sessions))
    print('%-42s %5s | %9s %9s | %9s %9s | %7s' % (
        'Session', 'N', 'v1_StrStd', 'v2_StrStd', 'v1_Jit', 'v2_Jit', 'EstS(m)'))
    summary = []
    for s in sessions:
        npz = np.load(os.path.join(s['path'], 'scans.npz'), allow_pickle=True)
        ts = npz['timestamps_mono'].astype(np.float64)
        r180 = npz['ranges_180'].astype(np.float32)
        v180 = npz['valid_180'].astype(np.uint8)
        cmd = npz['cmd'].astype(np.float32)
        nav1 = LidarGapNavigator({'use_scan_recon': 0.0, 'fov_deg': 110.0})
        nav2 = LidarGapNavigator({'use_scan_recon': 1.0, 'fov_deg': 90.0})
        st1, st2 = [], []
        for i in range(len(ts)):
            dt = max(0.03, min(0.30, float(ts[i] - ts[i - 1]))) if i > 0 else 0.128
            t_rel = float(ts[i] - ts[0])
            o1 = nav1.step(r180[i], v180[i], dt, t_rel, odom=None, odom_valid=False)
            o2 = nav2.step(r180[i], v180[i], dt, t_rel, odom=None, odom_valid=False)
            st1.append(o1['steer'])
            st2.append(o2['steer'])
        st1 = np.asarray(st1, dtype=np.float32)
        st2 = np.asarray(st2, dtype=np.float32)
        # Do on dinh tren cac doan nguoi lai di THANG (|human_steer| < 0.05 & human_thr > 0.1)
        straight = (np.abs(cmd[:, 0]) < 0.05) & (cmd[:, 1] > 0.10)
        s1_std = float(np.std(st1[straight])) if np.any(straight) else 0.0
        s2_std = float(np.std(st2[straight])) if np.any(straight) else 0.0
        j1 = float(np.mean(np.abs(np.diff(st1)))) if len(st1) > 1 else 0.0
        j2 = float(np.mean(np.abs(np.diff(st2)))) if len(st2) > 1 else 0.0
        row = {
            'session': s['name'], 'n': len(ts),
            'v1_straight_std': round(s1_std, 3), 'v2_straight_std': round(s2_std, 3),
            'v1_steer_jitter': round(j1, 3), 'v2_steer_jitter': round(j2, 3),
            'est_travel_m': round(nav2.travel_dist_m, 2),
        }
        summary.append(row)
        print('%-42s %5d | %9.3f %9.3f | %9.3f %9.3f | %6.1fm' % (
            s['name'], len(ts), s1_std, s2_std, j1, j2, nav2.travel_dist_m))
    return summary


def main():
    ap = argparse.ArgumentParser(description='2D LiDAR Ackermann Simulator & Benchmark (Bai 2 - SENSE)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8769)
    ap.add_argument('--scenario', default='photo_single_loop', choices=SIM_SCENARIO_NAMES)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    ap.add_argument('--headless', action='store_true', help='Chay benchmark tu dong tat ca kich ban')
    ap.add_argument('--seeds', type=int, default=3, help='So luong random seeds moi kich ban')
    ap.add_argument('--dr', action='store_true', help='Bat Domain Randomization khi benchmark')
    ap.add_argument('--out', default=DEFAULT_BENCH_JSON)
    ap.add_argument('--replay-audit', action='store_true', help='Kiem thu offline tren data that jetracer_04')
    args = ap.parse_args()

    if args.replay_audit:
        run_replay_audit(args.data_dir)
        if not args.headless:
            return
    if args.headless:
        run_headless_benchmark(seeds=args.seeds, domain_rand=args.dr, out_path=args.out)
        return

    engine = SimSenseEngine(data_dir=args.data_dir, scenario=args.scenario, seed=args.seed)
    srv = _ThreadedHTTPServer((args.host, args.port), _make_handler(engine, DEFAULT_HTML))
    url = 'http://%s:%d' % (args.host, args.port)
    print('============================================================')
    print('  JetRacer SENSE 2D LiDAR Simulator & Real Replay Web UI')
    print('  Mo trinh duyet tai: %s' % url)
    print('  Kich ban: %s | Real sessions: %d' % (args.scenario, len(engine.sessions)))
    print('  Nhan Ctrl+C de dung.')
    print('============================================================')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        srv.server_close()


if __name__ == '__main__':
    main()
