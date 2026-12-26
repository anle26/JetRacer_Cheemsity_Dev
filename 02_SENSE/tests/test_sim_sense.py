# -*- coding: utf-8 -*-
"""Kiem thu tu dong Buoc 2: 2D LiDAR Ackermann Simulator + Web UI API + Real Replay + FTG v2.

    python 02_SENSE/tests/test_sim_sense.py
"""

from __future__ import print_function

import json
import math
import os
import sys
import time
from urllib.request import Request, urlopen

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TESTS_DIR)
WORKSPACE_DIR = os.path.dirname(SENSE_DIR)
DEPLOY_SRC = os.path.join(WORKSPACE_DIR, 'JetsonRacer_SS2_SEE_SENSE_DECIDE', 'src')

for p in (SENSE_DIR, DEPLOY_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim.lidar_sim_env import (  # noqa: E402
    A2_LEFT_DEADEND,
    SCENARIO_NAMES,
    LidarSimEnv,
    _official_base_geometry,
    build_scenario,
    calibrate_from_dataset,
)
from sim.sim_sense_app import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_HTML,
    SimSenseEngine,
    _make_handler,
    _ThreadedHTTPServer,
    list_real_sessions,
)
from smart_city.junction_map import JunctionMap  # noqa: E402
from smart_city.sense import LidarGapNavigator  # noqa: E402


def test_scenarios_and_raycaster():
    for sc in SCENARIO_NAMES:
        tmap = build_scenario(sc, seed=42)
        assert tmap.width_m > 4.0 and tmap.height_m > 2.5
        assert len(tmap.islands) >= 2
        env = LidarSimEnv(sc, seed=42)
        obs = env.reset(sc, seed=42)
        assert obs['ranges_180'].shape == (180,)
        assert obs['valid_180'].shape == (180,)
        assert not env.in_collision, 'Start pose bi va cham trong %s' % sc
        assert env.curr_clearance_m > 0.12, 'Khe start qua hep trong %s: %.3f' % (sc, env.curr_clearance_m)
    print('[OK] test_scenarios_and_raycaster (%d scenarios)' % len(SCENARIO_NAMES))


def test_anchor_backtrack_and_virtual_wall():
    for sc in ('t_junction_deep_deadend', 'obstacle_blocked_reroute', 'multi_deadend_maze', 'l_bend_deadend_map', 'random_maze_unseen'):
        env = LidarSimEnv(sc, seed=42, max_steps=1450)
        nav = LidarGapNavigator({'use_anchor_memory': 1.0, 'use_deadend_lookahead': 0.0, 'use_manhattan_lines': 0.0})
        obs = env.reset(sc, seed=42)
        stops = []
        last_mode = None
        for _ in range(1450):
            out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                           odom=None, odom_valid=False)
            if out['mode'] == 'CHECKPOINT_STOP':
                assert out['steer'] == out['throttle'] == 0.0
                if last_mode != 'CHECKPOINT_STOP':
                    assert last_mode == 'ANCHOR_BACKTRACK'
                    assert out['checkpoint']['state'] in ('arrived', 'crossed')
                    stops.append(obs['pose'])
            last_mode = out['mode']
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if done:
                break
        assert info['loop_completed'], 'Khong hoan thanh %s (wp=%.2f)' % (sc, info['wp_progress'])
        assert info['wp_progress'] >= 0.99, 'Khong di du 100%% waypoints trong %s (wp=%.2f)' % (sc, info['wp_progress'])
        assert info['collision_count'] == 0, 'Va cham trong %s: %d' % (sc, info['collision_count'])
        assert out['anchors_count'] >= 1, 'Chua dat Diem Neo Nga Ba trong %s' % sc
        if sc in ('t_junction_deep_deadend', 'obstacle_blocked_reroute', 'multi_deadend_maze', 'l_bend_deadend_map'):
            assert out['virtual_walls_count'] >= 1, 'Chua cam Tuong Ao khoa nhanh cut trong %s' % sc
            # Dam bao xe re thang vao nhanh moi (quang duong < 22m, KHONG quay nguoc 180 deg ve A1!)
            assert info['travel_dist_m'] < 22.0, 'Xe co dau hieu quay nguoc thay vi re nhanh moi trong %s (S=%.1fm)' % (
                sc, info['travel_dist_m'])
        if sc in ('t_junction_deep_deadend', 'obstacle_blocked_reroute'):
            assert len(stops) == 1 and len(nav.anchors) >= 2, (sc, stops, nav.anchors)
            x, y, _ = stops[0]
            opening_x = env.track.islands[3][2]
            assert 0.02 <= opening_x - x <= 0.20 and abs(y - env.start_y) <= 0.10, (sc, x, y)
            first, second = nav.anchors[:2]
            assert 0.03 <= opening_x - env.start_x - first['x'] <= 0.16
            opening_y = env.track.islands[3][3]
            assert 0.02 <= opening_y - env.start_y - second['y'] <= 0.17
    print('[OK] test_anchor_backtrack_and_virtual_wall (ALL 5 new dead-end & unseen maps PASS, 0 U-turn)')


def test_proactive_deadend_lookahead_and_early_turn():
    # 1. Ngo cut kin phia truoc (chan truoc + kin 2 ben) -> uu tien cua TRAI ngay tai nga ba, KHONG lao vao ngo cut!
    for sc in ('t_junction_deep_deadend', 'obstacle_blocked_reroute', 'multi_deadend_maze'):
        env = LidarSimEnv(sc, seed=42, max_steps=1450)
        nav = LidarGapNavigator({'use_deadend_lookahead': 1.0, 'use_anchor_memory': 1.0})
        obs = env.reset(sc, seed=42)
        backtracks = 0
        max_x_bottom = 0.0
        for _ in range(1450):
            out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                           odom=None, odom_valid=False)
            if out['mode'] == 'ANCHOR_BACKTRACK':
                backtracks += 1
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if env.y < 0.72:
                max_x_bottom = max(max_x_bottom, env.x)
            if done:
                break
        assert info['loop_completed'], 'Khong hoan thanh %s voi lookahead' % sc
        assert info['collision_count'] == 0, 'Va cham trong %s: %d' % (sc, info['collision_count'])
        assert nav.early_turn_count >= 1, 'Chua kich hoat uu tien cua som trong %s' % sc
        if sc in ('t_junction_deep_deadend', 'obstacle_blocked_reroute'):
            assert backtracks == 0, 'Van phai lui trong %s (backtracks=%d)' % (sc, backtracks)
        assert max_x_bottom < 2.85, 'Xe lao vao nhanh cut qua sau trong %s (max_x=%.2f)' % (sc, max_x_bottom)

    # 2. Goc cua chu L mo o cuoi hanh lang (l_bend_deadend_map) -> KHONG bao dong gia!
    env_l = LidarSimEnv('l_bend_deadend_map', seed=42, max_steps=1450)
    nav_l = LidarGapNavigator({'use_deadend_lookahead': 1.0, 'use_anchor_memory': 1.0})
    obs = env_l.reset('l_bend_deadend_map', seed=42)
    for _ in range(1450):
        out = nav_l.step(obs['ranges_180'], obs['valid_180'], env_l.dt, obs['sim_t'],
                         odom=None, odom_valid=False)
        obs, _r, done, info = env_l.step((out['steer'], out['throttle']))
        if done:
            break
    assert nav_l.early_turn_count == 0, 'Bao dong gia tren goc chu L: %d' % nav_l.early_turn_count
    assert info['loop_completed'] and info['collision_count'] == 0

    # 3. Chay tot ngay ca khi TAT bo nho tuong ao (thuan LiDAR khong can odom!) & voi vach chan tuy chinh
    for wall_x in (3.25, 3.80):
        env_c = LidarSimEnv('t_junction_deep_deadend', seed=42, max_steps=1450)
        obs = env_c.reset('t_junction_deep_deadend', seed=42)
        # Thay vach chan o hanh lang duoi bang vach tuy chinh tai wall_x
        env_c.track.barriers = [b for b in env_c.track.barriers if abs(b[0] - 4.29) > 0.1]
        env_c.track.add_barrier(wall_x, 0.0, wall_x, 0.725)
        env_c.refresh_sensor_after_map_edit()
        obs = env_c._get_obs()
        nav_c = LidarGapNavigator({'use_deadend_lookahead': 1.0, 'use_anchor_memory': 0.0})
        max_x_b = 0.0
        for _ in range(1450):
            out = nav_c.step(obs['ranges_180'], obs['valid_180'], env_c.dt, obs['sim_t'],
                             odom=None, odom_valid=False)
            obs, _r, done, info = env_c.step((out['steer'], out['throttle']))
            if env_c.y < 0.72:
                max_x_b = max(max_x_b, env_c.x)
            if done:
                break
        assert info['loop_completed'] and info['collision_count'] == 0, (wall_x, info)
        assert nav_c.early_turn_count >= 1 and max_x_b < 2.85, (wall_x, nav_c.early_turn_count, max_x_b)

    # 4. Kiem tra dieu toc thich nghi: chay nhanh khi thang chac chan, giam toc quet cham khi sap cua / thieu tia
    env_s = LidarSimEnv('photo_single_loop', seed=42, max_steps=1450)
    nav_s = LidarGapNavigator({'use_adaptive_speed': 1.0})
    obs = env_s.reset('photo_single_loop', seed=42)
    fast_thrs, scan_thrs = [], []
    for _ in range(1450):
        out = nav_s.step(obs['ranges_180'], obs['valid_180'], env_s.dt, obs['sim_t'],
                         odom=None, odom_valid=False)
        if out['speed_state'] == 'FAST':
            fast_thrs.append(out['throttle'])
        elif out['speed_state'] == 'SCAN_SLOW':
            scan_thrs.append(out['throttle'])
        obs, _r, done, info = env_s.step((out['steer'], out['throttle']))
        if done:
            break
    assert info['loop_completed'] and info['collision_count'] == 0
    assert len(fast_thrs) >= 20 and max(fast_thrs) >= 0.28, (len(fast_thrs), fast_thrs[:5])
    assert len(scan_thrs) >= 10 and min(scan_thrs) <= 0.17, (len(scan_thrs), scan_thrs[:5])
    assert float(np.mean(fast_thrs)) > float(np.mean(scan_thrs)) + 0.08

    print('[OK] test_proactive_deadend_lookahead_and_early_turn (U-pocket early turn, adaptive speed, 0 false L-turn)')


def test_checkpoint_crossing_between_scans():
    ranges = np.full(180, 2.0, dtype=np.float32)
    valid = np.ones(180, dtype=np.uint8)
    yaw = math.pi / 2.0
    for x, prev_y, cur_y, state in (
            (0.01, 0.06, 0.02, 'arrived'),
            (0.01, 0.09, -0.12, 'crossed'),
            (0.26, 0.09, -0.12, 'blocked'),
            (0.01, -0.06, 0.09, 'returning')):
        nav = LidarGapNavigator()
        nav.mode = 'ANCHOR_BACKTRACK'
        nav._rev_elapsed = 1.0
        nav._prev_thr = -0.22
        nav.odom_source = 'odom'
        nav.est_pose = (x, prev_y, yaw)
        nav.breadcrumbs = [(0.0, 0.0, yaw), (0.0, 0.11, yaw)]
        anchor = {'id': 1, 'x': 0.0, 'y': 0.0, 'yaw': yaw, 'bc_idx': 0,
                  'junction_xy': (0.0, 0.33), 'uses': 0,
                  'alt_side': 'left', 'front_open': True, 'other_open': False}
        nav.anchors = [anchor]
        nav._active_anchor = anchor
        nav._backtrack_path = list(nav.breadcrumbs)
        out = nav.step(ranges, valid, 0.128, 1.0, odom=(x, cur_y, yaw), odom_valid=True)
        assert out['checkpoint']['state'] == state, out
        if state == 'returning':
            assert out['mode'] == 'ANCHOR_BACKTRACK' and out['throttle'] < 0.0
            continue
        assert out['throttle'] == 0.0
        assert anchor['uses'] == (0 if state == 'blocked' else 1)
        assert out['virtual_walls_count'] == (0 if state == 'blocked' else 1)
        for i in range(2):
            out = nav.step(ranges, valid, 0.128, 1.128 + i * 0.128,
                           odom=(x, cur_y - 0.005 * (i + 1), yaw), odom_valid=True)
            assert out['throttle'] >= 0.0
        assert out['mode'] == ('CHECKPOINT_BLOCKED' if state == 'blocked' else 'BRANCH_TURN')
    print('[OK] test_checkpoint_crossing_between_scans (arrival, crossing direction and lateral bounds)')


def test_junction_memory_revisit_from_another_direction():
    memory = JunctionMap()
    first, revisit = memory.observe((0.0, 0.0), 0.0, (0, 1))
    assert not revisit and memory.nodes[first]['branches'][0]['state'] == 'unvisited'
    memory.record_progress((0.30, 0.0, 0.0))
    assert memory.nodes[first]['branches'][0]['state'] == 'exploring'
    assert memory.return_from_blocked(first, 0.0, ()) == 0
    assert memory.choose_turn(first, 0.0, preferred=0) == 1

    north = math.pi / 2.0
    memory.record_progress((0.02, 0.58, north))
    second, revisit = memory.observe((0.02, 1.20), north, (-1,))
    assert second != first and not revisit
    assert memory.nodes[first]['branches'][1] == {'state': 'visited', 'to_id': second}
    assert memory.nodes[second]['branches'][2]['to_id'] == first

    # Cung mot nhanh Dong: di thang luc dau, re trai khi quay ve tu phia Bac.
    recognized, revisit = memory.observe((0.10, -0.07), -north + 0.08, (0, 1, -1))
    assert recognized == first and revisit and len(memory.nodes) == 2
    assert memory.nodes[first]['branches'][0]['state'] == 'blocked'
    assert memory.choose_turn(first, -north + 0.08, preferred=1) == 0
    assert memory.choose_turn(first, -north + 0.08, preferred=1, open_turns=(1,)) is None
    # Trong hai nhanh mo, uu tien nhanh chua di thay vi nhanh Tay da den luc dau.
    assert memory.choose_turn(first, -north + 0.08, preferred=-1) == 0
    print('[OK] test_junction_memory_revisit_from_another_direction')


def test_a2_left_deadend_reroute():
    engine = SimSenseEngine(scenario=A2_LEFT_DEADEND, seed=42)
    try:
        with engine.lock:
            engine.running = False
            engine._reset_sim_locked()
            env = engine.env
            jx, jy = env.track.waypoints[1]
            stops = []
            left_backtracks = 0
            last_mode = None
            for _ in range(env.max_steps):
                x, y, yaw = env.x, env.y, env.yaw
                engine._step_sim_locked()
                out = engine._last_nav_out
                mode = out['mode']
                cp = out['checkpoint']
                if mode == 'ANCHOR_BACKTRACK' and last_mode != mode and cp['id'] == 2:
                    assert x < jx - 0.18 and abs(y - jy) < 0.16 and math.cos(yaw) < -0.90
                    left_backtracks += 1
                if mode == 'CHECKPOINT_STOP' and last_mode != mode:
                    assert cp['state'] in ('arrived', 'crossed') and out['throttle'] == 0.0
                    stops.append(cp['id'])
                    if cp['id'] == 2:
                        assert abs(x - jx) <= 0.16 and 0.24 <= jy - y <= 0.43
                last_mode = mode
                if env.loop_completed or mode == 'CHECKPOINT_BLOCKED':
                    break

            state = engine.state_payload()['sim']
            assert left_backtracks == 1 and stops == [1, 2], (left_backtracks, stops, state['event_log'])
            assert state['loop_completed'] and state['wp_progress'] == 1.0 and state['collision_count'] == 0
            assert len(state['virtual_walls']) == 2
            x1, y1, x2, y2 = state['virtual_walls'][1]
            assert 0.25 <= jx - (x1 + x2) / 2.0 <= 0.55 and abs(y2 - y1) > abs(x2 - x1)
            a1, a2 = state['anchors'][:2]
            j2 = next(j for j in state['junctions'] if j['id'] == a2['junction_id'])
            west = next(b for b in j2['branches'] if math.cos(b['yaw']) < -0.9)
            east = next(b for b in j2['branches'] if math.cos(b['yaw']) > 0.9)
            south = next(b for b in j2['branches'] if math.sin(b['yaw']) < -0.9)
            assert west['state'] == 'blocked' and east['state'] == 'visited'
            assert south['state'] == 'visited' and south['to_id'] == a1['junction_id']
    finally:
        engine.stop()
    print('[OK] test_a2_left_deadend_reroute (left turn, return to A2, completed lap)')


def test_closed_loop_and_odom_accuracy():
    for sc, jb in [('photo_single_loop', 0.0), ('photo_layout', 0.8), ('cap2_multi', 0.0), ('dead_end_trap', 0.0)]:
        env = LidarSimEnv(sc, seed=42, max_steps=1150)
        nav = LidarGapNavigator({'junction_bias': jb})
        obs = env.reset(sc, seed=42)
        for _ in range(1150):
            out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                           odom=None, odom_valid=False)
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if done:
                break
        assert info['loop_completed'], 'Khong hoan thanh vong: %s (wp=%.2f)' % (sc, info['wp_progress'])
        assert info['collision_count'] == 0, 'Bi va cham trong %s: %d' % (sc, info['collision_count'])
        assert info['min_clearance_m'] >= 0.035, 'Khe an toan qua nho: %.3f' % info['min_clearance_m']
        # Kiem tra do chinh xac Scan-Match Odom (khong can ROS /odom!)
        c0, s0 = math.cos(env.start_yaw), math.sin(env.start_yaw)
        ex_l, ey_l, _ = out['est_pose']
        ex_w = ex_l * c0 - ey_l * s0
        ey_w = ex_l * s0 + ey_l * c0
        err = math.hypot((env.x - env.start_x) - ex_w, (env.y - env.start_y) - ey_w)
        assert err < 0.45, 'Sai so Scan-Match Odom qua lon trong %s: %.2fm' % (sc, err)
    print('[OK] test_closed_loop_and_odom_accuracy (4 key scenarios 100% loop, 0 col, <0.45m odom err)')


def test_real_dataset_calibration():
    sessions = list_real_sessions(DEFAULT_DATA_DIR)
    if not sessions:
        print('[SKIP] test_real_dataset_calibration (chua co du lieu that trong 02_SENSE/data/sense_lidar)')
        return
    prof = calibrate_from_dataset(DEFAULT_DATA_DIR)
    assert prof is not None and prof['total_frames'] > 500
    assert 5.0 < prof['sensor']['hz'] < 12.0
    assert 0.40 < prof['track']['inner_lane_m'] < 0.65
    assert 0.60 < prof['track']['outer_lane_m'] < 0.90
    print('[OK] test_real_dataset_calibration (%d frames, %.2f Hz, lanes=%.3f/%.3fm)' % (
        prof['total_frames'], prof['sensor']['hz'],
        prof['track']['inner_lane_m'], prof['track']['outer_lane_m']))


def test_web_ui_http_api():
    engine = SimSenseEngine(data_dir=DEFAULT_DATA_DIR, scenario='photo_single_loop', seed=42)
    srv = _ThreadedHTTPServer(('127.0.0.1', 0), _make_handler(engine, DEFAULT_HTML))
    port = srv.server_address[1]
    import threading
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = 'http://127.0.0.1:%d' % port
    try:
        html = urlopen(base + '/').read().decode('utf-8')
        assert 'JetRacer SENSE' in html and '/api/state' in html

        init_data = json.loads(urlopen(base + '/api/init').read().decode('utf-8'))
        assert 'photo_single_loop' in init_data['scenarios'] and A2_LEFT_DEADEND in init_data['scenarios']
        assert len(init_data['track']['islands']) == 6

        time.sleep(0.25)
        st = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
        assert st['mode'] == 'auto' and len(st['sim']['ranges_180']) == 180

        def _post(obj):
            req = Request(base + '/api/action', data=json.dumps(obj).encode('utf-8'),
                          headers={'Content-Type': 'application/json'})
            return json.loads(urlopen(req).read().decode('utf-8'))

        res = _post({'action': 'set_scenario', 'scenario': A2_LEFT_DEADEND, 'seed': 42})
        assert res['ok'] and res['track']['name'] == A2_LEFT_DEADEND
        res = _post({'action': 'set_scenario', 'scenario': 'cap1_static', 'seed': 99})
        assert res['ok'] and res['track']['name'] == 'cap1_static'

        _post({'action': 'set_mode', 'mode': 'manual'})
        _post({'action': 'manual_keys', 'keys': {'w': True, 'a': False, 'd': False, 's': False, 'shift': False}})
        _post({'action': 'step'})
        st_m = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
        assert st_m['mode'] == 'manual' and st_m['sim']['cmd_throttle'] > 0.1

        if init_data['sessions']:
            _post({'action': 'load_replay', 'session': init_data['sessions'][0]['name']})
            _post({'action': 'pause'})
            _post({'action': 'replay_seek', 'frame': 50})
            st_r = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
            assert st_r['mode'] == 'replay' and st_r['replay']['frame'] == 50

        onnx_pols = [p for p in init_data.get('policies', []) if p.get('path')]
        if onnx_pols:
            _post({'action': 'set_mode', 'mode': 'auto'})
            res_p = _post({'action': 'set_policy', 'path': onnx_pols[0]['path']})
            assert res_p.get('ok') is True
            _post({'action': 'step'})
            st_p = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
            assert st_p['sim']['nav_mode'] in ('ONNX_POLICY', 'FTG_CRUISE', 'FTG_AVOID')

        # Kiem thu chinh sua phan chan xe truc tiep (vach khop hem, vach tu ve, hop, tru, keo, xoa, hoan tac, reset)
        _post({'action': 'set_scenario', 'scenario': 'photo_single_loop', 'seed': 42})
        _post({'action': 'pause'})
        tr0 = json.loads(urlopen(base + '/api/track').read().decode('utf-8'))['track']
        n_bar0, n_obs0, n_cir0 = len(tr0['barriers']), len(tr0['obstacles']), len(tr0['circles'])
        # Dat vach tu khop ngay truoc mui xe (xe start o x=3.36, y=2.90, yaw=pi -> truoc mui la x=2.80, y=2.90)
        r_snap = _post({'action': 'add_barrier', 'snap': True, 'x': 2.80, 'y': 2.90, 'orientation': 'auto'})
        assert r_snap['ok'] and len(r_snap['track']['barriers']) == n_bar0 + 1
        bx0, by0, bx1, by1 = r_snap['track']['barriers'][-1]
        assert abs(bx0 - 2.80) < 0.02 and abs(bx1 - 2.80) < 0.02 and (by1 - by0) > 0.65
        st_after = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))['sim']
        # Tia thang phia truoc (bin 90 = 0 deg) phai nhin thay vach moi cach ~0.56m
        front_rays = [st_after['ranges_180'][k] for k in range(86, 95) if st_after['valid_180'][k]]
        assert front_rays and min(front_rays) < 0.80, front_rays

        # Dat hop chan + tru tron + di chuyen/resize hop
        r_obs = _post({'action': 'add_obstacle', 'cx': 1.20, 'cy': 2.90, 'w': 0.24, 'h': 0.18})
        assert r_obs['ok'] and len(r_obs['track']['obstacles']) == n_obs0 + 1
        r_upd = _post({'action': 'update_blocker', 'kind': 'obstacle', 'index': r_obs['index'],
                       'data': {'cx': 1.50, 'cy': 2.95, 'w': 0.30, 'h': 0.20}})
        assert r_upd['ok']
        ox0, oy0, ox1, oy1 = r_upd['track']['obstacles'][r_obs['index']]
        assert abs((ox0 + ox1) * 0.5 - 1.50) < 0.02 and abs((ox1 - ox0) - 0.30) < 0.02

        r_cir = _post({'action': 'add_circle', 'cx': 5.20, 'cy': 2.90, 'r': 0.08})
        assert r_cir['ok'] and len(r_cir['track']['circles']) == n_cir0 + 1

        # Reset phai giu nguyen bo cuc da chinh
        r_rst = _post({'action': 'reset'})
        assert len(r_rst['track']['barriers']) == n_bar0 + 1 and len(r_rst['track']['obstacles']) == n_obs0 + 1

        # Xoa + Hoan tac + Khoi phuc mac dinh
        r_del = _post({'action': 'delete_blocker', 'kind': 'obstacle', 'index': r_obs['index']})
        assert r_del['ok'] and len(r_del['track']['obstacles']) == n_obs0
        r_undo = _post({'action': 'undo_track'})
        assert r_undo['ok'] and len(r_undo['track']['obstacles']) == n_obs0 + 1
        r_clr = _post({'action': 'clear_blockers', 'target': 'all'})
        assert r_clr['ok'] and len(r_clr['track']['barriers']) == 0 and len(r_clr['track']['obstacles']) == 0
        r_rest = _post({'action': 'restore_track'})
        assert r_rest['ok'] and len(r_rest['track']['barriers']) == n_bar0 and len(r_rest['track']['obstacles']) == n_obs0
    finally:
        srv.shutdown()
        srv.server_close()
        engine.stop()
    print('[OK] test_web_ui_http_api (GET /, /api/init, /api/state, /api/track, POST auto/manual/replay/blocker-editor)')


def test_three_way_fake_turns_and_multilevel_dfs():
    """Kiem thu phat hien cua gia 3 huong (Thang/Trai/Phai), dong bo JunctionMap & lui DFS da cap."""
    _islands, m = _official_base_geometry()
    W = m['W']
    w3_far = (m['x_c1_1'] + 0.05, 0.0, m['x_c1_1'] + 0.05, m['y_b0'])
    w4 = (m['x_c1_1'], m['y_b1'] - 0.25, m['x_c2_0'], m['y_b1'] - 0.25)
    w5 = (m['x_c1_1'], m['y_t0'] + 0.30, m['x_c2_0'], m['y_t0'] + 0.30)
    w6 = (m['x_c0_0'], m['y_b1'], m['x_c0_0'], m['y_t0'])
    w_rb = (m['x_c2_1'], m['y_b1'], W, m['y_b1'])

    # 1. Bo cuc nhu anh nguoi dung (w1 keo sang trai, w2 day cao): phai di thang thoat nga tu khong lui/va cham
    env1 = LidarSimEnv('t_junction_deep_deadend', seed=42, max_steps=1300)
    env1.reset('t_junction_deep_deadend', seed=42)
    env1.track.barriers = [
        (1.38, m['y_b1'], 1.38, m['y_t0']),
        (m['x_c0_1'], 2.40, m['x_c1_0'], 2.40),
        (4.20, 0.0, 4.20, m['y_b0']),
        w4, w5, w6, w_rb,
    ]
    env1.track.rebuild_geometry()
    env1.refresh_sensor_after_map_edit()
    obs = env1._get_obs()
    nav1 = LidarGapNavigator()
    for _ in range(1300):
        out = nav1.step(obs['ranges_180'], obs['valid_180'], env1.dt, obs['sim_t'])
        obs, _r, done, info = env1.step((out['steer'], out['throttle']))
        if done:
            break
    assert info['loop_completed'] and info['collision_count'] == 0, info

    # 2. Ca 2 cua ben hong tai cross1 deu la CUA GIA (w1=1.35, East=3.55), chi thang Bac mo + DFS A3 -> A2 -> Tay
    env2 = LidarSimEnv('t_junction_deep_deadend', seed=42, max_steps=1600)
    env2.reset('t_junction_deep_deadend', seed=42)
    env2.track.barriers = [
        (1.35, m['y_b1'], 1.35, m['y_t0']),
        (3.55, m['y_b1'], 3.55, m['y_t0']),
        w3_far, w4, w5, w6, w_rb,
    ]
    env2.track.rebuild_geometry()
    env2.refresh_sensor_after_map_edit()
    obs = env2._get_obs()
    nav2 = LidarGapNavigator(params={'use_deadend_lookahead': 1.0})
    for _ in range(1600):
        out = nav2.step(obs['ranges_180'], obs['valid_180'], env2.dt, obs['sim_t'])
        obs, _r, done, info = env2.step((out['steer'], out['throttle']))
        if done:
            break
    logs2 = ' | '.join(e['msg'] for e in nav2.event_log)
    assert info['loop_completed'] and info['collision_count'] == 0, (info, logs2)
    assert 'CUA GIA BEN TRAI' in logs2 and 'CUA GIA BEN PHAI' in logs2, logs2
    assert ('tiep tuc lui DFS' in logs2 or 'nhan lai nga ba' in logs2), logs2

    # 3. Vach w3 dat xa (x=5.60, tat lookahead/manhattan de ep di qua ca A1 va A2) -> phai lui DFS da cap A2 -> A1 va ve dich!
    env3 = LidarSimEnv('t_junction_deep_deadend', seed=42, max_steps=1600)
    env3.reset('t_junction_deep_deadend', seed=42)
    env3.track.barriers = [
        (1.35, m['y_b1'], 1.35, m['y_t0']),
        (m['x_c0_1'], m['y_t1'], m['x_c1_0'], m['y_t1']),
        (5.60, 0.0, 5.60, m['y_b0']),
        w4, w5, w6, w_rb,
    ]
    env3.track.rebuild_geometry()
    env3.refresh_sensor_after_map_edit()
    obs = env3._get_obs()
    nav3 = LidarGapNavigator(params={'use_deadend_lookahead': 0.0, 'use_manhattan_lines': 0.0})
    for _ in range(1600):
        out = nav3.step(obs['ranges_180'], obs['valid_180'], env3.dt, obs['sim_t'])
        obs, _r, done, info = env3.step((out['steer'], out['throttle']))
        if done:
            break
    logs3 = ' | '.join(e['msg'] for e in nav3.event_log)
    assert info['loop_completed'] and info['collision_count'] == 0, (info, logs3)
    assert 'tiep tuc lui DFS' in logs3, logs3
    print('[OK] test_three_way_fake_turns_and_multilevel_dfs (custom w1/w2, 3-way fake side turns, DFS A3->A2 & A2->A1)')


def test_reallife_weak_formex_lidar_hybrid_v3():
    """Kiem thu Hybrid v3 (PersistentOccupancyMap + CorridorCentering + Ackermann DWA) tren LiDAR Formex yeu nang."""
    # 1. Kiem thu truc tiep co che CO DINH diem tuong khi cua cham (6s) roi quay sang goc mu tia (valid==0)
    from smart_city.sense import PersistentOccupancyMap
    pmap = PersistentOccupancyMap()
    r_hit = np.full(180, 4.0, dtype=np.float32)
    v_hit = np.zeros(180, dtype=np.uint8)
    r_hit[90] = 0.80  # tuong thang truoc 0.80m
    v_hit[90] = 1
    # Quet 3 lan trong luc cua cham (0.0s .. 1.0s) -> o tuong phai duoc CO DINH
    for k in range(3):
        pmap.update_and_fuse(r_hit, v_hit, (0.0, 0.0, 0.0), sim_t=0.5 * k, travel_dist_m=0.1 * k)
    assert pmap.pinned_count >= 1
    # 6 giay cua cham tiep theo (30 khung lien tuc khong con thay tia vao tuong cu, valid==0) -> map VAN nho tuong o bin 45!
    r_blind = np.full(180, 4.0, dtype=np.float32)
    v_blind = np.zeros(180, dtype=np.uint8)
    for k in range(1, 31):
        yaw_k = 0.5 * math.pi * (float(k) / 30.0)
        fr, fm = pmap.update_and_fuse(r_blind, v_blind, (0.0, 0.0, yaw_k),
                                      sim_t=1.0 + 0.2 * k, travel_dist_m=0.2 + 0.01 * k)
    assert fm[45] == 3 and abs(float(fr[45]) - 0.80) < 0.05, (int(fm[45]), float(fr[45]))
    # Khi tia DO THAT (valid==1) ban xuyen qua vi tri cu (0.80m) toi tuong moi 2.0m -> xoa o 0.80m & co dinh 2.0m!
    r_clr = np.full(180, 4.0, dtype=np.float32)
    v_clr = np.zeros(180, dtype=np.uint8)
    r_clr[45] = 2.0
    v_clr[45] = 1
    for k in range(4):
        pmap.update_and_fuse(r_clr, v_clr, (0.0, 0.0, 0.5 * math.pi), sim_t=7.2 + 0.13 * k, travel_dist_m=0.55)
    fr2, fm2 = pmap.update_and_fuse(r_blind, v_blind, (0.0, 0.0, 0.5 * math.pi), sim_t=7.8, travel_dist_m=0.55)
    assert fm2[45] == 3 and abs(float(fr2[45]) - 2.00) < 0.06, (int(fm2[45]), float(fr2[45]))

    # 2. Chay vong kin tren 5 kich ban kho voi LiDAR Formex yeu nang (reallife_extreme)
    for sc in ('reallife_formex_track', 'photo_t_deadend_branch2', 'photo_layout', 'slalom_narrow', 't_junction_deep_deadend'):
        env = LidarSimEnv(sc, seed=42, max_steps=1600, sensor_spec={'sensor_profile': 'reallife_extreme'})
        obs = env.reset(sc, seed=42)
        p = {'junction_bias': 0.8} if sc == 'photo_layout' else {}
        nav = LidarGapNavigator(params=p)
        tmp_used = 0
        pinned_max = 0
        man_segs_max = 0
        for _ in range(1600):
            out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'])
            if out.get('temporal_pts', 0) > 0:
                tmp_used += 1
            pinned_max = max(pinned_max, int(out.get('pinned_cells', 0)))
            man_segs_max = max(man_segs_max, len(nav.last_manhattan_segs))
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if done:
                break
        assert info['loop_completed'] and info['collision_count'] == 0, (sc, info)
        assert tmp_used >= 20 and pinned_max >= 30 and man_segs_max >= 3, (sc, tmp_used, pinned_max, man_segs_max)

    # 3. Kiem thu rieng nhanh du phong (tat Manhattan U-pocket): luu & nap lai ban do nga ba A1 tren photo_t_deadend_branch2
    env_fb = LidarSimEnv('photo_t_deadend_branch2', seed=42, max_steps=1600, sensor_spec={'sensor_profile': 'reallife_extreme'})
    obs_fb = env_fb.reset('photo_t_deadend_branch2', seed=42)
    nav_fb = LidarGapNavigator(params={'use_manhattan_lines': 0.0, 'use_deadend_lookahead': 0.0})
    saved_snap_max = 0
    for _ in range(1600):
        out_fb = nav_fb.step(obs_fb['ranges_180'], obs_fb['valid_180'], env_fb.dt, obs_fb['sim_t'])
        for a in nav_fb.anchors:
            saved_snap_max = max(saved_snap_max, len(a.get('map_snapshot', [])))
        obs_fb, _r, done_fb, info_fb = env_fb.step((out_fb['steer'], out_fb['throttle']))
        if done_fb:
            break
    logs_fb = ' | '.join(e['msg'] for e in nav_fb.event_log)
    assert info_fb['loop_completed'] and info_fb['collision_count'] == 0, (info_fb, logs_fb)
    assert saved_snap_max >= 20 and ('nap ' in logs_fb and 'diem map' in logs_fb), (saved_snap_max, logs_fb)
    print('[OK] test_reallife_weak_formex_lidar_hybrid_v3 (PersistentMap + Manhattan 0/90 walls + JunctionMap snapshot/restore + reallife_extreme 0 col)')


def test_decide_lidar_weave_and_traffic_light_camera():
    """Kiem thu Bai 3 DECIDE: LiDAR luon vat can Trai/Phai/Giua + Camera CHI nhan den xanh/do."""
    from smart_city.decide import DecideLidarCamNavigator, DecideTrafficLightGate

    # 1. Camera chi phan ung voi tl_red/tl_green, bo qua bien bao khac va tl_yellow
    gate = DecideTrafficLightGate()
    sign_only = [
        {'class_name': 'sign_stop', 'conf': 0.95, 'cx': 220, 'cy': 30, 'w': 30, 'h': 30},
        {'class_name': 'tl_yellow', 'conf': 0.95, 'cx': 220, 'cy': 30, 'w': 20, 'h': 20},
    ]
    g0 = gate.update(sign_only, 0.12, 0.12)
    assert g0['state'] == 'GO' and not g0['stop'] and g0['light_color'] == 'none', g0

    # 2. Den do -> APPROACH_RED -> toi vach -> WAIT_RED -> giu phanh suot 15s DO -> DEN XANH -> GO
    red_far = [{'class_name': 'tl_red', 'conf': 0.90, 'cx': 230, 'cy': 90, 'w': 16, 'h': 16, 'dist_m': 1.40}]
    g1 = gate.update(red_far, 0.12, 0.24)
    assert g1['state'] == 'APPROACH_RED' and not g1['stop'] and g1['speed_cap'] <= 0.16, g1
    red_near = [{'class_name': 'tl_red', 'conf': 0.92, 'cx': 235, 'cy': 36, 'w': 24, 'h': 24, 'dist_m': 0.60}]
    g2 = gate.update(red_near, 0.12, 0.36)
    assert g2['state'] == 'WAIT_RED' and g2['stop'] and gate.stop_count == 1, g2
    # Giu dung suot 15s den do lien tuc!
    for k in range(1, 101):
        gh = gate.update(red_near, 0.15, 0.36 + 0.15 * k)
        assert gh['state'] == 'WAIT_RED' and gh['stop'], (k, gh)
    # Mat tin hieu 0.5s (chuyen giao do -> xanh) -> VAN phai giu dung!
    g_hold = gate.update([], 0.20, 15.56)
    assert g_hold['state'] == 'WAIT_RED' and g_hold['stop'], g_hold
    green_det = [{'class_name': 'tl_green', 'conf': 0.91, 'cx': 235, 'cy': 36, 'w': 24, 'h': 24, 'dist_m': 0.60}]
    g3 = gate.update(green_det, 0.12, 15.68)
    assert g3['state'] == 'GO' and not g3['stop'] and g3['light_color'] == 'green', g3

    # 3. Chay tron vong 2 kich ban Bai 3 DECIDE (den DO 15s / XANH 15s) tren Express & Formex: 0 va cham, 0 vuot do!
    for prof in ('reallife_express', 'reallife_formex'):
        for sc in ('decide_lidar_tl_weave', 'decide_slalom_two_lights'):
            env = LidarSimEnv(sc, seed=42, max_steps=1900, sensor_spec={'sensor_profile': prof})
            obs = env.reset(sc, seed=42)
            assert len(env.track.traffic_lights) >= 1
            for g in env.track.traffic_lights:
                assert abs(float(g['red_s']) - 15.0) < 0.01 and abs(float(g['green_s']) - 15.0) < 0.01
                assert float(g.get('yellow_s', 0.0)) == 0.0
            nav = DecideLidarCamNavigator()
            for _ in range(1900):
                out = nav.step(
                    obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                    tl_dets=obs['tl_dets'], cam_deadend=obs.get('cam_deadend'),
                    cam_low_obs=obs.get('cam_low_obs'),
                )
                obs, _r, done, info = env.step((out['steer'], out['throttle']))
                if done:
                    break
            assert info['loop_completed'], (prof, sc, info)
            assert info['collision_count'] == 0, (prof, sc, info)
            assert info['red_violation_count'] == 0, (prof, sc, info)
            assert nav.tl_gate.stop_count >= 1, (prof, sc, nav.tl_gate.event_log)
    print('[OK] test_decide_lidar_weave_and_traffic_light_camera (L/R/center weave + Red/Green stop/go, 0 col, 0 red_viol)')


def test_camera_deadend_threshold_and_fusion():
    """Kiem thu Camera phat hien GOC CUT + NGUONG KHOANG CACH (chong re som tren duong thang dai)."""
    from smart_city.decide import DecideLidarCamNavigator, detect_cam_deadend_from_frame

    # 1. Kiem tra hinh hoc quang hoc tren sa ban:
    #    (a) Duong thang dai cach vach cut 2.86m (> nguong 2.25m) -> KHONG kich hoat (in_range=False)!
    env_far = LidarSimEnv('photo_t_deadend_branch2', seed=42, sensor_spec={'sensor_profile': 'reallife_formex'})
    obs_far = env_far.reset('photo_t_deadend_branch2', seed=42, start_pose=(0.85, 0.36, 0.0))
    de_far = obs_far['cam_deadend']
    assert de_far['detected'] and not de_far['in_range'] and de_far['dist_m'] > 2.25, de_far

    #    (b) Tien gan toi mieng Duong 2 (cach vach cut ~1.71m <= 2.25m) -> KICH HOAT trong nguong (in_range=True)!
    obs_near = env_far.reset('photo_t_deadend_branch2', seed=42, start_pose=(2.00, 0.36, 0.0))
    de_near = obs_near['cam_deadend']
    assert de_near['detected'] and de_near['in_range'] and 1.40 <= de_near['dist_m'] <= 2.10, de_near
    assert de_near['corner_left_xy'] is not None and de_near['corner_right_xy'] is not None, de_near

    #    (c) Ha nguong xuong 1.20m -> cung vi tri (1.71m) phai BO QUA (in_range=False)!
    env_far.cam_deadend_max_dist_m = 1.20
    env_far.refresh_sensor_after_map_edit()
    assert env_far.last_cam_deadend['detected'] and not env_far.last_cam_deadend['in_range'], env_far.last_cam_deadend

    #    (d) Goc chu L cuoi duong thang tren (x=1.80, y=2.86, yaw=pi nhin vao tuong x=0.0, mo ben trai!) -> KHONG phai goc cut!
    env_l = LidarSimEnv('decide_lidar_tl_weave', seed=42, sensor_spec={'sensor_profile': 'reallife_express'})
    obs_l = env_l.reset('decide_lidar_tl_weave', seed=42, start_pose=(1.80, 2.86, math.pi))
    assert not obs_l['cam_deadend']['detected'], obs_l['cam_deadend']

    #    (e) Hop vat can nho giua lan tren -> KHONG bao nham la goc cut (de LiDAR luon)!
    obs_box = env_l.reset('decide_lidar_tl_weave', seed=42, start_pose=(2.20, 2.86, math.pi))
    assert not obs_box['cam_deadend']['detected'], obs_box['cam_deadend']

    # 2. Chay tron vong photo_t_deadend_branch2 (TAT Manhattan U-pocket de CHI Camera goc cut cuu!):
    #    Xe phai re ngay vao Duong so 2, KHONG bao gio di sau vao Nhanh 1 (max_x_bot < 2.85m), 0 va cham!
    env_run = LidarSimEnv('photo_t_deadend_branch2', seed=42, max_steps=1600, sensor_spec={'sensor_profile': 'reallife_formex'})
    obs_run = env_run.reset('photo_t_deadend_branch2', seed=42)
    nav = DecideLidarCamNavigator(
        sense_params={'use_manhattan_lines': 0.0, 'use_deadend_lookahead': 0.0, 'use_cam_deadend': 1.0, 'cam_deadend_max_dist_m': 2.25},
        tl_params={'use_cam_deadend': 1.0, 'cam_deadend_max_dist_m': 2.25},
    )
    max_x_in_bot = 0.0
    for _ in range(1600):
        out = nav.step(
            obs_run['ranges_180'], obs_run['valid_180'], env_run.dt, obs_run['sim_t'],
            tl_dets=obs_run['tl_dets'], cam_deadend=obs_run.get('cam_deadend'),
        )
        obs_run, _r, done, info = env_run.step((out['steer'], out['throttle']))
        if env_run.y < 0.75:
            max_x_in_bot = max(max_x_in_bot, env_run.x)
        if done:
            break
    assert info['loop_completed'] and info['collision_count'] == 0, info
    assert nav.lidar_nav.cam_deadend_triggers >= 1, nav.lidar_nav.event_log
    assert max_x_in_bot < 2.85, ('Xe khong nen di sau vao nhanh cut 1!', max_x_in_bot, nav.lidar_nav.event_log)

    # 3. Kiem thu bo phan tich anh Camera that (OpenCV) tren anh gia lap 320x240:
    #    (a) Duong mo den -> False; (b) Tuong Formex gan (y=116 -> ~0.77m) -> True & in_range=True;
    #    (c) Tuong Formex xa cuoi duong thang (y=94 -> ~2.89m) -> True & in_range=False!
    img_open = np.full((240, 320, 3), 75, dtype=np.uint8)
    r_open = detect_cam_deadend_from_frame(img_open)
    assert not r_open['detected'], r_open

    img_close = np.full((240, 320, 3), 75, dtype=np.uint8)
    img_close[78:116, 20:300] = 225  # Tuong trang Formex gan (y_base=116px -> d~0.77m <= 2.25m)
    r_close = detect_cam_deadend_from_frame(img_close)
    assert r_close['detected'] and r_close['in_range'] and r_close['dist_m'] < 1.5, r_close

    img_far = np.full((240, 320, 3), 75, dtype=np.uint8)
    img_far[74:94, 20:300] = 225     # Tuong trang xa cuoi duong thang (y_base=94px -> d~2.89m > 2.25m)
    r_far = detect_cam_deadend_from_frame(img_far)
    assert r_far['detected'] and not r_far['in_range'] and r_far['dist_m'] > 2.25, r_far

    print('[OK] test_camera_deadend_threshold_and_fusion (Cam dead-end + threshold guard + L-corner safe + real-img OpenCV)')


def test_camera_primary_fast_with_lidar_avoidance():
    """Kiem thu che do CAMERA DAN DUONG CHINH (chay nhanh hon ro ret) + LIDAR NE VAT CAN (0 va cham, 0 vuot do)."""
    from smart_city.decide import DecideLidarCamNavigator

    # 1. So sanh toc do tren sa ban Formex thuc te: Camera chinh phai NHANH hon LiDAR thuan >= 15%!
    t_by_mode = {}
    for cam_p in (0.0, 1.0):
        env = LidarSimEnv('reallife_formex_track', seed=42, max_steps=1600, sensor_spec={'sensor_profile': 'reallife_formex'})
        obs = env.reset('reallife_formex_track', seed=42)
        nav = DecideLidarCamNavigator(tl_params={'use_cam_primary': cam_p})
        for _ in range(1600):
            out = nav.step(
                obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                tl_dets=obs['tl_dets'], cam_deadend=obs['cam_deadend'],
                cam_wall_rays=obs['cam_wall_rays'], cam_wall_angles=obs['cam_wall_angles'],
            )
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if done:
                break
        assert info['loop_completed'] and info['collision_count'] == 0, (cam_p, info)
        t_by_mode[cam_p] = float(info['sim_t'])
    assert t_by_mode[1.0] <= t_by_mode[0.0] * 0.85, ('Camera chinh phai nhanh hon LiDAR thuan!', t_by_mode)

    # 2. Chay tron vong 2 kich ban Bai 3 DECIDE (vat can + den Xanh/Do 15s) o che do Camera chinh + LiDAR ne:
    for prof in ('reallife_express', 'reallife_formex'):
        for sc in ('decide_lidar_tl_weave', 'decide_slalom_two_lights'):
            env = LidarSimEnv(sc, seed=42, max_steps=1900, sensor_spec={'sensor_profile': prof})
            obs = env.reset(sc, seed=42)
            nav = DecideLidarCamNavigator(tl_params={'use_cam_primary': 1.0})
            for _ in range(1900):
                out = nav.step(
                    obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                    tl_dets=obs['tl_dets'], cam_deadend=obs['cam_deadend'],
                    cam_wall_rays=obs['cam_wall_rays'], cam_wall_angles=obs['cam_wall_angles'],
                    cam_low_obs=obs.get('cam_low_obs'),
                )
                obs, _r, done, info = env.step((out['steer'], out['throttle']))
                if done:
                    break
            assert info['loop_completed'], (prof, sc, info)
            assert info['collision_count'] == 0, (prof, sc, info)
            assert info['red_violation_count'] == 0, (prof, sc, info)
            assert nav.tl_gate.stop_count >= 1, (prof, sc, nav.tl_gate.event_log)
            assert nav.arb.cam_fast_steps >= 180 and nav.arb.lidar_avoid_steps >= 80, (
                prof, sc, nav.arb.cam_fast_steps, nav.arb.lidar_avoid_steps
            )
    # 3. Kiem chung mo khoa 100% ga phan cung (`v_cam_fast = 1.00`): chay sieu nhanh (~39-45s), 0 va cham!
    env_max = LidarSimEnv('reallife_formex_track', seed=42, max_steps=1200, sensor_spec={'sensor_profile': 'reallife_express'})
    obs_m = env_max.reset('reallife_formex_track', seed=42)
    nav_m = DecideLidarCamNavigator(tl_params={'use_cam_primary': 1.0, 'v_cam_fast': 1.00, 'v_cam_corner': 0.45, 'v_cam_avoid': 0.38})
    vmax_seen = 0.0
    for _ in range(1200):
        out_m = nav_m.step(
            obs_m['ranges_180'], obs_m['valid_180'], env_max.dt, obs_m['sim_t'],
            tl_dets=obs_m['tl_dets'], cam_deadend=obs_m['cam_deadend'],
            cam_wall_rays=obs_m['cam_wall_rays'], cam_wall_angles=obs_m['cam_wall_angles'],
        )
        obs_m, _r, done_m, info_m = env_max.step((out_m['steer'], out_m['throttle']))
        vmax_seen = max(vmax_seen, abs(env_max.v))
        if done_m:
            break
    assert info_m['loop_completed'] and info_m['collision_count'] == 0, info_m
    assert vmax_seen >= 0.78 and info_m['sim_t'] <= 48.0, (vmax_seen, info_m)
    print('[OK] test_camera_primary_fast_with_lidar_avoidance (Cam %.1fs vs LiDAR %.1fs | MAX100%% %.1fs @ %.2fm/s | 0 col, 0 red_viol)' % (
        t_by_mode[1.0], t_by_mode[0.0], info_m['sim_t'], vmax_seen))


def test_camera_low_obstacle_detection_and_avoidance():
    """Kiem thu Camera nhan dien & ne VAT CAN THAP (< LiDAR 15cm): A/B (TAT->va cham vs BAT->0 va cham) + OpenCV."""
    from smart_city.decide import DecideLidarCamNavigator, detect_cam_low_obstacles_from_frame

    # 1. Kiem chung vat ly mo phong: khi TAT Camera vat thap (`use_cam_low_obs=0`), LiDAR khong thay -> SE VA CHAM!
    env_off = LidarSimEnv('decide_cam_low_obstacles', seed=42, max_steps=1200, sensor_spec={'sensor_profile': 'reallife_express'})
    obs_off = env_off.reset('decide_cam_low_obstacles', seed=42)
    nav_off = DecideLidarCamNavigator(tl_params={'use_cam_primary': 1.0, 'use_cam_low_obs': 0.0})
    for _ in range(1200):
        out = nav_off.step(
            obs_off['ranges_180'], obs_off['valid_180'], env_off.dt, obs_off['sim_t'],
            tl_dets=obs_off['tl_dets'], cam_deadend=obs_off['cam_deadend'],
            cam_wall_rays=obs_off['cam_wall_rays'], cam_wall_angles=obs_off['cam_wall_angles'],
            cam_low_obs=obs_off['cam_low_obs'],
        )
        obs_off, _r, done, info_off = env_off.step((out['steer'], out['throttle']))
        if done:
            break
    assert info_off['collision_count'] >= 1, ('LiDAR khong duoc thay vat thap 6cm!', info_off)

    # 2. Khi BAT Camera ne vat thap (`use_cam_low_obs=1`): chay ca 0.52 lan MAX 1.00 tren Express & Formex -> 0 VA CHAM!
    for prof, v_fast in (('reallife_express', 0.52), ('reallife_express', 1.00), ('reallife_formex', 1.00)):
        env_on = LidarSimEnv('decide_cam_low_obstacles', seed=42, max_steps=1800, sensor_spec={'sensor_profile': prof})
        obs_on = env_on.reset('decide_cam_low_obstacles', seed=42)
        nav_on = DecideLidarCamNavigator(tl_params={
            'use_cam_primary': 1.0, 'use_cam_low_obs': 1.0,
            'v_cam_fast': v_fast,
            'v_cam_corner': 0.45 if v_fast > 0.8 else 0.28,
            'v_cam_avoid': 0.36 if v_fast > 0.8 else 0.24,
        })
        cam_obs_steps = 0
        for _ in range(1800):
            out = nav_on.step(
                obs_on['ranges_180'], obs_on['valid_180'], env_on.dt, obs_on['sim_t'],
                tl_dets=obs_on['tl_dets'], cam_deadend=obs_on['cam_deadend'],
                cam_wall_rays=obs_on['cam_wall_rays'], cam_wall_angles=obs_on['cam_wall_angles'],
                cam_low_obs=obs_on['cam_low_obs'],
            )
            if out.get('mode') == 'CAM_OBS_AVOID':
                cam_obs_steps += 1
            obs_on, _r, done, info_on = env_on.step((out['steer'], out['throttle']))
            if done:
                break
        assert info_on['loop_completed'], (prof, v_fast, info_on)
        assert info_on['collision_count'] == 0, (prof, v_fast, info_on)
        assert info_on['red_violation_count'] == 0, (prof, v_fast, info_on)
        assert nav_on.low_obs_tracker.total_detections >= 5 and cam_obs_steps >= 80, (
            prof, v_fast, nav_on.low_obs_tracker.total_detections, cam_obs_steps
        )

    # 3. Kiem thu OpenCV tren anh Camera that 320x240: duong den sach -> 0; khoi cam thap tren duong -> bat dung!
    img_clean = np.full((240, 320, 3), 55, dtype=np.uint8)
    assert len(detect_cam_low_obstacles_from_frame(img_clean)) == 0
    img_obs = img_clean.copy()
    # Ve khoi vat can thap mau cam-vang dat o giua duong (y=138..162, x=142..178 -> d ~ 0.65m)
    img_obs[138:162, 142:178] = (20, 145, 235)
    dets_cv = detect_cam_low_obstacles_from_frame(img_obs)
    assert len(dets_cv) == 1 and 0.35 <= dets_cv[0]['x_m'] <= 1.20 and abs(dets_cv[0]['y_m']) <= 0.15, dets_cv
    print('[OK] test_camera_low_obstacle_detection_and_avoidance (OFF col=%d vs ON 0 col @ 0.52 & MAX1.00 + OpenCV)' % (
        info_off['collision_count'],))


def test_race_optimal_route_and_three_face_gantry():
    """Kiem thu lo trinh thi dau toi uu `decide_race_optimal`: Start Tren-Phai + Khung den 3 chieu (mat Nam) + duong vang."""
    from smart_city.decide import DecideLidarCamNavigator

    env_chk = LidarSimEnv('decide_race_optimal', seed=42, sensor_spec={'sensor_profile': 'reallife_express'})
    tr = env_chk.track
    # 1. Start o tren-phai (tren dao I_02), quay mui di Tay (yaw ~ pi), co duong vang preferred_route
    assert tr.start_pose[0] > 4.8 and tr.start_pose[1] > 2.6 and abs(abs(tr.start_pose[2]) - math.pi) < 0.05, tr.start_pose
    assert len(tr.preferred_route) >= 12, len(tr.preferred_route)
    assert len(tr.traffic_lights) == 2, len(tr.traffic_lights)
    g1_faces = sorted(lp['face'] for lp in tr.traffic_lights[0]['lights'])
    assert g1_faces == ['east', 'south', 'west'], ('Khung den 1 phai co 3 mat (east/south/west)!', g1_faces)

    # 2. Chay tron vong tren Express & Formex (ga 0.85 & MAX 1.00): 0 va cham, 0 vuot do, khong vao ngo cut, thay mat Nam!
    total_stops = 0
    for prof, v_fast, v_c, v_a, v_cr in (
        ('reallife_express', 0.85, 0.42, 0.36, 0.38),
        ('reallife_express', 1.00, 0.45, 0.38, 0.45),
        ('reallife_formex', 0.85, 0.42, 0.36, 0.38),
        ('reallife_formex', 1.00, 0.45, 0.38, 0.45),
    ):
        env = LidarSimEnv('decide_race_optimal', seed=42, max_steps=1100, sensor_spec={'sensor_profile': prof})
        obs = env.reset('decide_race_optimal', seed=42)
        nav = DecideLidarCamNavigator(
            sense_params={'junction_bias': 0.0, 'use_cam_deadend': 1.0, 'v_cruise': v_cr},
            tl_params={'use_cam_primary': 1.0, 'use_cam_low_obs': 1.0, 'v_cam_fast': v_fast,
                       'v_cam_corner': v_c, 'v_cam_avoid': v_a},
        )
        saw_g1_south = False
        saw_g2_west = False
        entered_deadend = False
        for _ in range(1100):
            for d in obs.get('tl_dets', []):
                if d.get('gantry_id') == 1 and d.get('face') == 'south':
                    saw_g1_south = True
                if d.get('gantry_id') == 2 and d.get('face') == 'west':
                    saw_g2_west = True
            out = nav.step(
                obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                tl_dets=obs['tl_dets'], cam_deadend=obs['cam_deadend'],
                cam_wall_rays=obs['cam_wall_rays'], cam_wall_angles=obs['cam_wall_angles'],
                cam_low_obs=obs['cam_low_obs'],
            )
            obs, _r, done, info = env.step((out['steer'], out['throttle']))
            if env.y < 0.725 and env.x > 2.75:
                entered_deadend = True
            if done:
                break
        assert info['loop_completed'], (prof, v_fast, info)
        assert info['collision_count'] == 0, (prof, v_fast, info)
        assert info['red_violation_count'] == 0, (prof, v_fast, info)
        assert saw_g1_south and saw_g2_west, (prof, v_fast, saw_g1_south, saw_g2_west)
        assert not entered_deadend, (prof, v_fast)
        total_stops += int(nav.tl_gate.stop_count)
    assert total_stops >= 2, ('Phai co it nhat 2 lan dung den do tren 4 cau hinh!', total_stops)
    print('[OK] test_race_optimal_route_and_three_face_gantry (4/4 Express+Formex @ 0.85 & MAX1.00 | 0 col, 0 red_viol, %d red stops)' % total_stops)


def main():
    test_scenarios_and_raycaster()
    test_closed_loop_and_odom_accuracy()
    test_checkpoint_crossing_between_scans()
    test_junction_memory_revisit_from_another_direction()
    test_anchor_backtrack_and_virtual_wall()
    test_proactive_deadend_lookahead_and_early_turn()
    test_three_way_fake_turns_and_multilevel_dfs()
    test_reallife_weak_formex_lidar_hybrid_v3()
    test_decide_lidar_weave_and_traffic_light_camera()
    test_camera_deadend_threshold_and_fusion()
    test_camera_primary_fast_with_lidar_avoidance()
    test_camera_low_obstacle_detection_and_avoidance()
    test_race_optimal_route_and_three_face_gantry()
    test_a2_left_deadend_reroute()
    test_real_dataset_calibration()
    test_web_ui_http_api()
    print('\n=== TAT CA 16/16 TEST BUOC 2 & BAI 3 DECIDE (RACE OPTIMAL + 3-FACE TL + CAM PRIMARY + LOW-OBS) PASS 100%! ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
