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
        nav = LidarGapNavigator({'use_anchor_memory': 1.0})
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
    finally:
        srv.shutdown()
        srv.server_close()
        engine.stop()
    print('[OK] test_web_ui_http_api (GET /, /api/init, /api/state, POST auto/manual/replay)')


def main():
    test_scenarios_and_raycaster()
    test_closed_loop_and_odom_accuracy()
    test_checkpoint_crossing_between_scans()
    test_junction_memory_revisit_from_another_direction()
    test_anchor_backtrack_and_virtual_wall()
    test_a2_left_deadend_reroute()
    test_real_dataset_calibration()
    test_web_ui_http_api()
    print('\n=== TAT CA 8/8 TEST BUOC 2 (BAN DO NGA BA + CHECKPOINT BACKTRACK + WEB UI) PASS 100%! ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
