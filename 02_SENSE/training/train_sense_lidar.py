# -*- coding: utf-8 -*-
"""Buoc 3 — Huan luyen, DAgger Sim2Real, So sanh & Xuat ONNX nhe (< 200 KB) cho Bai 2 - SENSE.

Huan luyen & doi chung 3 kien truc nhe (100% tuong thich OpenCV 4.1.1 cv2.dnn & TensorRT 7.1.3
tren Jetson Nano JetPack 4.5.1, input `(1, 3, 1, 180)`, output `(1, 2)` Tanh):
  1. `mlp_tiny`    (`sense_lidar_mlp_tiny.onnx`,   ~95 KB,  <0.2 ms CPU)
  2. `cnn1d_tiny`  (`sense_lidar_cnn1d_tiny.onnx`, ~190 KB, <0.5 ms CPU)  [Khuyen nghi chinh]
  3. `rescnn_tiny` (`sense_lidar_rescnn_tiny.onnx`,~185 KB, <0.6 ms CPU)  [Residual da ty le]

Cong them Ablation `real_bc_cnn1d` (chi train tren du lieu that `jetracer_04` khong co Sim2Real/DAgger)
de chung minh hieu qua cua Hybrid Real + Domain-Randomized Sim2Real + Interactive DAgger cho Paper!

Cach chay:
    python 02_SENSE/training/train_sense_lidar.py
"""

from __future__ import print_function

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

# Tranh tranh chap luong giua OpenCV TBB va PyTorch OpenMP tren Windows CPU (tang toc ~10x!)
cv2.setNumThreads(1)
torch.set_num_threads(min(4, os.cpu_count() or 4))

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
SENSE_DIR = os.path.dirname(TRAIN_DIR)
WORKSPACE_DIR = os.path.dirname(SENSE_DIR)
DEPLOY_DIR = os.path.join(WORKSPACE_DIR, 'JetsonRacer_SS2_SEE_SENSE_DECIDE')
DEPLOY_SRC = os.path.join(DEPLOY_DIR, 'src')
DEPLOY_MODELS = os.path.join(DEPLOY_DIR, 'models')

for p in (SENSE_DIR, DEPLOY_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim.lidar_sim_env import SCENARIO_NAMES, LidarSimEnv  # noqa: E402
from smart_city.sense import LidarGapNavigator, reconstruct_sparse_scan  # noqa: E402

DEFAULT_DATA_DIR = os.path.join(SENSE_DIR, 'data', 'sense_lidar')
DEFAULT_OUT_DIR = os.path.join(SENSE_DIR, 'models')
CACHE_NPZ = os.path.join(TRAIN_DIR, 'cache_hybrid_dataset.npz')

# =============================================================================
# 1. KIEN TRUC MANG NHE (< 200 KB ONNX, 100% OPENCV 4.1.1 + TRT 7.1.3 SAFE!)
#    Su dung Conv2d kernel (1, k) thay vi Conv1d va 1 dau Tanh duy nhat (0 node Slice/Split!)
# =============================================================================

class TinyMLPLidar(nn.Module):
    """Baseline MLP nhe: AvgPool(1,3) 180->60 -> Flatten(180) -> 96 -> 48 -> 2 (Tanh)."""

    def __init__(self):
        super(TinyMLPLidar, self).__init__()
        self.net = nn.Sequential(
            nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Flatten(),
            nn.Linear(180, 96),
            nn.ReLU(inplace=True),
            nn.Linear(96, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, 2),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class Tiny1DCNNLidar(nn.Module):
    """1D-CNN (viet qua Conv2d 1xk) giu nguyen cau truc goc [-180..+180) trong 12 bin khong gian."""

    def __init__(self):
        super(Tiny1DCNNLidar, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=(1, 7), stride=(1, 2), padding=(0, 3), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 12, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.head(self.features(x))


class _ResBlock1D(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super(_ResBlock1D, self).__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, (1, 5), stride=(1, stride), padding=(0, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, (1, 3), stride=(1, 1), padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, (1, 1), stride=(1, stride), bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.skip = None

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        sc = x if self.skip is None else self.skip(x)
        return self.relu(out + sc)


class Res1DCNNLidar(nn.Module):
    """Residual 1D-CNN nhe (< 195 KB ONNX) bat tot khe hep & khung sat 4 chan 2 cm."""

    def __init__(self):
        super(Res1DCNNLidar, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, (1, 7), stride=(1, 2), padding=(0, 3), bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.block1 = _ResBlock1D(24, 24, stride=2)   # 90 -> 45
        self.block2 = _ResBlock1D(24, 32, stride=2)   # 45 -> 23
        self.conv_last = nn.Sequential(
            nn.Conv2d(32, 40, (1, 3), stride=(1, 2), padding=(0, 1), bias=False),  # 23 -> 12
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(40 * 12, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.conv_last(h)
        return self.head(h)


def build_model(arch):
    if arch == 'mlp_tiny':
        return TinyMLPLidar()
    if arch == 'cnn1d_tiny':
        return Tiny1DCNNLidar()
    if arch == 'rescnn_tiny':
        return Res1DCNNLidar()
    raise ValueError('Unknown arch: %s' % arch)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# 2. TIEN XU LY & DOI XUNG TRAI-PHAI (MIRROR AUGMENTATION CHUAN GOC [-180, +180))
# =============================================================================

_MIRROR_IDX = np.array([0] + list(range(179, 0, -1)), dtype=np.int64)


def mirror_stack_batch(X, Y):
    """Dao guong trai <-> phai mang (N, 3, 180) va (N, 2) [steer, thr_tanh]."""
    Xm = X[:, :, _MIRROR_IDX].copy()
    Ym = Y.copy()
    Ym[:, 0] = -Ym[:, 0]
    return Xm, Ym


def load_real_dataset(data_dir=DEFAULT_DATA_DIR, max_range_m=4.0):
    """Doc 6 phien that `jetracer_04`, tach nghiem ngat Train (80%) / Held-Out Real Val (20%)."""
    dirs = sorted([d for d in glob.glob(os.path.join(data_dir, '*'))
                   if os.path.isdir(d) and os.path.isfile(os.path.join(d, 'scans.npz'))])
    X_tr, Y_tr, W_tr = [], [], []
    X_va, Y_va_raw = [], []

    for d in dirs:
        sname = os.path.basename(d)
        npz = np.load(os.path.join(d, 'scans.npz'), allow_pickle=True)
        r180 = npz['ranges_180'].astype(np.float32)
        v180 = npz['valid_180'].astype(np.uint8)
        cmd = npz['cmd'].astype(np.float32)
        n = len(r180)
        if n < 10:
            continue

        # Tai tao tung scan bang dung ham reconstruct_sparse_scan chay tren Jetson
        recon_norm = np.zeros((n, 180), dtype=np.float32)
        for i in range(n):
            rr, _rm = reconstruct_sparse_scan(r180[i], v180[i], max_range_m=max_range_m)
            recon_norm[i] = np.clip(rr / max_range_m, 0.0, 1.0)

        # Lam muot nhe tay lai ban phim WASD roi rac (alpha=0.45) cho nhan train
        st_smooth = np.zeros(n, dtype=np.float32)
        s_ema = 0.0
        for i in range(n):
            s_ema = 0.45 * float(cmd[i, 0]) + 0.55 * s_ema
            st_smooth[i] = s_ema

        # Tach Val khong ro ri: toan bo phien `obstacles_c1` + 20% cuoi moi phien khac
        is_val_session = ('obstacles_c1' in sname)
        split_i = 0 if is_val_session else int(0.80 * n)

        for i in range(2, n):
            thr = float(cmd[i, 1])
            if thr < 0.08:
                continue  # Bo qua doan dung yen / lui (Safety Shield xu ly rieng)
            stack = np.stack([recon_norm[i], recon_norm[i - 1], recon_norm[i - 2]], axis=0)
            # Quy doi toc do thuc [0.16..0.30] -> tanh [-1..+1]
            tn = float(np.clip((thr - 0.18) / 0.12, 0.0, 1.0)) * 2.0 - 1.0
            if i >= split_i:
                X_va.append(stack)
                Y_va_raw.append([float(np.clip(cmd[i, 0], -0.92, 0.92)), tn])
            else:
                st_t = float(np.clip(st_smooth[i], -0.92, 0.92))
                w = 1.8 if abs(st_t) > 0.25 else 1.0
                X_tr.append(stack)
                Y_tr.append([st_t, tn])
                W_tr.append(w)

    X_tr = np.asarray(X_tr, dtype=np.float32) if X_tr else np.zeros((0, 3, 180), dtype=np.float32)
    Y_tr = np.asarray(Y_tr, dtype=np.float32) if Y_tr else np.zeros((0, 2), dtype=np.float32)
    W_tr = np.asarray(W_tr, dtype=np.float32) if W_tr else np.zeros((0,), dtype=np.float32)
    X_va = np.asarray(X_va, dtype=np.float32) if X_va else np.zeros((0, 3, 180), dtype=np.float32)
    Y_va_raw = np.asarray(Y_va_raw, dtype=np.float32) if Y_va_raw else np.zeros((0, 2), dtype=np.float32)
    return X_tr, Y_tr, W_tr, X_va, Y_va_raw


def collect_sim_expert_dataset(seeds_per_scenario=2, max_steps=1100, use_cache=True):
    """Thu tap du lieu chuyen gia (FTG v2 + Anchor Shield) tren ca 13 map voi Domain Randomization."""
    if use_cache and os.path.isfile(CACHE_NPZ):
        d = np.load(CACHE_NPZ)
        print('[DATA] Nap cache Sim Expert: %d mau tu %s' % (len(d['X']), CACHE_NPZ))
        return d['X'].astype(np.float32), d['Y'].astype(np.float32), d['W'].astype(np.float32)

    X_list, Y_list, W_list = [], [], []
    print('[DATA] Dang thu tap Sim2Real Expert rollouts tren %d kich ban (DR=True)...' % len(SCENARIO_NAMES))
    t0 = time.perf_counter()
    for si, sc in enumerate(SCENARIO_NAMES):
        for k in range(int(seeds_per_scenario)):
            sd = 100 + si * 31 + k * 7
            # 1 luot nominal + 1 luot Domain Randomization de hoc ca chuan lan nhieu manh!
            dr = (k > 0) or (si % 2 == 1)
            jb = 0.8 if sc == 'photo_layout' else 0.0
            env = LidarSimEnv(sc, seed=sd, domain_randomization=dr, max_steps=max_steps)
            nav = LidarGapNavigator({'junction_bias': jb, 'use_anchor_memory': 1.0})
            obs = env.reset(sc, seed=sd)
            v_cr = float(nav.params['v_cruise'])
            v_tn = float(nav.params['v_turn'])
            for _ in range(max_steps):
                out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                               odom=None, odom_valid=False)
                # Chi hoc tu cac buoc lai tien on dinh (`FTG_CRUISE`, `FTG_AVOID`)
                if out['mode'] in ('FTG_CRUISE', 'FTG_AVOID') and len(nav._scan_hist) >= 3:
                    stack = np.stack([nav._scan_hist[-1], nav._scan_hist[-2], nav._scan_hist[-3]], axis=0)
                    st = float(np.clip(out['steer'], -0.92, 0.92))
                    tn = (float(out['throttle']) - v_tn) / max(0.02, v_cr - v_tn)
                    tn_tanh = float(np.clip(tn, 0.0, 1.0)) * 2.0 - 1.0
                    # Tang trong so cho tinh huong vao cua / ne vat can / sat tuong!
                    min_f = float(out['stats'].get('min_front_m', 2.0))
                    w = 1.0
                    if abs(st) > 0.28:
                        w = 2.4
                    if min_f < 0.65:
                        w = max(w, 2.0)
                    X_list.append(stack)
                    Y_list.append([st, tn_tanh])
                    W_list.append(w)
                obs, _r, done, _info = env.step((out['steer'], out['throttle']))
                if done:
                    break

    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    W = np.asarray(W_list, dtype=np.float32)
    np.savez_compressed(CACHE_NPZ, X=X, Y=Y, W=W)
    print('[DATA] Da thu %d mau Sim Expert trong %.1fs -> %s' % (len(X), time.perf_counter() - t0, CACHE_NPZ))
    return X, Y, W


def collect_dagger_rollouts(model, round_idx, scenarios=None, max_steps=650):
    """Interactive DAgger: cho chinh mang neural dang train lai trong Sim (DR=True) va hoi FTG v2 sua sai!"""
    if scenarios is None:
        scenarios = [
            'photo_single_loop', 'cap2_multi', 'cap3_unseen',
            'slalom_narrow', 't_junction_deep_deadend', 'random_maze_unseen',
        ]
    model.eval()
    X_new, Y_new, W_new = [], [], []
    beta = max(0.10, 0.35 - 0.15 * round_idx)  # xac suat dung expert de tranh lech qua xa vong dau

    for si, sc in enumerate(scenarios):
        sd = 500 + round_idx * 97 + si * 19
        env = LidarSimEnv(sc, seed=sd, domain_randomization=True, max_steps=max_steps)
        expert = LidarGapNavigator({'use_anchor_memory': 1.0})
        obs = env.reset(sc, seed=sd)
        v_cr = float(expert.params['v_cruise'])
        v_tn = float(expert.params['v_turn'])

        for step_i in range(max_steps):
            exp_out = expert.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                                  odom=None, odom_valid=False)
            if exp_out['mode'] in ('FTG_CRUISE', 'FTG_AVOID') and len(expert._scan_hist) >= 3:
                stack = np.stack([expert._scan_hist[-1], expert._scan_hist[-2], expert._scan_hist[-3]], axis=0)
                exp_st = float(np.clip(exp_out['steer'], -0.92, 0.92))
                tn = (float(exp_out['throttle']) - v_tn) / max(0.02, v_cr - v_tn)
                exp_th = float(np.clip(tn, 0.0, 1.0)) * 2.0 - 1.0

                with torch.no_grad():
                    inp = torch.from_numpy(stack[None, :, None, :])
                    pred = model(inp).numpy().ravel()
                pred_st = float(np.clip(pred[0], -0.92, 0.92))
                pred_tn = float(np.clip(0.5 * (pred[1] + 1.0), 0.0, 1.0))
                pred_thr = v_tn + (v_cr - v_tn) * pred_tn

                # Luu trang thai & nhan sua sai tu Expert (trong so cao hon neu mang doan lech!)
                err = abs(pred_st - exp_st)
                w = 2.8 if err > 0.18 else (1.8 if abs(exp_st) > 0.25 else 1.2)
                X_new.append(stack)
                Y_new.append([exp_st, exp_th])
                W_new.append(w)

                # Hanh dong thuc thi trong moi truong: chu yeu la chinh student neural network!
                if (step_i % 10) < int(beta * 10):
                    act = (exp_out['steer'], exp_out['throttle'])
                else:
                    act = (pred_st, pred_thr)
            else:
                # Safety / Anchor Shield tu dong xu ly lui & re nhanh
                act = (exp_out['steer'], exp_out['throttle'])

            obs, _r, done, _info = env.step(act)
            if done:
                break

    if not X_new:
        return np.zeros((0, 3, 180), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(X_new, dtype=np.float32), np.asarray(Y_new, dtype=np.float32), np.asarray(W_new, dtype=np.float32)


# =============================================================================
# 3. HUAN LUYEN PYTORCH + XUAT ONNX OPSET 11 (IR <= 6, NO IDENTITY) + VERIFY CV2
# =============================================================================

def train_epochs(model, X, Y, W, epochs=26, batch_size=256, lr=1.8e-3, augment=True, seed=42):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    # Nhan doi bang dao guong trai <-> phai
    Xm, Ym = mirror_stack_batch(X, Y)
    X_all = torch.from_numpy(np.concatenate([X, Xm], axis=0)[:, :, None, :].copy())  # (2N, 3, 1, 180)
    Y_all = torch.from_numpy(np.concatenate([Y, Ym], axis=0).copy())
    W_all = torch.from_numpy(np.concatenate([W, W], axis=0).copy())
    n_samples = int(X_all.shape[0])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    huber = nn.SmoothL1Loss(reduction='none', beta=0.08)

    model.train()
    last_loss = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        for s0 in range(0, n_samples, batch_size):
            idx = perm[s0:s0 + batch_size]
            bx = X_all[idx]
            by = Y_all[idx]
            bw = W_all[idx]
            if augment:
                bx = torch.clamp(bx + torch.randn_like(bx) * 0.0045, 0.0, 1.0)
                if rng.rand() < 0.35:
                    sh = int(rng.choice([-1, 1]))
                    bx = torch.roll(bx, shifts=sh, dims=3)
                    by = by.clone()
                    by[:, 0] = torch.clamp(by[:, 0] - sh * 0.035, -0.95, 0.95)
            opt.zero_grad()
            pred = model(bx)
            loss_st = huber(pred[:, 0], by[:, 0])
            loss_th = huber(pred[:, 1], by[:, 1])
            loss = ((loss_st + 0.35 * loss_th) * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
        last_loss = ep_loss / max(1, n_samples)
    return last_loss


def export_jetson_onnx(model, out_path):
    """Xuat ONNX opset 11, ir_version <= 6, xoa Identity, kiem chung khop tuyet doi voi cv2.dnn!"""
    import onnx

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    model_cpu = model.to('cpu').eval()
    dummy = torch.zeros((1, 3, 1, 180), dtype=torch.float32)

    kwargs = {
        'input_names': ['input'],
        'output_names': ['output'],
        'opset_version': 11,
        'do_constant_folding': True,
    }
    try:
        torch.onnx.export(model_cpu, dummy, out_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, out_path, **kwargs)

    om = onnx.load(out_path)
    id_map = {}
    new_nodes = []
    for n in om.graph.node:
        if n.op_type == 'Identity':
            src = n.input[0]
            while src in id_map:
                src = id_map[src]
            id_map[n.output[0]] = src
        else:
            for i, inp in enumerate(n.input):
                if inp in id_map:
                    n.input[i] = id_map[inp]
            new_nodes.append(n)
    if id_map:
        del om.graph.node[:]
        om.graph.node.extend(new_nodes)
        for out in om.graph.output:
            if out.name in id_map:
                out.name = id_map[out.name]
    if om.ir_version > 6:
        om.ir_version = 6
    onnx.checker.check_model(om)
    onnx.save(om, out_path)

    # Kiem tra chay that bang OpenCV cv2.dnn & so sanh sai so so voi PyTorch!
    net = cv2.dnn.readNetFromONNX(out_path)
    test_x = np.random.RandomState(7).uniform(0.05, 1.0, size=(1, 3, 1, 180)).astype(np.float32)
    net.setInput(test_x)
    out_cv = net.forward().ravel()
    with torch.no_grad():
        out_pt = model_cpu(torch.from_numpy(test_x)).numpy().ravel()
    max_diff = float(np.max(np.abs(out_cv - out_pt)))
    assert max_diff < 1e-4, 'ONNX vs PyTorch lech qua lon: %.2e' % max_diff

    # Do toc do suy luan CPU thuan
    t0 = time.perf_counter()
    for _ in range(200):
        net.setInput(test_x)
        net.forward()
    cv_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    size_kb = os.path.getsize(out_path) / 1024.0
    return round(size_kb, 1), round(cv_ms, 3), max_diff


# =============================================================================
# 4. DANH GIA DONG BO TREN DATA THAT (HELD-OUT) + 13 KICH BAN CLOSED-LOOP (CV2.DNN!)
# =============================================================================

def eval_on_real_val(onnx_path, X_va, Y_va_raw):
    """Danh gia tren tap Val thuc te `jetracer_04` (chua tung thay khi train)."""
    if len(X_va) == 0:
        return {'real_steer_mae': 0.0, 'real_sign_acc_pct': 0.0, 'real_jitter': 0.0}
    preds = []
    if onnx_path:
        net = cv2.dnn.readNetFromONNX(onnx_path)
        for i in range(len(X_va)):
            net.setInput(X_va[i:i + 1, :, None, :])
            preds.append(float(net.forward().ravel()[0]))
    else:
        nav = LidarGapNavigator()
        for i in range(len(X_va)):
            r180 = X_va[i, 0] * 4.0
            v180 = np.ones(180, dtype=np.uint8)
            o = nav.step(r180, v180, 0.128, i * 0.128, odom=None, odom_valid=False)
            preds.append(float(o['steer']))
    preds = np.asarray(preds, dtype=np.float32)
    gt = Y_va_raw[:, 0]
    mae = float(np.mean(np.abs(preds - gt)))
    turning = np.abs(gt) > 0.25
    sign_acc = float(100.0 * np.mean(np.sign(preds[turning]) == np.sign(gt[turning]))) if np.any(turning) else 100.0
    jitter = float(np.mean(np.abs(np.diff(preds)))) if len(preds) > 1 else 0.0
    return {
        'real_steer_mae': round(mae, 3),
        'real_sign_acc_pct': round(sign_acc, 1),
        'real_jitter': round(jitter, 3),
    }


def eval_closed_loop(onnx_path, scenarios=None, seeds=(42,), domain_rand=False, max_steps=1450):
    """Chay thu closed-loop bang chinh `LidarGapNavigator` + ONNX `cv2.dnn` (Odom=NO)."""
    if scenarios is None:
        scenarios = list(SCENARIO_NAMES)
    loops, zero_cols, min_cls, lap_ts, infers = [], [], [], [], []
    per_sc = []
    for sc in scenarios:
        sc_lp, sc_zc, sc_cl, sc_t = [], [], [], []
        for sd in seeds:
            jb = 0.8 if sc == 'photo_layout' else 0.0
            env = LidarSimEnv(sc, seed=sd, domain_randomization=domain_rand, max_steps=max_steps)
            nav = LidarGapNavigator({'junction_bias': jb, 'use_anchor_memory': 1.0})
            if onnx_path:
                ok = nav.load_onnx_policy(onnx_path)
                assert ok, 'Khong load duoc ONNX: %s' % onnx_path
            obs = env.reset(sc, seed=sd)
            t_inf = 0.0
            n_st = 0
            for _ in range(max_steps):
                t0 = time.perf_counter()
                out = nav.step(obs['ranges_180'], obs['valid_180'], env.dt, obs['sim_t'],
                               odom=None, odom_valid=False)
                t_inf += (time.perf_counter() - t0) * 1000.0
                n_st += 1
                obs, _r, done, info = env.step((out['steer'], out['throttle']))
                if done:
                    break
            sc_lp.append(1.0 if info['loop_completed'] else 0.0)
            sc_zc.append(1.0 if info['collision_count'] == 0 else 0.0)
            sc_cl.append(float(info['min_clearance_m']))
            sc_t.append(float(info['sim_t']))
            infers.append(t_inf / max(1, n_st))
        loops.extend(sc_lp)
        zero_cols.extend(sc_zc)
        min_cls.extend(sc_cl)
        lap_ts.extend(sc_t)
        per_sc.append({
            'scenario': sc,
            'loop_pct': round(100.0 * float(np.mean(sc_lp)), 1),
            'zero_col_pct': round(100.0 * float(np.mean(sc_zc)), 1),
            'min_cl_m': round(float(np.mean(sc_cl)), 3),
            'lap_t_s': round(float(np.mean(sc_t)), 1),
        })
    return {
        'loop_rate_pct': round(100.0 * float(np.mean(loops)), 1),
        'zero_col_pct': round(100.0 * float(np.mean(zero_cols)), 1),
        'avg_min_cl_m': round(float(np.mean(min_cls)), 3),
        'avg_lap_t_s': round(float(np.mean(lap_ts)), 1),
        'avg_step_ms': round(float(np.mean(infers)), 2),
        'per_scenario': per_sc,
    }


def main():
    ap = argparse.ArgumentParser(description='Train & Benchmark Lightweight LiDAR ONNX Models (Bai 2 - SENSE)')
    ap.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    ap.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    ap.add_argument('--epochs', type=int, default=28)
    ap.add_argument('--dagger-rounds', type=int, default=2)
    ap.add_argument('--dagger-epochs', type=int, default=12)
    ap.add_argument('--no-cache', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(DEPLOY_MODELS, exist_ok=True)

    # 1. Nap du lieu that (jetracer_04) + Sim2Real Expert (13 kich ban, DR=True)
    X_real_tr, Y_real_tr, W_real_tr, X_real_va, Y_real_va = load_real_dataset(args.data_dir)
    print('[DATA] Real jetracer_04: train=%d frames | held-out val=%d frames' % (len(X_real_tr), len(X_real_va)))

    X_sim, Y_sim, W_sim = collect_sim_expert_dataset(seeds_per_scenario=2, use_cache=(not args.no_cache))

    # Ghep Hybrid dataset (can bang Real jetracer_04 voi trong so 1.4x + Sim2Real Expert 13 map)
    X_hyb = np.concatenate([X_sim, X_real_tr], axis=0)
    Y_hyb = np.concatenate([Y_sim, Y_real_tr], axis=0)
    W_hyb = np.concatenate([W_sim, W_real_tr * 1.4], axis=0)
    print('[DATA] Hybrid pool (truoc dao guong 2x): %d mau (Sim=%d + Real=%d)' % (
        len(X_hyb), len(X_sim), len(X_real_tr)))

    summary = {
        'dataset': {
            'real_train_frames': int(len(X_real_tr)),
            'real_val_frames': int(len(X_real_va)),
            'sim_expert_frames': int(len(X_sim)),
        },
        'models': [],
    }

    # 2. Danh gia Baseline FTG v2 truoc de lam moc so sanh
    print('\n=== [0/4] BENCHMARK BASELINE: FTG v2 + Anchor Shield ===')
    ftg_real = eval_on_real_val('', X_real_va, Y_real_va)
    ftg_sim = eval_closed_loop('', scenarios=SCENARIO_NAMES, seeds=(42,), domain_rand=False)
    ftg_dr = eval_closed_loop('', scenarios=['photo_single_loop', 'cap2_multi', 'cap3_unseen', 'slalom_narrow', 'random_maze_unseen'],
                              seeds=(101, 202), domain_rand=True)
    summary['models'].append({
        'name': 'FTG_v2_Baseline',
        'arch': 'analytical',
        'params': 0, 'size_kb': 0.0, 'cv2_ms': 0.0,
        'real_val': ftg_real, 'sim_13': ftg_sim, 'dr_unseen': ftg_dr,
    })
    print('  FTG_v2_Baseline  | 13-Map Loop=%5.1f%% ZeroCol=%5.1f%% | DR-Unseen=%5.1f%% | RealSign=%5.1f%%' % (
        ftg_sim['loop_rate_pct'], ftg_sim['zero_col_pct'], ftg_dr['loop_rate_pct'], ftg_real['real_sign_acc_pct']))

    # 3. Ablation: Real-Only BC (chi train tren data that jetracer_04)
    print('\n=== [1/4] ABLATION: Real-Only BC (Tiny1DCNN chi train tren jetracer_04) ===')
    m_bc = build_model('cnn1d_tiny')
    loss_bc = train_epochs(m_bc, X_real_tr, Y_real_tr, W_real_tr, epochs=args.epochs, lr=1.5e-3, seed=42)
    bc_onnx = os.path.join(args.out_dir, 'ablation_real_bc_cnn1d.onnx')
    sz_kb, cv_ms, diff = export_jetson_onnx(m_bc, bc_onnx)
    bc_real = eval_on_real_val(bc_onnx, X_real_va, Y_real_va)
    bc_sim = eval_closed_loop(bc_onnx, scenarios=SCENARIO_NAMES, seeds=(42,), domain_rand=False)
    bc_dr = eval_closed_loop(bc_onnx, scenarios=['photo_single_loop', 'cap2_multi', 'cap3_unseen', 'slalom_narrow', 'random_maze_unseen'],
                             seeds=(101, 202), domain_rand=True)
    summary['models'].append({
        'name': 'RealBC_Tiny1DCNN',
        'arch': 'cnn1d_tiny', 'train_mode': 'real_only_bc',
        'params': count_params(m_bc), 'size_kb': sz_kb, 'cv2_ms': cv_ms, 'onnx_diff': diff,
        'train_loss': round(loss_bc, 4), 'real_val': bc_real, 'sim_13': bc_sim, 'dr_unseen': bc_dr,
    })
    print('  RealBC_Tiny1DCNN | %5.1f KB | %5.2f ms | 13-Map Loop=%5.1f%% ZeroCol=%5.1f%% | DR=%5.1f%% | RealSign=%5.1f%%' % (
        sz_kb, cv_ms, bc_sim['loop_rate_pct'], bc_sim['zero_col_pct'], bc_dr['loop_rate_pct'], bc_real['real_sign_acc_pct']))

    # 4. Huan luyen & DAgger cho 3 kien truc chinh -> Xuat thang vao models/sense_lidar_*.onnx!
    specs = [
        ('mlp_tiny', 'TinyMLP_DAgger', 'sense_lidar_mlp_tiny.onnx'),
        ('cnn1d_tiny', 'Tiny1DCNN_DAgger', 'sense_lidar_cnn1d_tiny.onnx'),
        ('rescnn_tiny', 'Res1DCNN_DAgger', 'sense_lidar_rescnn_tiny.onnx'),
    ]
    for idx_m, (arch, disp_name, fname) in enumerate(specs, start=2):
        print('\n=== [%d/4] TRAIN + DAGGER: %s (%s) ===' % (idx_m, disp_name, fname))
        t_tr = time.perf_counter()
        model = build_model(arch)
        n_par = count_params(model)

        # Vong 0: Huan luyen tren Hybrid (Sim Expert + Real jetracer_04)
        X_cur, Y_cur, W_cur = X_hyb.copy(), Y_hyb.copy(), W_hyb.copy()
        loss0 = train_epochs(model, X_cur, Y_cur, W_cur, epochs=args.epochs, lr=1.8e-3, seed=42 + idx_m)
        print('  Round 0 (Hybrid %d samples, %d params): loss=%.4f' % (len(X_cur), n_par, loss0))

        # Vong 1..K: Interactive DAgger trong Sim (DR=True)
        for r in range(int(args.dagger_rounds)):
            Xd, Yd, Wd = collect_dagger_rollouts(model, round_idx=r)
            if len(Xd) > 0:
                X_cur = np.concatenate([X_cur, Xd], axis=0)
                Y_cur = np.concatenate([Y_cur, Yd], axis=0)
                W_cur = np.concatenate([W_cur, Wd], axis=0)
            loss_r = train_epochs(model, X_cur, Y_cur, W_cur, epochs=args.dagger_epochs,
                                  lr=9e-4 / (r + 1), seed=100 + idx_m * 10 + r)
            print('  DAgger Round %d (+%d on-policy samples -> %d): loss=%.4f' % (
                r + 1, len(Xd), len(X_cur), loss_r))

        train_s = time.perf_counter() - t_tr
        out_onnx = os.path.join(args.out_dir, fname)
        sz_kb, cv_ms, diff = export_jetson_onnx(model, out_onnx)
        # Copy thang sang repo deploy Jetson (de Tab 2 `Bo lai:` tu dong nhan!)
        deploy_path = os.path.join(DEPLOY_MODELS, fname)
        shutil.copy2(out_onnx, deploy_path)

        m_real = eval_on_real_val(out_onnx, X_real_va, Y_real_va)
        m_sim = eval_closed_loop(out_onnx, scenarios=SCENARIO_NAMES, seeds=(42,), domain_rand=False)
        m_dr = eval_closed_loop(
            out_onnx,
            scenarios=['photo_single_loop', 'cap2_multi', 'cap3_unseen', 'slalom_narrow', 'random_maze_unseen'],
            seeds=(101, 202), domain_rand=True,
        )
        summary['models'].append({
            'name': disp_name, 'arch': arch, 'onnx_file': fname, 'train_mode': 'hybrid_dagger',
            'params': n_par, 'size_kb': sz_kb, 'cv2_ms': cv_ms, 'onnx_diff': diff,
            'train_time_s': round(train_s, 1),
            'real_val': m_real, 'sim_13': m_sim, 'dr_unseen': m_dr,
        })
        print('  --> %s | %5.1f KB | cv2=%.2fms | 13-Map Loop=%5.1f%% ZeroCol=%5.1f%% MinCl=%.3fm | DR-Unseen=%5.1f%% | RealSign=%5.1f%%' % (
            disp_name, sz_kb, cv_ms, m_sim['loop_rate_pct'], m_sim['zero_col_pct'],
            m_sim['avg_min_cl_m'], m_dr['loop_rate_pct'], m_real['real_sign_acc_pct']))

    # 5. In bang tong ket & luu JSON cho Technical Paper
    out_json = os.path.join(args.out_dir, 'benchmark_sense_models.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 106)
    print('  BANG SO SANH CAC MO HINH BAI 2 - SENSE (THUAN LIDAR 2D | ONNX OPSET 11 | Odom=NO)')
    print('=' * 106)
    print('%-20s %7s %7s %7s | %7s %7s %7s | %8s | %7s %7s' % (
        'Model', 'Params', 'SizeKB', 'cv2_ms', '13Map%', '0Col%', 'MinCl', 'DR-Uns%', 'RealMAE', 'Sign%'))
    print('-' * 106)
    for m in summary['models']:
        print('%-20s %7d %6.1fK %6.2fms | %6.1f%% %6.1f%% %6.3fm | %7.1f%% | %7.3f %6.1f%%' % (
            m['name'], m['params'], m['size_kb'], m['cv2_ms'],
            m['sim_13']['loop_rate_pct'], m['sim_13']['zero_col_pct'], m['sim_13']['avg_min_cl_m'],
            m['dr_unseen']['loop_rate_pct'],
            m['real_val']['real_steer_mae'], m['real_val']['real_sign_acc_pct']))
    print('=' * 106)
    print('Da luu bang benchmark -> %s' % out_json)
    print('Da copy 3 file ONNX vao repo Jetson -> %s' % DEPLOY_MODELS)


if __name__ == '__main__':
    main()
