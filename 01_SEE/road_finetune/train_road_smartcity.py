# -*- coding: utf-8 -*-
"""Buoc 3 (PA2): Fine-tune / Train `LaneRoadOnly-Fast` (53K params) cho mat duong Smart City
va xuat ONNX opset=11 (ir_version<=6) tuong thich tuyet doi TensorRT 7.1.3 tren Jetson Nano!

Dac diem noi bat:
  - Giu NGUYEN 100% kien truc `LaneRoadOnly-Fast` (Input BGR 0..255 (1,3,128,256) -> Output Ch0 (1,1,64,128)),
    nen chep thang file `.onnx` vao `JetsonRacer_SS2_SEE_SENSE_DECIDE/models/lane_road_only_fast.onnx` la chay!
  - Tron data Smart City (oversample 3x) + Speed Track (giu sac net bien duong).
  - Hard-Negative Weighted BCE + Dice Loss: phat nang x2.5 khi model to xanh nham vao:
      * vien CAM/DO (outer border + 3 dao xanh),
      * vung TRANG SANG ngoai duong (khuyet chu L / tuong trang),
      * dao XANH LA dam!
  - Augmentation manh ve do sang/tuong phan/bao hoa de xoa khoang cach mau SpeedTrack <-> SmartCity.

Cach chay (Google Colab GPU hoac PC):
  python train_road_smartcity.py --sc-data dataset_sc_road --st-data Speed_Track/data/data/lane_option_b --epochs 60
"""

from __future__ import print_function

import argparse
import glob
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROI_TOP = 0.34
IN_W, IN_H = 256, 128
SEG_W, SEG_H = 128, 64


# =============================================================================
# KIEN TRUC CHUAN BIT-EXACT `LaneRoadOnly-Fast` (53K params, TRT 7.1.3 safe)
# =============================================================================

class InputPrep(nn.Module):
    def __init__(self, use_coord=True):
        super(InputPrep, self).__init__()
        self.use_coord = use_coord
        if use_coord:
            ys = np.linspace(-1.0, 1.0, IN_H, dtype=np.float32)
            xs = np.linspace(-1.0, 1.0, IN_W, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            grid = np.stack([gx, gy], axis=0)[None, :, :, :]
            self.register_buffer('coord', torch.from_numpy(grid))

    def forward(self, x):
        xn = x * (1.0 / 255.0)
        if not self.use_coord:
            return xn
        if torch.onnx.is_in_onnx_export():
            return torch.cat([xn, self.coord], dim=1)
        b = xn.shape[0]
        return torch.cat([xn, self.coord.expand(b, -1, -1, -1)], dim=1)


class ConvBNReLU(nn.Module):
    def __init__(self, ci, co, k=3, s=1, p=1, groups=1):
        super(ConvBNReLU, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ci, co, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DWBlock(nn.Module):
    def __init__(self, ci, co, s=1):
        super(DWBlock, self).__init__()
        self.net = nn.Sequential(
            ConvBNReLU(ci, ci, k=3, s=s, p=1, groups=ci),
            ConvBNReLU(ci, co, k=1, s=1, p=0),
            ConvBNReLU(co, co, k=3, s=1, p=1, groups=co),
            ConvBNReLU(co, co, k=1, s=1, p=0),
        )

    def forward(self, x):
        return self.net(x)


class LaneRoadOnlyFast(nn.Module):
    """Ban 1-kenh road-only cua LaneTinyDWUNet(base=16): (B,3,128,256) BGR 0..255 -> (B,1,64,128)."""

    def __init__(self, base=16, use_coord=True):
        super(LaneRoadOnlyFast, self).__init__()
        in_c = 5 if use_coord else 3
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.prep = InputPrep(use_coord=use_coord)
        self.stem = nn.Sequential(
            ConvBNReLU(in_c, c1, k=3, s=2, p=1),
            DWBlock(c1, c1, s=1),
        )
        self.enc2 = DWBlock(c1, c2, s=2)
        self.enc3 = DWBlock(c2, c3, s=2)
        self.enc4 = DWBlock(c3, c4, s=2)
        self.dec3 = DWBlock(c4 + c3, c3, s=1)
        self.dec2 = DWBlock(c3 + c2, c2, s=1)
        self.dec1 = DWBlock(c2 + c1, c1, s=1)
        self.seg_head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        x = self.prep(x)
        e1 = self.stem(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        u3 = F.interpolate(e4, scale_factor=2.0, mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, scale_factor=2.0, mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, scale_factor=2.0, mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.seg_head(d1)


# =============================================================================
# DATASET + HARD-NEGATIVE WEIGHT MAP + AUGMENTATION
# =============================================================================

def collect_pairs(data_dir):
    if not data_dir or not os.path.isdir(os.path.join(data_dir, 'images')):
        return []
    pairs = []
    for ip in sorted(glob.glob(os.path.join(data_dir, 'images', '*.jpg'))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(data_dir, 'masks', 'road', stem + '.png')
        if not os.path.isfile(mp):
            mp = os.path.join(data_dir, 'masks', 'road', stem + '.jpg')
        if os.path.isfile(mp):
            pairs.append((ip, mp))
    return pairs


def split_contiguous(pairs, val_frac=0.20, gap=3):
    """Chia theo khoi lien tiep + buffer gap chong ro ri frame ke can."""
    n = len(pairs)
    if n < 10:
        cut = max(1, int(round(n * (1.0 - val_frac))))
        return pairs[:cut], pairs[cut:]
    val_n = max(2, int(round(n * val_frac)))
    # Dat val o 20% cuoi cung + bo gap frame o ranh gioi
    train_end = max(1, n - val_n - gap)
    val_start = min(n - 1, n - val_n)
    return pairs[:train_end], pairs[val_start:]


class SmartCityRoadDataset(Dataset):
    def __init__(self, items, augment=True, roi_top=ROI_TOP):
        """items: list of (img_path, mask_path, domain_tag)"""
        self.items = list(items)
        self.augment = bool(augment)
        self.roi_top = float(roi_top)

    def __len__(self):
        return len(self.items)

    def _augment_pair(self, roi_bgr, mask):
        # 1. Lat ngang 50% (mat duong doi xung trai-phai!)
        if random.random() < 0.5:
            roi_bgr = cv2.flip(roi_bgr, 1)
            mask = cv2.flip(mask, 1)

        # 2. Xoay nhe (+-7 deg) + dich ngang (+-10%) + scale (0.90..1.10)
        if random.random() < 0.75:
            h, w = roi_bgr.shape[:2]
            ang = random.uniform(-7.0, 7.0)
            sc = random.uniform(0.90, 1.10)
            tx = random.uniform(-0.10, 0.10) * w
            ty = random.uniform(-0.05, 0.05) * h
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            roi_bgr = cv2.warpAffine(roi_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # 3. Bien doi do sang / tuong phan / bao hoa (xoa chenh lech mau SpeedTrack <-> SmartCity!)
        f = roi_bgr.astype(np.float32)
        alpha = random.uniform(0.72, 1.32)
        beta = random.uniform(-28.0, 28.0)
        f = np.clip(f * alpha + beta, 0.0, 255.0)
        # Jitter nhe tung kenh BGR (mo phong camera/anh sang phong khac nhau)
        if random.random() < 0.6:
            gains = np.array([random.uniform(0.88, 1.12) for _ in range(3)], dtype=np.float32)
            f = np.clip(f * gains[None, None, :], 0.0, 255.0)
        # Jitter bao hoa (SpeedTrack S=62 <-> SmartCity S=18)
        if random.random() < 0.5:
            gray = f.mean(axis=2, keepdims=True)
            sat_k = random.uniform(0.35, 1.25)
            f = np.clip(gray + (f - gray) * sat_k, 0.0, 255.0)
        return f.astype(np.uint8), mask

    def __getitem__(self, idx):
        ip, mp, _dom = self.items[idx]
        bgr = cv2.imread(ip)
        msk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        h = bgr.shape[0]
        y0 = int(round(h * self.roi_top))
        roi = bgr[y0:, :]
        m_roi = msk[y0:, :]
        roi = cv2.resize(roi, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        m_roi = cv2.resize(m_roi, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            roi, m_roi = self._augment_pair(roi, m_roi)

        m_seg = cv2.resize(m_roi, (SEG_W, SEG_H), interpolation=cv2.INTER_NEAREST)
        target = (m_seg > 127).astype(np.float32)

        # Hard-Negative pixel weight map: phat 2.5x cho vien cam/do & vung trang/xanh ngoai duong!
        roi_s = cv2.resize(roi, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(roi_s, cv2.COLOR_BGR2HSV)
        b = roi_s[:, :, 0].astype(np.int16)
        g = roi_s[:, :, 1].astype(np.int16)
        r = roi_s[:, :, 2].astype(np.int16)
        hard_neg = (target < 0.5) & (
            ((r - g >= 18) & (r - b >= 18) & (r >= 70))       # vien cam/do
            | ((hsv[:, :, 2] >= 150) & (hsv[:, :, 1] <= 65))  # vung trang ngoai duong
            | ((g - r >= 14) & (g - b >= 10))                 # dao xanh la
        )
        weight = np.ones((SEG_H, SEG_W), dtype=np.float32)
        weight[hard_neg] = 2.5

        x_t = torch.from_numpy(np.ascontiguousarray(roi.transpose(2, 0, 1)).astype(np.float32))
        y_t = torch.from_numpy(target[None, :, :])
        w_t = torch.from_numpy(weight[None, :, :])
        return x_t, y_t, w_t


def weighted_bce_dice_loss(logits, target, weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction='mean')
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-5
    dice = 1.0 - (2.0 * inter / union).mean()
    return 0.65 * bce + 0.35 * dice


@torch.no_grad()
def evaluate_iou(model, loader, device):
    model.eval()
    inter_tot, union_tot, fp_hard_tot, hard_tot = 0.0, 0.0, 0.0, 0.0
    for x, y, w in loader:
        x, y, w = x.to(device), y.to(device), w.to(device)
        pred = (model(x) > 0.0).float()
        inter_tot += float((pred * y).sum().item())
        union_tot += float(((pred + y) > 0.5).float().sum().item())
        hn = (w > 1.5) & (y < 0.5)
        if hn.any():
            fp_hard_tot += float((pred[hn] > 0.5).float().sum().item())
            hard_tot += float(hn.float().sum().item())
    iou = inter_tot / max(1.0, union_tot)
    fp_rate = fp_hard_tot / max(1.0, hard_tot)
    return iou, fp_rate


def export_trt71_onnx(model, out_onnx):
    model = model.cpu().eval()
    dummy = torch.zeros((1, 3, IN_H, IN_W), dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)
    kwargs = {
        'input_names': ['input'],
        'output_names': ['seg'],
        'opset_version': 11,
        'do_constant_folding': True,
    }
    try:
        torch.onnx.export(model, dummy, out_onnx, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, out_onnx, **kwargs)

    # Xoa node Identity thua & ha ir_version <= 6 de tuong thich 100% TensorRT 7.1.3 tren Jetson Nano
    try:
        import onnx
        om = onnx.load(out_onnx)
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
        onnx.save(om, out_onnx)
        print('[ONNX] Verified with onnx (ir_version=%d, nodes=%d)' % (om.ir_version, len(om.graph.node)))
    except Exception as exc:
        print('[ONNX] Luu y: chua kiem tra bang goi `onnx` (%s) -> kiem tra bang cv2.dnn' % exc)

    # Kiem tra bit-exact voi cv2.dnn
    rng = np.random.RandomState(0)
    x_np = rng.uniform(0.0, 255.0, (1, 3, IN_H, IN_W)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(x_np)).numpy()
    net = cv2.dnn.readNetFromONNX(out_onnx)
    net.setInput(x_np)
    cv_out = net.forward()
    max_diff = float(np.max(np.abs(pt_out - cv_out)))
    size_kb = os.path.getsize(out_onnx) / 1024.0
    print('[OK] Exported %s (%.1f KB | out=%s | cv2.dnn max_diff=%.2e)' % (
        out_onnx, size_kb, list(cv_out.shape), max_diff))
    assert max_diff < 1e-3, 'Sai lech ONNX qua lon: %s' % max_diff


def main():
    ap = argparse.ArgumentParser(description='Train/Fine-tune LaneRoadOnly-Fast for Smart City')
    ap.add_argument('--sc-data', required=True, help='Thu muc dataset Smart City (co images/ va masks/road/)')
    ap.add_argument('--st-data', default='', help='(Tuy chon) Thu muc Speed Track lane_option_b de tron 25-30%')
    ap.add_argument('--st-max', type=int, default=250, help='Gioi han so anh Speed Track tron vao')
    ap.add_argument('--sc-repeat', type=int, default=3, help='He so nhan mau Smart City trong moi epoch')
    ap.add_argument('--init-pt', default='', help='(Tuy chon) Checkpoint .pt ban dau de fine-tune')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--out-dir', default='runs_road_smartcity')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-onnx', action='store_true', help='Chi luu file .pt (bo qua buoc xuat ONNX)')
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sc_pairs = collect_pairs(args.sc_data)
    if not sc_pairs:
        raise RuntimeError('Khong tim thay cap anh/mask Smart City trong: %s' % args.sc_data)
    sc_tr, sc_va = split_contiguous(sc_pairs, val_frac=0.20, gap=3)

    st_tr, st_va = [], []
    if args.st_data and os.path.isdir(args.st_data):
        st_all = collect_pairs(args.st_data)
        if len(st_all) > args.st_max:
            idxs = np.linspace(0, len(st_all) - 1, args.st_max, dtype=int)
            st_all = [st_all[int(i)] for i in idxs]
        st_tr, st_va = split_contiguous(st_all, val_frac=0.15, gap=3)

    train_items = [(p, m, 'sc') for p, m in sc_tr] * max(1, int(args.sc_repeat))
    train_items += [(p, m, 'st') for p, m in st_tr]
    val_sc_items = [(p, m, 'sc') for p, m in sc_va]
    print('Dataset: SC train=%d (x%d) | SC val=%d | ST train=%d | ST val=%d' % (
        len(sc_tr), args.sc_repeat, len(sc_va), len(st_tr), len(st_va)))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    ds_tr = SmartCityRoadDataset(train_items, augment=True)
    ds_va = SmartCityRoadDataset(val_sc_items, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0)

    model = LaneRoadOnlyFast(base=16, use_coord=True).to(device)
    if args.init_pt and os.path.isfile(args.init_pt):
        sd = torch.load(args.init_pt, map_location=device)
        # Tuong thich ca checkpoint 3-kenh (lay Ch0) lan checkpoint 1-kenh
        if 'seg_head.weight' in sd and sd['seg_head.weight'].shape[0] == 3:
            sd['seg_head.weight'] = sd['seg_head.weight'][0:1]
            if 'seg_head.bias' in sd:
                sd['seg_head.bias'] = sd['seg_head.bias'][0:1]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print('[INIT] Loaded %s (missing=%d, unexpected=%d)' % (args.init_pt, len(missing), len(unexpected)))

    n_params = sum(p.numel() for p in model.parameters())
    print('Model: LaneRoadOnlyFast | params=%d' % n_params)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    os.makedirs(args.out_dir, exist_ok=True)
    best_pt = os.path.join(args.out_dir, 'lane_road_only_fast_smartcity.pt')
    best_iou = -1.0

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for x, y, w in dl_tr:
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad()
            loss = weighted_bce_dice_loss(model(x), y, w)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        val_iou, val_fp = evaluate_iou(model, dl_va, device)
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), best_pt)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print('Epoch %3d/%d | loss=%.4f | SC_val_IoU=%.4f (best=%.4f) | hard_FP=%.2f%% | %.0fs' % (
                ep, args.epochs, tot_loss / max(1, n_b), val_iou, best_iou, val_fp * 100.0, time.time() - t0))

    model.load_state_dict(torch.load(best_pt, map_location='cpu'))
    if not args.skip_onnx:
        out_onnx = os.path.join(args.out_dir, 'lane_road_only_fast.onnx')
        export_trt71_onnx(model, out_onnx)
        print('\n=== HOAN TAT ===')
        print('Copy file ONNX sau vao repo Jetson (de thay the model SpeedTrack cu):')
        print('  %s  -->  JetsonRacer_SS2_SEE_SENSE_DECIDE/models/lane_road_only_fast.onnx' % out_onnx)
    else:
        print('[OK] Da luu checkpoint:', best_pt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
