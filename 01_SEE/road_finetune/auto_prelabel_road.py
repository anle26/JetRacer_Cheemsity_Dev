# -*- coding: utf-8 -*-
"""Buoc 1 (PA2): Tu dong sinh pre-label mat duong Smart City bang Model SpeedTrack + Road Barrier Guard.

Dung model hien tai (`lane_road_only_fast.onnx`) + `ShadingCorrector` + `SmartCityRoadGuard`
de tao san mask nhi phan (`masks/road/*.png`, 0=nen, 255=duong) cho anh chup tu sa ban B.
Sau do mo `review_road_masks.py` de duyet/sua nhanh bang co ve tren trinh duyet (~5 phut).

Cach chay (PowerShell):
  python 01_SEE/road_finetune/auto_prelabel_road.py --input <thu_muc_anh_sabanB> --out 01_SEE/road_finetune/dataset_sc_road
  # Co the them --include-existing 120 de tron them 120 anh co san tu 01_SEE/data/raw
  # Them --pack-zip de dong goi san file .zip upload Google Colab!
"""

from __future__ import print_function

import argparse
import glob
import json
import os
import sys
import zipfile

import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
SC_REPO = os.path.join(WORKSPACE_ROOT, 'JetsonRacer_SS2_SEE_SENSE_DECIDE')
if os.path.join(SC_REPO, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(SC_REPO, 'src'))

from smart_city.config import load_config  # noqa: E402
from smart_city.lane_model import LaneRoadModel, PROC_H, PROC_W  # noqa: E402
from smart_city.shading import ShadingCorrector  # noqa: E402


def collect_images(input_dirs):
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    paths = []
    for d in input_dirs:
        if not d:
            continue
        if os.path.isfile(d):
            paths.append(os.path.abspath(d))
            continue
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                low = fn.lower()
                # Neu lay tu data/smart_city_snaps thi bo qua clean_*.jpg (chi lay raw_*.jpg!)
                if low.startswith('clean_'):
                    continue
                if low.endswith(exts):
                    paths.append(os.path.join(root, fn))
    return sorted(set(paths))


def sample_existing_sc_raw(n_samples):
    raw_root = os.path.join(WORKSPACE_ROOT, '01_SEE', 'data', 'raw', 'data', 'driving')
    if n_samples <= 0 or not os.path.isdir(raw_root):
        return []
    all_imgs = collect_images([raw_root])
    if len(all_imgs) <= n_samples:
        return all_imgs
    idxs = np.linspace(0, len(all_imgs) - 1, n_samples, dtype=int)
    return [all_imgs[int(i)] for i in idxs]


def pack_colab_zip(sc_out_dir, st_data_dir, st_max_samples, zip_path):
    """Dong goi 1 file zip nhe (Smart City + 250 anh Speed Track) de upload 1 lan len Colab."""
    sc_imgs = sorted(glob.glob(os.path.join(sc_out_dir, 'images', '*.jpg')))
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for ip in sc_imgs:
            stem = os.path.splitext(os.path.basename(ip))[0]
            mp = os.path.join(sc_out_dir, 'masks', 'road', stem + '.png')
            if os.path.isfile(mp):
                zf.write(ip, 'sc_road/images/' + os.path.basename(ip))
                zf.write(mp, 'sc_road/masks/road/' + stem + '.png')

        st_count = 0
        if st_data_dir and os.path.isdir(os.path.join(st_data_dir, 'images')):
            st_imgs = sorted(glob.glob(os.path.join(st_data_dir, 'images', '*.jpg')))
            if len(st_imgs) > st_max_samples:
                idxs = np.linspace(0, len(st_imgs) - 1, st_max_samples, dtype=int)
                st_imgs = [st_imgs[int(i)] for i in idxs]
            for ip in st_imgs:
                stem = os.path.splitext(os.path.basename(ip))[0]
                mp = os.path.join(st_data_dir, 'masks', 'road', stem + '.png')
                if not os.path.isfile(mp):
                    mp = os.path.join(st_data_dir, 'masks', 'road', stem + '.jpg')
                if os.path.isfile(mp):
                    zf.write(ip, 'st_road/images/' + os.path.basename(ip))
                    zf.write(mp, 'st_road/masks/road/' + os.path.basename(mp))
                    st_count += 1
    mb = os.path.getsize(zip_path) / (1024.0 * 1024.0)
    print('[ZIP] Da dong goi: %s (%.1f MB | SC=%d anh, ST=%d anh)' % (zip_path, mb, len(sc_imgs), st_count))


def main():
    ap = argparse.ArgumentParser(description='Auto pre-label Smart City road masks using SpeedTrack model + RoadGuard')
    ap.add_argument('--input', nargs='*', default=[], help='Thu muc anh chup tu sa ban B (vd data/smart_city_snaps)')
    ap.add_argument('--include-existing', type=int, default=0,
                    help='Lay them N anh tu 01_SEE/data/raw/data/driving (vd 120)')
    ap.add_argument('--out', default=os.path.join(THIS_DIR, 'dataset_sc_road'),
                    help='Thu muc luu dataset Smart City road')
    ap.add_argument('--roi-top', type=float, default=0.34)
    ap.add_argument('--no-shading', action='store_true',
                    help='Bo qua ShadingCorrector neu anh da duoc khu am mau san')
    ap.add_argument('--max-images', type=int, default=0, help='Gioi han so anh (0 = lay het)')
    ap.add_argument('--pack-zip', action='store_true',
                    help='Dong goi smartcity_road_dataset.zip (SC + SpeedTrack) sau khi pre-label')
    ap.add_argument('--pack-only', action='store_true',
                    help='Chi dong goi zip tu thu muc --out (GIU NGUYEN cac mask ban da duyet/sua tay!)')
    ap.add_argument('--st-samples', type=int, default=250,
                    help='So anh SpeedTrack tron vao zip de giu do sac net bien duong')
    args = ap.parse_args()

    if args.pack_only:
        st_dir = os.path.join(WORKSPACE_ROOT, 'Speed_Track', 'data', 'data', 'lane_option_b')
        zip_p = os.path.join(THIS_DIR, 'smartcity_road_dataset.zip')
        pack_colab_zip(args.out, st_dir, args.st_samples, zip_p)
        return 0

    paths = collect_images(args.input)
    if args.include_existing > 0:
        paths.extend(sample_existing_sc_raw(args.include_existing))
    paths = sorted(set(paths))
    if args.max_images > 0:
        paths = paths[:args.max_images]

    if not paths:
        print('[LOI] Khong tim thay anh nao! Truyen --input <thu_muc_anh> hoac --include-existing 120.')
        return 1

    img_dir = os.path.join(args.out, 'images')
    msk_dir = os.path.join(args.out, 'masks', 'road')
    prv_dir = os.path.join(args.out, 'preview')
    for d in (img_dir, msk_dir, prv_dir):
        os.makedirs(d, exist_ok=True)

    # Nap ShadingCorrector & LaneRoadModel (voi SmartCityRoadGuard bat mac dinh!)
    old_cwd = os.getcwd()
    os.chdir(SC_REPO)
    try:
        cfg = load_config('configs/hardware.yaml')
        shading = None if args.no_shading else ShadingCorrector.from_config(cfg)
        lm = LaneRoadModel(
            engine_path='models/lane_road_only_fast.engine',
            onnx_path='models/lane_road_only_fast.onnx',
            roi_top=args.roi_top,
            backend='opencv',
            road_guard=True,
        )
    finally:
        os.chdir(old_cwd)

    y0 = int(round(PROC_H * args.roi_top))
    manifest = []
    for idx, src_p in enumerate(paths):
        bgr = cv2.imread(src_p)
        if bgr is None:
            continue
        if bgr.shape[1] != PROC_W or bgr.shape[0] != PROC_H:
            bgr = cv2.resize(bgr, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        lane_bgr = shading.apply(bgr) if shading is not None else bgr
        logits = lm.infer(lane_bgr)
        roi_mask = (logits > 0.0).astype(np.uint8) * 255
        roi_up = cv2.resize(roi_mask, (PROC_W, PROC_H - y0), interpolation=cv2.INTER_NEAREST)
        full_mask = np.zeros((PROC_H, PROC_W), dtype=np.uint8)
        full_mask[y0:, :] = roi_up

        stem = 'sc_%05d' % idx
        out_img = os.path.join(img_dir, stem + '.jpg')
        out_msk = os.path.join(msk_dir, stem + '.png')
        out_prv = os.path.join(prv_dir, stem + '.jpg')
        cv2.imwrite(out_img, lane_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(out_msk, full_mask)

        ov = lane_bgr.copy()
        ov[full_mask > 127] = (38, 175, 42)
        vis = cv2.addWeighted(ov, 0.42, lane_bgr, 0.58, 0)
        cv2.line(vis, (0, y0), (PROC_W, y0), (0, 220, 255), 1)
        cv2.imwrite(out_prv, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        manifest.append({
            'stem': stem,
            'source': src_p,
            'road_pct': round(100.0 * float((roi_mask > 0).mean()), 1),
            'reviewed': False,
        })

    lm.close()
    man_p = os.path.join(args.out, 'manifest.json')
    with open(man_p, 'w', encoding='utf-8') as f:
        json.dump({'roi_top': args.roi_top, 'count': len(manifest), 'items': manifest}, f, indent=2, ensure_ascii=False)

    print('[OK] Da auto-prelabel %d anh vao: %s' % (len(manifest), args.out))
    print('     Buoc tiep theo (duyet nhanh bang trinh duyet):')
    print('       python 01_SEE/road_finetune/review_road_masks.py --data "%s"' % args.out)

    if args.pack_zip:
        st_dir = os.path.join(WORKSPACE_ROOT, 'Speed_Track', 'data', 'data', 'lane_option_b')
        zip_p = os.path.join(THIS_DIR, 'smartcity_road_dataset.zip')
        pack_colab_zip(args.out, st_dir, args.st_samples, zip_p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
