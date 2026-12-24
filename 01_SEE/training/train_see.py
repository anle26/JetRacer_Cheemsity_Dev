"""
Training & ONNX (opset=12) Export Script for JetRacer Smart City - Bai 1 (SEE, Huong A)
========================================================================================
Trains lightweight Nano YOLO models (YOLOv8n, YOLO11n, YOLOv5nu) with traffic-sign-safe
augmentations (STRICTLY fliplr=0.0, flipud=0.0!), benchmarks per-class metrics on the
leak-free validation session (201302), and exports static ONNX opset=12 ready for
NVIDIA Jetson Nano TensorRT 8.2 FP16.

Usage (Google Colab or GPU workstation):
    python train_see.py --data dataset_see_split/data.yaml --models yolov8n.pt yolo11n.pt yolov5nu.pt --imgsz 416 --epochs 120
"""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from ultralytics import YOLO


def export_onnx_opset12(best_pt: str, out_onnx: str, imgsz: int) -> str:
    """Export trained .pt weights to static-shape ONNX opset=12 (Jetson Nano TRT 8.2 safe)."""
    model = YOLO(best_pt)
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=12,
        simplify=True,
        dynamic=False,
        half=False,  # Keep ONNX in FP32; TensorRT builds FP16 engine directly on Jetson Nano!
    )
    exported_path = str(exported)
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)
    shutil.copy2(exported_path, out_onnx)

    # Verify opset & static shapes if onnx package is installed
    try:
        import onnx

        m = onnx.load(out_onnx)
        opsets = [op.version for op in m.opset_import]
        inp = m.graph.input[0]
        out = m.graph.output[0]
        in_shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        out_shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"  [ONNX VERIFY] {os.path.basename(out_onnx)} | opsets={opsets} | in={in_shape} -> out={out_shape}")
    except Exception as e:
        print(f"  [ONNX VERIFY] Skipped detailed check ({e})")

    return out_onnx


def train_and_evaluate(model_name: str, data_yaml: str, imgsz: int, epochs: int, batch: int, project: str, device: str):
    tag = Path(model_name).stem  # e.g. yolov8n, yolo11n, yolov5nu
    run_name = f"{tag}_see_{imgsz}"
    print(f"\n==================== TRAINING {run_name} ====================")

    model = YOLO(model_name)
    model.train(
        data=data_yaml,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        project=project,
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        weight_decay=0.0005,
        patience=30,
        seed=42,
        deterministic=True,
        # ---- CRITICAL TRAFFIC-SIGN AUGMENTATIONS ----
        fliplr=0.0,         # STRICTLY OFF! Flipping left/right breaks turn_left <-> turn_right!
        flipud=0.0,         # STRICTLY OFF!
        hsv_h=0.012,        # Tiny hue jitter to preserve red/blue/green/yellow sign & TL colors
        hsv_s=0.50,         # Moderate saturation jitter for indoor/window lighting shifts
        hsv_v=0.45,         # Strong brightness/value jitter for glossy mat glare & shadow zones
        degrees=8.0,        # Slight camera roll/tilt tolerance
        translate=0.10,
        scale=0.45,         # Strong multi-scale for 40.4% small (<12px) distant signs
        shear=2.0,
        perspective=0.0005,
        mosaic=0.80,        # Boosts small-object & minority-class exposure
        close_mosaic=15,    # Clean fine-tuning in last 15 epochs without mosaic
        mixup=0.0,
        copy_paste=0.0,
        workers=2,
        plots=True,
        verbose=True,
    )

    best_pt = os.path.join(project, run_name, "weights", "best.pt")
    if not os.path.exists(best_pt):
        best_pt = os.path.join(project, run_name, "weights", "last.pt")

    # Evaluate best checkpoint cleanly on validation set
    best_model = YOLO(best_pt)
    val_res = best_model.val(data=data_yaml, imgsz=imgsz, split="val", batch=batch, device=device, plots=True)

    # Extract per-class metrics for classes present in val
    names = val_res.names
    per_class = {}
    ap_class_idx = list(getattr(val_res.box, "ap_class_index", []))
    ap50_arr = list(getattr(val_res.box, "ap50", []))
    ap_arr = list(getattr(val_res.box, "ap", []))
    p_arr = list(getattr(val_res.box, "p", []))
    r_arr = list(getattr(val_res.box, "r", []))
    for i, cid in enumerate(ap_class_idx):
        cname = names[int(cid)]
        per_class[cname] = {
            "precision": round(float(p_arr[i]), 4) if i < len(p_arr) else 0.0,
            "recall": round(float(r_arr[i]), 4) if i < len(r_arr) else 0.0,
            "mAP50": round(float(ap50_arr[i]), 4) if i < len(ap50_arr) else 0.0,
            "mAP50_95": round(float(ap_arr[i]), 4) if i < len(ap_arr) else 0.0,
        }

    # Export ONNX opset=12
    export_dir = os.path.join(project, "exports")
    os.makedirs(export_dir, exist_ok=True)
    out_pt = os.path.join(export_dir, f"{tag}_see_{imgsz}_best.pt")
    out_onnx = os.path.join(export_dir, f"{tag}_see_{imgsz}_opset12.onnx")
    shutil.copy2(best_pt, out_pt)
    export_onnx_opset12(best_pt, out_onnx, imgsz)

    summary = {
        "model": tag,
        "imgsz": imgsz,
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "pt_size_mb": round(os.path.getsize(out_pt) / (1024 * 1024), 2),
        "onnx_size_mb": round(os.path.getsize(out_onnx) / (1024 * 1024), 2),
        "best_pt": out_pt,
        "onnx_path": out_onnx,
        "per_class": per_class,
    }
    return summary


def main():
    default_data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "split", "data.yaml")
    parser = argparse.ArgumentParser(description="Train & export JetRacer Smart City SEE detectors")
    parser.add_argument("--data", type=str, default=default_data, help="Path to data.yaml")
    parser.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolo11n.pt", "yolov5nu.pt"], help="Pretrained YOLO models")
    parser.add_argument("--imgsz", type=int, default=416, help="Input size (416 recommended for small signs; 320 for max FPS)")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--project", type=str, default="runs_see", help="Output directory")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'")
    args = parser.parse_args()

    # Ensure data.yaml uses absolute path to avoid cwd issues
    data_yaml_abs = os.path.abspath(args.data)
    if not os.path.exists(data_yaml_abs):
        raise FileNotFoundError(f"data.yaml not found: {data_yaml_abs}")

    results = []
    for m in args.models:
        res = train_and_evaluate(m, data_yaml_abs, args.imgsz, args.epochs, args.batch, args.project, args.device)
        results.append(res)

    # Write CSV & JSON benchmark summary (ready for Technical Paper!)
    os.makedirs(args.project, exist_ok=True)
    json_p = os.path.join(args.project, "benchmark_summary.json")
    csv_p = os.path.join(args.project, "benchmark_summary.csv")
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    fields = ["model", "imgsz", "precision", "recall", "mAP50", "mAP50_95", "pt_size_mb", "onnx_size_mb"]
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in fields})

    print("\n================ BENCHMARK SUMMARY (VAL = SESSION 201302) ================")
    print(f"{'Model':<10} {'Imgsz':>5} {'P':>7} {'R':>7} {'mAP50':>8} {'mAP50-95':>9} {'ONNX(MB)':>9}")
    for r in results:
        print(f"{r['model']:<10} {r['imgsz']:>5} {r['precision']:>7.4f} {r['recall']:>7.4f} {r['mAP50']:>8.4f} {r['mAP50_95']:>9.4f} {r['onnx_size_mb']:>9.2f}")
        for cname, cm in r["per_class"].items():
            print(f"    - {cname:<18} P={cm['precision']:.3f} R={cm['recall']:.3f} mAP50={cm['mAP50']:.3f} mAP50-95={cm['mAP50_95']:.3f}")
    print(f"\nSaved summary: {csv_p} & {json_p}")
    print(f"Saved ONNX models in: {os.path.join(args.project, 'exports')}")


if __name__ == "__main__":
    main()
