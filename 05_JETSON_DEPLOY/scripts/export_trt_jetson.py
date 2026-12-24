"""
Python TensorRT FP16 Engine Builder for NVIDIA Jetson Nano (JetPack 4.6 / TRT 8.2+)
===================================================================================
Converts a static-shape ONNX (opset=12) model to a serialized TensorRT FP16 .engine file
using the native TensorRT Python API (512 MB workspace cap, safe on Jetson Nano 4GB RAM).

Usage on Jetson Nano:
    python3 export_trt_jetson.py --onnx yolov8n_see_416_opset12.onnx --fp16
"""

import argparse
import os
import sys
import time

try:
    import tensorrt as trt
except ImportError:
    print("[ERROR] tensorrt Python package not found. Run this script ON the NVIDIA Jetson Nano!")
    sys.exit(1)


def build_engine(onnx_path: str, engine_path: str, fp16: bool = True, workspace_mb: int = 512):
    if not os.path.exists(onnx_path):
        raise FileNotFoundError("ONNX file not found: {}".format(onnx_path))

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)

    print("[INFO] TensorRT version: {}".format(trt.__version__))
    print("[INFO] Parsing ONNX: {}".format(onnx_path))
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("[ERROR] Failed to parse ONNX model:")
            for i in range(parser.num_errors):
                print("  Parser error {}: {}".format(i, parser.get_error(i)))
            sys.exit(2)

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print("  Input  [{}]: name={}, shape={}, dtype={}".format(i, inp.name, inp.shape, inp.dtype))
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print("  Output [{}]: name={}, shape={}, dtype={}".format(i, out.name, out.shape, out.dtype))

    config = builder.create_builder_config()
    ws_bytes = workspace_mb * (1 << 20)
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
    else:
        config.max_workspace_size = ws_bytes

    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[INFO] FP16 enabled (platform_has_fast_fp16=True)")
        else:
            print("[WARN] Platform reports no fast FP16; falling back to FP32")

    print("[INFO] Building TensorRT engine (this may take 2-5 minutes on Jetson Nano)...")
    t0 = time.time()
    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT build_serialized_network returned None!")
        engine_bytes = bytes(serialized)
    else:
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT build_engine returned None!")
        engine_bytes = bytes(engine.serialize())

    with open(engine_path, "wb") as f:
        f.write(engine_bytes)

    dt = time.time() - t0
    size_mb = os.path.getsize(engine_path) / (1024.0 * 1024.0)
    print("[OK] Built {} ({:.2f} MB) in {:.1f}s".format(engine_path, size_mb, dt))


def main():
    parser = argparse.ArgumentParser(description="Build TensorRT FP16 engine from ONNX on Jetson Nano")
    parser.add_argument("--onnx", type=str, required=True, help="Path to *_opset12.onnx")
    parser.add_argument("--engine", type=str, default="", help="Output .engine path (auto if omitted)")
    parser.add_argument("--fp16", action="store_true", default=True, help="Enable FP16 precision (default: True)")
    parser.add_argument("--fp32", action="store_true", help="Force FP32 precision (for ablation benchmark)")
    parser.add_argument("--workspace", type=int, default=512, help="Workspace memory limit in MB (default: 512)")
    args = parser.parse_args()

    use_fp16 = not args.fp32
    suffix = "_fp16.engine" if use_fp16 else "_fp32.engine"
    engine_path = args.engine or (os.path.splitext(args.onnx)[0] + suffix)
    build_engine(args.onnx, engine_path, fp16=use_fp16, workspace_mb=args.workspace)


if __name__ == "__main__":
    main()
