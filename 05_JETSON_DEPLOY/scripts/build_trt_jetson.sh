#!/usr/bin/env bash
# ==============================================================================
# Build TensorRT FP16 Engine (.engine) from ONNX (opset=12) on NVIDIA Jetson Nano
# ==============================================================================
# Usage on Jetson Nano:
#   chmod +x build_trt_jetson.sh
#   ./build_trt_jetson.sh yolov8n_see_416_opset12.onnx
#   ./build_trt_jetson.sh yolo11n_see_416_opset12.onnx --max-clocks
# ==============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <model_opset12.onnx> [--max-clocks]"
    echo "Example: $0 yolov8n_see_416_opset12.onnx --max-clocks"
    exit 1
fi

ONNX_PATH="$1"
MAX_CLOCKS="${2:-}"

if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] ONNX file not found: $ONNX_PATH"
    exit 1
fi

# Locate trtexec on Jetson (JetPack 4.6 / 5.x / 6.x)
if command -v trtexec >/dev/null 2>&1; then
    TRTEXEC="$(command -v trtexec)"
elif [ -x "/usr/src/tensorrt/bin/trtexec" ]; then
    TRTEXEC="/usr/src/tensorrt/bin/trtexec"
else
    echo "[ERROR] trtexec not found! Try export_trt_jetson.py instead or add /usr/src/tensorrt/bin to PATH."
    exit 1
fi

if [ "$MAX_CLOCKS" = "--max-clocks" ]; then
    echo "[INFO] Locking Jetson Nano to MAXN performance mode..."
    sudo nvpmodel -m 0 || true
    sudo jetson_clocks || true
fi

BASE_NAME="$(basename "$ONNX_PATH" .onnx)"
ENGINE_PATH="$(dirname "$ONNX_PATH")/${BASE_NAME}_fp16.engine"
LOG_PATH="$(dirname "$ONNX_PATH")/${BASE_NAME}_trt_build.log"

# Detect TRT version flag: TRT 8.2 (JetPack 4.6) uses --workspace=512; TRT 8.5+ uses --memPoolSize
if "$TRTEXEC" --help 2>&1 | grep -q -- "--memPoolSize"; then
    WS_FLAG="--memPoolSize=workspace:512M"
else
    WS_FLAG="--workspace=512"
fi

echo "================================================================"
echo " ONNX Input : $ONNX_PATH"
echo " TRT Engine : $ENGINE_PATH"
echo " trtexec    : $TRTEXEC ($WS_FLAG)"
echo " Precision  : FP16 (optimal for Jetson Nano Maxwell GPU)"
echo "================================================================"
echo "[INFO] Building TensorRT FP16 engine (first build takes ~2-5 min on Jetson Nano)..."

set +e
"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    "$WS_FLAG" \
    --warmUp=1000 \
    --iterations=200 \
    --avgRuns=100 \
    --verbose=false \
    2>&1 | tee "$LOG_PATH"
STATUS=${PIPESTATUS[0]}
set -e

if [ $STATUS -ne 0 ]; then
    echo ""
    echo "[ERROR] TensorRT build failed (exit code $STATUS). See log: $LOG_PATH"
    echo "[TIP] On legacy Jetson Nano (JetPack 4.6 / TensorRT 8.2):"
    echo "      - If yolo11n fails due to an unsupported ONNX op, use yolov8n or yolov5nu (100% pure-CNN TRT 8.2 safe)."
    echo "      - If OOM occurs, close desktop apps / ROS nodes and add swap before building the engine."
    exit $STATUS
fi

echo ""
echo "[OK] Successfully built FP16 TensorRT engine: $ENGINE_PATH"
echo "[INFO] Extracting latency summary from $LOG_PATH:"
grep -E "mean|median|Throughput|GPU Compute Time" "$LOG_PATH" | tail -n 10 || true
