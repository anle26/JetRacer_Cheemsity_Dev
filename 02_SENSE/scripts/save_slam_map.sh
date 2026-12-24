#!/usr/bin/env bash
# Luu map SLAM tu topic `/map` ra `02_SENSE/data/maps/<ten_map>.pgm` & `.yaml`
# de nap truc tiep vao Gia lap 2D LiDAR!
#
# Cach dung:
#   bash 02_SENSE/scripts/save_slam_map.sh saban_sense_base
#   bash 02_SENSE/scripts/save_slam_map.sh saban_sense_layout1
set -euo pipefail

MAP_NAME="${1:-saban_sense_base}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SENSE_DIR="$(dirname "$SCRIPT_DIR")"
MAPS_DIR="$SENSE_DIR/data/maps"

mkdir -p "$MAPS_DIR"

set +u
source /opt/ros/melodic/setup.bash
if [ -f "$HOME/catkin_ws/devel/setup.bash" ]; then
    source "$HOME/catkin_ws/devel/setup.bash"
fi
set -u

echo "[INFO] Dang luu /map -> $MAPS_DIR/$MAP_NAME (.pgm + .yaml)..."
rosrun map_server map_saver -f "$MAPS_DIR/$MAP_NAME"
echo "[OK] Hoan tat:"
ls -lh "$MAPS_DIR/${MAP_NAME}".*
