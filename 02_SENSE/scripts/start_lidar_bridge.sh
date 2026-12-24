#!/usr/bin/env bash
# Khoi chay cau noi ROS Melodic (/scan, /odom, /cmd_vel) <-> UDP Python 3.6 tren Jetson Nano.
#
# Cach dung:
#   # Khi da chay `roslaunch jetracer slam.launch` o Terminal 1:
#   bash 02_SENSE/scripts/start_lidar_bridge.sh
#
#   # Hoac neu muon tat `/gscam` (chi giu LiDAR + odom, tiet kiem CPU):
#   bash 02_SENSE/scripts/start_lidar_bridge.sh --kill-gscam
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SENSE_DIR="$(dirname "$SCRIPT_DIR")"

set +u
source /opt/ros/melodic/setup.bash
if [ -f "$HOME/catkin_ws/devel/setup.bash" ]; then
    source "$HOME/catkin_ws/devel/setup.bash"
fi
set -u

KILL_GSCAM=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--kill-gscam" ]; then
        KILL_GSCAM=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [ "$KILL_GSCAM" -eq 1 ]; then
    echo "[INFO] Dang tat node /gscam (Bai 2 SENSE chi dung LiDAR)..."
    rosnode kill /gscam 2>/dev/null || true
fi

echo "[INFO] Kiem tra topic ROS dang hoat dong:"
rostopic list | grep -E "^/(scan|odom|odom_ekf|map|cmd_vel)$" || echo "[WARN] Chua thay /scan — hay chay roslaunch jetracer slam.launch truoc!"

echo "[INFO] Khoi dong ros_lidar_bridge.py (ROS Melodic -> UDP 127.0.0.1:5005)..."
exec python "$SENSE_DIR/tools/ros_lidar_bridge.py" "${EXTRA_ARGS[@]}"
