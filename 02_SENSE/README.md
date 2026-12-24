# Bài 2 – SENSE: Thuần LiDAR 2D (35 điểm Smart City / 25% chung cuộc)

> **Cập nhật theo thông báo BTC:** Bài 2 – SENSE **chỉ sử dụng cảm biến LiDAR 2D** để di chuyển theo một đường khép kín (qua các hành lang tường xốp, vách ngăn, khung sắt 4 chân và vật cản Cấp 1–2–3) và quay về điểm xuất phát.

---

## 1. Cấu trúc thư mục `02_SENSE/`

```text
02_SENSE/
├── configs/
│   └── sense_config.json         # Cấu hình LiDAR, angle_offset_deg, sensor_profile đo thực tế
├── src/
│   └── lidar_io.py               # Thư viện đọc LiDAR (UDP/ROS/Serial/Synthetic), min-pool 180/360 tia, radar & ghi session
├── tools/
│   ├── ros_lidar_bridge.py       # Cầu nối ROS Melodic (Py2.7) <-> Python 3.6 qua UDP localhost (0ms lag, hỗ trợ /cmd_vel)
│   ├── check_lidar_calib.py      # Đo tần số, nhiễu, dropout, tìm angle_offset_deg & test chân khung sắt 2cm
│   ├── collect_lidar_data.py     # Thu thập dữ liệu CLI (`scans.npz` + `telemetry.csv` + `metadata.json` + `session.bag`)
│   ├── lidar_collect_ui.py       # Giao diện Radar LiDAR 2D + Gamepad cho JupyterLab (không cần VM/RViz)
│   └── inspect_lidar_dataset.py  # Kiểm tra chất lượng toàn bộ session & xuất `preview.png` + `dataset_audit.json`
├── scripts/
│   ├── start_lidar_bridge.sh     # Bật nhanh cầu nối ROS -> UDP trên Jetson Nano
│   └── save_slam_map.sh          # Lưu map SLAM `.pgm` + `.yaml` vào `02_SENSE/data/maps/`
├── tests/
│   └── test_lidar_step1.py       # Bộ kiểm thử tự động Bước 1 + kiểm tra tương thích Python 3.6
├── collect_lidar.ipynb           # Notebook thu data & quét map trên JupyterLab Jetson Nano
└── data/                         # Lưu các session thu được & thư mục `maps/`
```

---

## 2. Quy trình Bước 1 — Hiệu chuẩn & Thu thập dữ liệu LiDAR trên Jetson Nano

### Khởi động trên Jetson Nano (theo [HuongDanSuDungLidar.pdf](../00_docs_and_maps/HuongDanSuDungLidar.pdf))
1. Bật nguồn xe & **công tắc nguồn LiDAR** (kiểm tra đầu LiDAR quay êm, dây USB cắm chắc). Đặt chế độ nguồn an toàn 5W:
   ```bash
   sudo nvpmodel -m 1 && nvpmodel -q
   ```
2. **Terminal 1 — Khởi động SLAM & LiDAR (ROS Melodic):**
   ```bash
   cd ~/catkin_ws
   source /opt/ros/melodic/setup.bash
   source devel/setup.bash
   roslaunch jetracer slam.launch
   ```
3. **Terminal 2 — Khởi động cầu nối ROS ↔ Python 3.6** *(thêm `--kill-gscam` để tắt camera tiết kiệm CPU)*:
   ```bash
   bash 02_SENSE/scripts/start_lidar_bridge.sh --kill-gscam
   ```

### Bước 1A — Hiệu chuẩn hướng mũi xe (`angle_offset_deg`) & đo thông số cảm biến cho Giả lập
Đặt xe trên nền trống (hoặc dùng `--diff-calibrate` nếu đặt ngay trong hẻm hẹp 50 cm) và đặt **1 hộp phẳng (rộng ~10–15 cm)** cách chính giữa mũi xe đúng **`0.50 m`**, sau đó chạy:
```bash
# Cách 1 (đặt xe ở sàn trống ngoài hẻm):
python3 02_SENSE/tools/check_lidar_calib.py \
  --source udp --calibrate-front --known-dist 0.50 --thin-test \
  --vehicle-id jetracer_01 --save-config

# Cách 2 (đặt xe NGAY TRONG hẻm hẹp — dùng trừ nền 2 bước, không bị nhầm 2 tường hẻm):
python3 02_SENSE/tools/check_lidar_calib.py \
  --source udp --diff-calibrate --known-dist 0.50 --thin-test \
  --vehicle-id jetracer_01 --save-config
```
Script sẽ tự động:
- Tìm chính xác `angle_offset_deg` (tránh lỗi RPLIDAR bị xoay ngược 180°),
- Đo tần số thực tế (`Hz`), độ nhiễu khoảng cách $\sigma_r$ (mm), tỷ lệ dropout (`inf/nan %`) để đưa vào **Giả lập 2D**,
- Kiểm tra bảo toàn vật mảnh (chân khung sắt 2 cm) qua phép `min-pool 180 tia`,
- In trực tiếp **Radar ASCII** ngay trên Terminal và lưu kết quả vào `configs/sense_config.json`.

### Bước 1B — Lưu Map SLAM cho Giả lập 2D (`.pgm` + `.yaml`)
Đẩy/lái xe thật êm 1–2 vòng trên sa bàn trống vách ngăn, rồi chạy:
```bash
bash 02_SENSE/scripts/save_slam_map.sh saban_sense_base
```
Lặp lại với 1–2 cấu hình có vách ngăn & vật cản thật (`saban_sense_layout1`) để đối chiếu Sim-to-Real.

### Bước 1C — Thu dữ liệu lái mẫu & kiểm thử (qua JupyterLab hoặc CLI)
- **Cách 1 (Khuyên dùng — có Radar 2D live + Gamepad):** Mở [collect_lidar.ipynb](collect_lidar.ipynb) trên JupyterLab (`drive_mode='ros_cmd_vel'` để không xung đột I2C với `slam.launch`).
- **Cách 2 (CLI):**
  ```bash
  # Session 1: Lái sạch 4-6 vòng cả 2 chiều (+ tự ghi rosbag nộp BTC)
  python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario clean --rosbag --seconds 120

  # Session 2: Cứu lái khi lệch sát tường / góc 30-45° (CỰC QUAN TRỌNG cho ML!)
  python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario recovery --event-tag recovery --seconds 60

  # Session 3: Vật cản Cấp 1-2-3 & ngõ cụt
  python3 02_SENSE/tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario obstacles_c2 --event-tag obstacle --rosbag
  ```

### Bước 1D — Kiểm tra chất lượng dataset sau khi thu
```bash
python3 02_SENSE/tools/inspect_lidar_dataset.py --save-previews
```
Kiểm tra nhanh trên PC (chưa cần xe) bằng chế độ `--source synthetic`:
```powershell
python 02_SENSE\tests\test_lidar_step1.py
```

---

## 3. Quy ước dữ liệu chuẩn (dùng chung Bước 1 → Bước 2 Giả lập → Bước 3 Train)
- **Hệ trục góc:** ROS REP-103 (`0°` = thẳng trước mũi xe, `+90°` = bên trái, `-90°` = bên phải, `±180°` = phía sau).
- **Mảng lưu trong `scans.npz`:**
  - `ranges_360` `(T, 360)` & `valid_360`: 360 tia (1°/tia), `min-pool` bảo toàn vật mảnh (dùng đối chiếu giả lập & vẽ radar).
  - `ranges_180` `(T, 180)` & `valid_180`: 180 tia (2°/tia), `min-pool` (input chuẩn trực tiếp cho `Tiny 1D-CNN` / `PPO` / `Disparity-FTG`).
  - `odom` `(T, 5)` (`[x, y, yaw, vx, wz]`) + `odom_valid`, `cmd` `(T, 4)` (`[steer_raw, thr_raw, steer_cmd, thr_cmd]`), `event_tag` `(T,)`.

## 4. Checkpoint trước cửa rẽ

Mở `02_SENSE/run_sim_sense.cmd`, chọn `t_junction_deep_deadend` hoặc `obstacle_blocked_reroute`, đặt seed **42** và bật **Checkpoint, bộ nhớ ngã ba và tường ảo**. Chấm đỏ A1, A2 trên bản đồ là các điểm dừng được ghi trên vệt xe, khoảng **9 cm trước mép cửa rẽ mà LiDAR ước lượng**.

- Khi gặp ngõ cụt, bộ lái chọn checkpoint gần nhất còn dùng được theo thứ tự đã đi và lùi dọc vệt đã ghi. Vị trí và hướng lấy từ odometry khi có, hoặc từ ước lượng LiDAR kết hợp mô hình Ackermann. Sa bàn trong mô phỏng chỉ dùng vị trí thật để vẽ và đo kết quả.
- Khi đã về đoạn cuối của vệt lùi, bộ lái kiểm tra hướng xe, sai lệch ngang tối đa **16 cm** và sai lệch dọc đến vạch. Xe xác nhận khi còn tối đa **2,5 cm** trước vạch hoặc khi đoạn nối hai vị trí ước lượng liên tiếp cắt vạch theo chiều lùi trong vùng ngang cho phép.
- Ngay khi xác nhận, xe nhả ga lùi, chờ khoảng **0,25 giây**, rồi tiến vào nhánh đã chọn. Giao diện hiển thị ID checkpoint, sai lệch dọc/ngang và kết quả xác nhận. Nếu đường lùi bị chắn, dữ liệu vị trí gián đoạn hoặc xe đi qua ngoài vùng xác nhận, bộ lái dừng và ghi lý do trong nhật ký.

### Thử rẽ trái tại A2

Trong **Tự hành (Sim)**, chọn **A2 · Rẽ trái vào ngõ cụt** (`a2_left_deadend`), bộ lái **Disparity-FTG v2**, seed **42** và bật checkpoint. Kịch bản dùng các vách và vật cản của `obstacle_blocked_reroute`. Khi xe tới A2, mô phỏng yêu cầu rẽ trái một lần theo mũi tên đỏ.

Nhánh trái có vách chắn. Xe dùng LiDAR để phát hiện vách, lùi bám vệt qua cua về A2 rồi chọn nhánh bên phải để hoàn thành vòng. Nhật ký hiển thị lần thử rẽ trái và lần xác nhận quay về A2.

### Bản đồ ngã ba và bộ nhớ nhánh

- **J1, J2…** là các giao lộ nhận ra từ cửa rẽ trong nhiều bản quét LiDAR. Khi tới từ một hướng khác, bộ lái đối chiếu vị trí ước lượng và các hướng mở để nhận ra cùng giao lộ. Các chấm **A1, A2…** vẫn chỉ vị trí dừng lùi trên từng hướng tiếp cận.
- Các vạch quanh J hiển thị trạng thái từng nhánh. **Vàng** là chưa đi, vàng nét đứt là đang thử, **xanh** là đã đi và **hồng có gạch chặn** là bị chắn. Bộ nhớ giữ hướng của nhánh trong hệ tọa độ của lượt chạy và liên kết các giao lộ khi xe đã đi qua đường nối.
- Khi gặp lại ngã ba hoặc lùi về checkpoint, bộ lái ưu tiên nhánh chưa đi trong các hướng có thể đi tiếp. Hướng quay đầu về lối vừa tới và các nhánh đã đánh dấu bị chặn được loại khỏi lựa chọn. Nếu hết hướng đi tiếp ở checkpoint, xe dừng và báo trong nhật ký. Bản đồ được tạo lại sau mỗi lần reset mô phỏng.

### Kiểm tra khi xe thật chạy khựng

Tab SENSE trên Jetson xử lý bản quét mới và gửi lệnh lái trong một luồng riêng. Radar vẽ tối đa khoảng 4 lần mỗi giây và dùng bản quét mới nhất. Khi tự hành không còn bản quét mới đã xử lý trong 350 ms, Tab SENSE cắt ga, ghi `SCAN_TIMEOUT` và chờ người vận hành bấm chạy lại.

Bật ghi CSV khi chạy thử. Xem `mode`, `scan_interval_ms` (khoảng giữa hai bản quét đã nhận), `scan_age_ms` (độ trễ từ lúc nhận scan tới lúc chuẩn bị gửi lệnh), `nav_ms` (xử lý điều hướng), `drive_ms` (gửi lệnh), `scans_skipped` và `throttle_sent` ngay lúc xe khựng. Nếu nhịp quét đều, xe ở `FTG_AVOID` mà vẫn nhích với ga dương ổn định, hãy đo mức ga nhỏ nhất giúp xe lăn đều trên đoạn trống rồi dùng kết quả để chỉnh **TOC DO cua / ne**. Nếu lệnh ga về 0 đúng lúc có `SCAN_TIMEOUT`, kiểm tra luồng scan trước khi chỉnh ga.
