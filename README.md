# JetRacer FA2026 — Vòng 3: Chung kết Smart City (SEE – SENSE – DECIDE)

Không gian làm việc tiêu chuẩn phục vụ toàn bộ Vòng Chung kết **Smart City** (ngày thi **27/12/2026**; hạn nộp Technical Paper **20/12/2026**).

## Repo phát triển và repo thi

| Repo | Mục đích |
| :--- | :--- |
| [JetRacer_Cheemsity_Dev](https://github.com/anle26/JetRacer_Cheemsity_Dev) | Workspace để cộng tác, chạy mô phỏng, huấn luyện và kiểm thử. |
| [JetsonRacer_SS2_SEE_SENSE_DECIDE](https://github.com/anle26/JetsonRacer_SS2_SEE_SENSE_DECIDE) | Repo triển khai riêng trên Jetson dùng trong ngày thi. |

Trong repo dev, `JetsonRacer_SS2_SEE_SENSE_DECIDE/` là bản mã triển khai để tích hợp và thử nghiệm cùng bộ mô phỏng. `Speed_Track/` chứa mã và dữ liệu tham chiếu của vòng tốc độ. Một lần clone repo dev lấy được cả hai thư mục cùng các phần của workspace.

Trao đổi và review thay đổi trong repo dev. Khi chọn một thay đổi để đưa lên xe thi, chuyển các tệp tương ứng từ `JetsonRacer_SS2_SEE_SENSE_DECIDE/` sang checkout riêng của repo thi, chạy kiểm thử ở checkout đó rồi commit và push vào repo thi. Jetson dùng repo thi làm nguồn cập nhật.

---

## 1. Cơ cấu điểm Vòng Chung kết (Mục 8 – Thể lệ FA2026)

| Hạng mục | Tỷ trọng | Thang điểm | Cảm biến / Nội dung chính | Thư mục tương ứng |
| :--- | :---: | :---: | :--- | :--- |
| **Bài 1 – SEE** | 25% | 35 / 100 SC | Camera: bám làn, biển báo (7 loại), đèn giao thông, vạch dừng | `01_SEE/` |
| **Bài 2 – SENSE** | 25% | 35 / 100 SC | LiDAR + Camera: vật cản Cấp 1–2–3, khu vực thiếu sáng, vật cản thấp | `02_SENSE/` |
| **Bài 3 – DECIDE** | 20% | 30 / 100 SC | Camera + LiDAR (bắt buộc): nút giao xung đột & dừng đỗ Ackermann | `03_DECIDE/` |
| **Technical Paper** | 20% | 100 | Báo cáo IEEE 6–8 trang + video + mã nguồn + log (nộp trước 20/12) | `06_PAPER_AND_DEFENSE/paper/` |
| **Oral Defense** | 10% | 100 | Thuyết trình 6 phút + Hỏi đáp Q&A 6 phút (ngày 27/12) | `06_PAPER_AND_DEFENSE/slides/` |
| **Điểm thưởng Vòng 2** | Ngoài thang | +10 / +7 / +5 | Tái sử dụng model `LaneRoadOnly-Fast` & driver từ Speed Track | `Speed_Track/` |

---

## 2. Cấu trúc thư mục

```text
JetsonRacer_2/
├── README.md                       # Tài liệu tổng quan này
├── run_sim_smart_city.cmd          # Khởi chạy nhanh mô phỏng Dual-Model (http://127.0.0.1:8768)
│
├── 00_docs_and_maps/               # Thể lệ thi, sơ đồ sa bàn (Sa_ban_SC.jpg), hiệu chỉnh camera chung
│   ├── Thể_lệ_JetRacer_FA2026.docx
│   ├── Sa_ban_SC.jpg
│   └── preprocess_config.json
│
├── 01_SEE/                         # BÀI 1 – SEE (35đ, Camera)
│   ├── data/
│   │   ├── raw/                    # Ảnh gốc từ xe chưa khử méo (từ data_label/)
│   │   ├── clean/                  # 506 ảnh đã khử hồng + khử méo fisheye, golden_labels & manifest
│   │   ├── split/                  # Tập train/val chống rò rỉ theo session (201007+201418 / 201302)
│   │   └── colab_archives/         # File nén backup & đồng bộ Google Colab
│   ├── tools/                      # preprocess_see_data.py, label_tool.html, auto_label_see.py, prepare_yolo_split.py
│   ├── training/                   # train_see.py & train_see_colab.ipynb
│   └── models/                     # Trọng số .pt, .onnx (yolov5nu/yolov8n/yolo11n), plots & benchmark_summary
│
├── 02_SENSE/                       # BÀI 2 – SENSE (35đ, LiDAR + Camera)
│   ├── configs/                    # sense_config.json (vùng quét LiDAR, ngưỡng phanh/né, vật cản thấp)
│   ├── data/                       # Nhật ký LiDAR & ảnh khu vực thiếu sáng / vật cản thấp
│   └── src/                        # Mã nguồn cảm biến không gian & né vật cản
│
├── 03_DECIDE/                      # BÀI 3 – DECIDE (30đ, Camera + LiDAR + Ackermann)
│   ├── configs/                    # decide_config.json (luật xung đột & dung sai đỗ xe <=10cm, <=15°, >=3s)
│   └── src/                        # Sensor fusion, FSM giải quyết xung đột & đỗ xe Ackermann
│
├── 04_SIMULATOR/                   # Mô phỏng khép kín chạy 2 model ONNX thật (Lane + YOLO SEE)
│   ├── sim_sc_app.py
│   ├── sim_sc_app.html
│   └── demo_trajectory.jpg
│
├── 05_JETSON_DEPLOY/               # Triển khai lên Jetson Nano (JetPack 4.5.1 / TensorRT) & ghi log nộp BTC
│   ├── configs/                    # classes.txt, preprocess_config.json, runtime_params.json (chỉnh trong 5 phút thi)
│   ├── scripts/                    # build_trt_jetson.sh, export_trt_jetson.py, jetson_see_trt.py
│   ├── runtime/                    # Điểm chạy thống nhất Phiên A (SEE+SENSE) & Phiên B (DECIDE)
│   └── logs/                       # Nhật ký vận hành (Mục 8.6e) bàn giao sau mỗi lượt chạy
│
├── 06_PAPER_AND_DEFENSE/           # Hồ sơ khoa học: Technical Paper (20%) & Oral Defense (10%)
│   ├── paper/
│   ├── figures/
│   ├── slides/
│   └── videos/
│
├── JetsonRacer_SS2_SEE_SENSE_DECIDE/ # Mã triển khai SEE + SENSE + DECIDE để tích hợp và kiểm thử
└── Speed_Track/                    # Mã và dữ liệu Vòng 2 để tham chiếu LaneRoadOnly-Fast và driver
```

---

## 3. Lệnh thao tác nhanh

- **Chạy mô phỏng Smart City (2 model ONNX thật):**
  Nhấp đúp `run_sim_smart_city.cmd` hoặc chạy:
  ```powershell
  python 04_SIMULATOR\sim_sc_app.py --port 8768
  ```
- **Chạy benchmark toàn tuyến không cần giao diện (headless):**
  ```powershell
  python 04_SIMULATOR\sim_sc_app.py --headless --see-model yolov5nu_see_416_opset12.onnx
  ```
- **Mở công cụ xem/sửa nhãn SEE:**
  Mở trực tiếp `01_SEE\tools\label_tool.html` bằng trình duyệt (tự nạp `01_SEE\data\clean\manifest.js`).
