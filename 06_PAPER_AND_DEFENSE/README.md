# Hồ sơ Khoa học Vòng Chung kết: Technical Paper (20%) & Oral Defense (10%)

## 1. Technical Paper — Hạn nộp: 23:59 ngày 20/12/2026 (`paper/`, `figures/`, `videos/`)
- **Định dạng:** PDF chuẩn IEEE rút gọn, độ dài **6 – 8 trang** (không tính References & Appendix).
- **Nộp kèm:** Video minh họa (`videos/`), mã nguồn & nhật ký vận hành (`05_JETSON_DEPLOY/logs/`).
- **Đề mục bắt buộc (Mục 8.7):**
  1. `Introduction`
  2. `Related Work`
  3. `Method` (kiến trúc Dual-Model Lane + YOLO SEE, hiệu chỉnh ống kính fisheye 160° + khử hồng IMX219, hợp nhất LiDAR–Camera cho SENSE & DECIDE, điều khiển Ackermann)
  4. `Experimental Setup` (chia tập theo session chống rò rỉ dữ liệu, cấu hình Jetson Nano TensorRT FP16, mô phỏng khép kín)
  5. `Results` (bảng so sánh `yolov5nu` vs `yolov8n` vs `yolo11n`, ablation khử méo fisheye, latency/FPS, kết quả mô phỏng & thực nghiệm sa bàn)
  6. `Discussion` (giải thích vì sao `yolo11n` có mAP50 cao nhưng lại nhận nhầm viền đỏ thành `sign_no_entry` khi chạy closed-loop)
  7. `Limitation`
  8. `References` (trích dẫn thật, kiểm chứng được)

## 2. Oral Defense — Ngày thi: 27/12/2026 (`slides/`)
- **Thời lượng:** Tối đa **06 phút trình bày + 06 phút Q&A** (tổng 12 phút).
- **Thang chấm 100 điểm (quy đổi 10% chung cuộc):**
  - Trình bày vấn đề & phương pháp: 25đ
  - Phân tích kết quả & minh chứng thực nghiệm từ log/số liệu: 25đ
  - Chất lượng phản biện (Q&A): 30đ
  - Hiểu biết hệ thống & đóng góp từng thành viên: 10đ
  - Slide, thời lượng & tác phong: 10đ
