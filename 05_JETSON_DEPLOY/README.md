# Triển khai lên Jetson Nano & Quản lý Nhật ký vận hành (Mục 8.6 & 8.11)

Thư mục này chứa toàn bộ gói triển khai độc lập để copy thẳng lên **NVIDIA Jetson Nano** (JetPack 4.5.1 / Python 3.6 / TensorRT 7.1.3) trong phòng Shared Lab.

## 1. Cấu trúc triển khai
- `configs/`
  - `classes.txt`: Danh sách 10 lớp SEE (Hướng A).
  - `preprocess_config.json`: Thông số khử hồng IMX219 + khử méo fisheye 160° (dùng chung lúc train & lúc chạy thật).
  - `runtime_params.json`: **Tập tham số vận hành duy nhất được phép tinh chỉnh trong 5 phút sau khi bốc thăm kịch bản** (theo Mục 8.6d & 8.11c — tuyệt đối không sửa code hay đổi trọng số model sau khi niêm phong!).
- `scripts/`
  - `export_trt_jetson.py` & `build_trt_jetson.sh`: Convert ONNX sang TensorRT FP16 `.engine` trực tiếp trên Jetson Nano.
  - `jetson_see_trt.py`: Module suy luận TensorRT FP16 + tiền xử lý camera + temporal voting cho Bài 1 – SEE.
- `runtime/`: Chứa chương trình chạy thống nhất cho **Phiên A (SEE + SENSE)** và **Phiên B (DECIDE)**.
- `logs/`: Lưu file nhật ký vận hành (timestamp liên tục của Camera, LiDAR, quyết định FSM, lệnh servo/throttle) để **bàn giao ngay cho tổ kỹ thuật sau mỗi lượt chạy** (Mục 8.6e & 8.11g).

## 2. Lưu ý tương thích phần cứng Shared Lab (JetPack 4.5.1)
- TensorRT 7.1.3 yêu cầu ONNX `opset=11` và `ir_version <= 6`.
- Tránh phụ thuộc `pycuda` nếu chưa cài sẵn trên ảnh đĩa Lab (có thể dùng wrapper `libcuda.so` tương tự `Speed_Track/src/jetracer_baseline/perception/trt_engine.py`).
- Luôn kiểm tra trước giờ thi: tình trạng Camera CSI, cổng LiDAR, mức pin, độ trễ suy luận 2 model và khả năng ghi log vào `logs/`.
