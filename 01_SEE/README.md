# Bài 1 – SEE: Nhận thức môi trường giao thông (35 điểm Smart City / 25% chung cuộc)

## 1. Yêu cầu đề thi (Mục 8.3)
- **Bám làn liên tục & đúng thứ tự điểm dừng:** 12 điểm (tái sử dụng `Speed_Track/models/lane_road_only_fast.onnx`).
- **Nhận diện & tuân thủ 7 loại biển báo:** 13 điểm (`sign_stop`, `sign_speed_limit`, `sign_turn_left`, `sign_turn_right`, `sign_go_straight`, `sign_no_entry`, `sign_pedestrian`).
- **Tuân thủ đèn tín hiệu giao thông:** 6 điểm (`tl_red`, `tl_yellow`, `tl_green` — *vượt đèn đỏ hủy toàn bộ lượt chạy*).
- **Dừng đúng vạch dừng:** 4 điểm.
- **Yêu cầu kỹ thuật:** Khử biến dạng quang học fisheye 160° và hiệu chỉnh màu (`00_docs_and_maps/preprocess_config.json`).

## 2. Pipeline dữ liệu & huấn luyện
1. **Tiền xử lý (khử hồng IMX219 + khử méo fisheye):**
   ```powershell
   python 01_SEE\tools\preprocess_see_data.py
   ```
2. **Duyệt / chỉnh sửa nhãn 10 lớp (Hướng A):**
   Mở `01_SEE\tools\label_tool.html` trong trình duyệt, nhấn phím `R` để so sánh ảnh gốc/ảnh đã khử méo.
3. **Tự động gắn nhãn (nếu bổ sung session mới có biển STOP / đèn giao thông / người đi bộ):**
   ```powershell
   python 01_SEE\tools\auto_label_see.py
   ```
4. **Chia train/val chống rò rỉ theo session & đóng gói zip Colab:**
   ```powershell
   python 01_SEE\tools\prepare_yolo_split.py
   ```
5. **Huấn luyện & xuất ONNX:**
   Dùng `01_SEE\training\train_see_colab.ipynb` trên Google Colab (T4 GPU) hoặc chạy local `python 01_SEE\training\train_see.py`.

## 3. Kết quả hiện tại (4 lớp biển báo đã thu thập)
| Model (`416×416`) | Val Precision | Val Recall | Val mAP50 | Val mAP50-95 | Closed-loop Sim (7 biển) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`yolov5nu` (Khuyên dùng)** | **0.9729** | 0.9089 | 0.9338 | **0.7171** | **100% (7/7 biển, 0.3% ra biên, 38.5s)** |
| **`yolov8n`** | 0.9687 | **0.9150** | 0.9350 | 0.7008 | **100% (7/7 biển, 0.3% ra biên, 41.7s)** |
| `yolo11n` | 0.9506 | 0.9070 | **0.9439** | 0.6688 | Hay nhận nhầm viền đỏ thành `sign_no_entry` |

## 4. Việc cần làm tiếp cho Bài 1 – SEE
- Thu bổ sung dữ liệu các lớp còn thiếu trên sa bàn thực tế: `sign_stop`, `sign_speed_limit`, `sign_pedestrian`, `tl_red`, `tl_yellow`, `tl_green` và vạch dừng.
- Xuất ONNX `opset=11` (`ir_version <= 6`) cho JetPack 4.5.1 / TensorRT 7.1.3 trước khi niêm phong lên xe.
