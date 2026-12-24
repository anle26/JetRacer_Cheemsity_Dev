# Fine-tune Model 1 (`LaneRoadOnly-Fast`) cho Sa bàn B Smart City (Phương án 2)

Bộ công cụ giúp huấn luyện lại Model 1 (53K params, ~8ms trên Jetson Nano) cho đúng màu đường xám Smart City và **chống tô xanh nhầm vào vùng trắng ngoài đường (vùng khuyết chữ L), viền cam/đỏ và 3 đảo xanh**.

---

## Quy trình 4 bước (~20 phút)

### Bước 1 — Chụp ~100–150 ảnh trên sa bàn B
Trên Jetson, mở giao diện `SmartCity UI` (hoặc đặt xe chạy chậm) rồi bấm **`CHUP 1 ANH`** (lưu tự động vào `~/Cheemsity_JetsonRacer_SS2_SC/data/smart_city_snaps/raw_*.jpg`), tập trung đủ 4 góc quan trọng:
1. **40 ảnh hướng thẳng vào vùng trắng khuyết chữ L** (vùng khoanh xanh lá) ở nhiều khoảng cách gần/xa.
2. **30 ảnh quay quanh 3 đảo xanh lá** và các góc cua 90° hẹp.
3. **30 ảnh đi qua vạch trắng crosswalk** tại ngã tư / ngã ba.
4. **20–40 ảnh góc ngược sáng / bóng đèn phản chiếu** trên mặt đường.

Copy thư mục ảnh `raw_*.jpg` đó về PC (ví dụ `D:\ViVu\JetsonRacer_2\01_SEE\road_finetune\raw_sabanB\`).

---

### Bước 2 — Tự động sinh Pre-label (dùng Model hiện tại + Road Barrier Guard)
Mở PowerShell tại `D:\ViVu\JetsonRacer_2`:
```powershell
python 01_SEE/road_finetune/auto_prelabel_road.py `
  --input 01_SEE/road_finetune/raw_sabanB `
  --include-existing 120 `
  --out 01_SEE/road_finetune/dataset_sc_road
```
*(Nếu muốn test thử ngay với 120 ảnh Smart City có sẵn mà chưa cần ảnh mới, bỏ dòng `--input ...` đi là chạy được ngay.)*

---

### Bước 3 — Duyệt & sửa nhanh mask trên trình duyệt (~5 phút)
```powershell
python 01_SEE/road_finetune/review_road_masks.py --data 01_SEE/road_finetune/dataset_sc_road --port 8765
```
Mở trình duyệt tại `http://127.0.0.1:8765`:
- **Chuột TRÁI:** tô xanh thêm mặt đường (đảm bảo vạch trắng crosswalk bên trong đường được tô xanh liền mạch).
- **Chuột PHẢI:** xóa sạch phần bị lem sang vùng trắng ngoài đường, viền cam/đỏ hoặc đảo xanh.
- **`S` hoặc `Space`:** lưu mask & tự động sang ảnh kế tiếp.

Duyệt xong, chạy lệnh đóng gói 1 file `.zip` (giữ nguyên toàn bộ mask bạn đã sửa tay và tự trộn thêm 250 ảnh Speed Track):
```powershell
python 01_SEE/road_finetune/auto_prelabel_road.py --out 01_SEE/road_finetune/dataset_sc_road --pack-only
```

---

### Bước 4 — Train 3 phút trên Google Colab & đưa lên Jetson Nano
1. Mở [train_road_smartcity_colab.ipynb](train_road_smartcity_colab.ipynb) trên Google Colab (chọn **Runtime -> Change runtime type -> T4 GPU**).
2. Upload 2 file: `smartcity_road_dataset.zip` và `train_road_smartcity.py`, rồi bấm **Run all** (~2–3 phút).
3. Tải `lane_road_only_fast.onnx` về PC và **chép đè** vào:
   ```
   D:\ViVu\JetsonRacer_2\JetsonRacer_SS2_SEE_SENSE_DECIDE\models\lane_road_only_fast.onnx
   ```
4. Push Git từ PC → pull lên Jetson → **xóa file `.engine` cũ 1 lần duy nhất** để Jetson build engine mới (~40 giây):
   ```bash
   cd ~/Cheemsity_JetsonRacer_SS2_SC
   git fetch origin && git reset --hard origin/main
   rm -f models/lane_road_only_fast.engine
   ```
   *(Lưu ý: `SmartCityRoadGuard` vẫn giữ bật làm lớp bảo vệ cứng thứ 2 bên ngoài model mới!)*
