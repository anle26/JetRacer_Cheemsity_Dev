# Bài 3 – DECIDE: Hợp nhất cảm biến và điều khiển Ackermann (30 điểm Smart City / 20% chung cuộc)

## 1. Thang điểm & Yêu cầu đề thi (Mục 8.5)
Thi tại **Phiên B** trên sa bàn **Cấu hình B** (2 lượt, tối đa 5 phút/lượt; **bắt buộc dùng đồng thời Camera + LiDAR**):
- **Nút giao xung đột giữa biển báo và tình trạng làn đường:** 15 điểm
  - *Ví dụ:* Biển báo bắt buộc rẽ trái nhưng làn trái bị vật cản chặn kín.
  - *Chuỗi hành vi bắt buộc:* Nhận biết biển báo (Camera) → Kiểm tra thông thoáng làn (LiDAR + BEV) → Phát hiện xung đột → Dừng/giảm tốc an toàn → Chọn hướng thay thế khả thi → Tiếp tục hành trình.
- **Dừng đỗ tại khu vực quy định (Ackermann Auto-Parking):** 15 điểm
  - Toàn bộ thân xe nằm trong vạch giới hạn ô đỗ (giữa 2 vật cản mô phỏng xe đang đỗ).
  - Dừng hẳn tối thiểu **3.0 giây**.
  - Sai số tâm ô đỗ **≤ 10 cm**, độ lệch hướng **≤ 15°**.
  - Số lần chỉnh hướng (tiến/lùi) **≤ 3 lần**.

## 2. Nguyên tắc thiết kế kiến trúc
- **Layer 1 – Perception Sync:** Đồng bộ dữ liệu Camera (SEE + Lane BEV) và LiDAR 2D theo timestamp.
- **Layer 2 – Conflict Arbitrator:** Trước khi thực thi bất kỳ lệnh rẽ nào từ biển báo SEE, kiểm tra độ thông thoáng của nhánh mục tiêu bằng LiDAR + BEV. Nếu bị chặn → chuyển trạng thái `CONFLICT_STOP` → quét lại các nhánh còn lại theo độ ưu tiên an toàn (`FREE_STRAIGHT` / `FREE_OTHER_TURN`) và ghi log sự kiện xung đột.
- **Layer 3 – Ackermann Parking Controller:** Định vị khe đỗ trống giữa 2 vật cản bằng LiDAR + vạch kẻ Camera → sinh quỹ đạo tiến/lùi có bán kính quay tối thiểu $R_{\min} = L / \tan(\delta_{\max})$ → căn chỉnh thẳng trục → giữ phanh ≥ 3.5s (dư biên an toàn so với 3.0s).

## 3. Cấu trúc thư mục
- `configs/decide_config.json`: Tham số phát hiện xung đột, thông số hình học Ackermann & dung sai đỗ xe.
- `src/`: Mã nguồn hợp nhất cảm biến, FSM xử lý xung đột & điều khiển đỗ xe.
