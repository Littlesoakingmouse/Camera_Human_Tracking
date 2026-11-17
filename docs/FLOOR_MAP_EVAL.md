# Đánh giá module bản đồ (HDA, ground truth)

> Sinh bởi `python -m benchmarks.eval_floor_map`. Đầu vào là box và danh tính ground truth của HDA cam56–60, nên số liệu đo riêng module bản đồ, không lẫn lỗi ghép ID của tracker. Phương pháp ở [FLOOR_MAP.md](FLOOR_MAP.md).

## A. Tìm điểm chân khi box bị cắt mép dưới

| phần bị cắt | cách tìm chân | sai số trung vị (m) | sai số p90 (m) | số box |
|---|---|---|---|---|
| 20 % | đáy box (cũ) | 0.8 | 1.84 | 1765 |
| 20 % | ước lượng từ bề rộng | 0.49 | 1.2 | 1765 |
| 35 % | đáy box (cũ) | 1.59 | 3.58 | 1765 |
| 35 % | ước lượng từ bề rộng | 0.49 | 1.46 | 1765 |
| 50 % | đáy box (cũ) | 2.6 | 5.8 | 1765 |
| 50 % | ước lượng từ bề rộng | 0.49 | 1.49 | 1765 |

## B. Dự đoán vị trí khi người ở ngoài mọi camera còn lại

Chỉ chấm các lần dự đoán cùng tầng với vị trí thật. *Đã sang tầng khác*: người được thấy lần cuối ở tầng 8 (cam59) rồi xuất hiện ở tầng 7; bản đồ HDA không có cầu thang nên không dự đoán được, và không được tính vào sai số. *Quá 90 s*: đã chuyển sang trạng thái `lost`.

| camera bị che | phương pháp | số lần đo | đã sang tầng khác | quá 90 s (lost) | sai số trung vị (m) | trong 2 m | trong 2σ |
|---|---|---|---|---|---|---|---|
| cam57 | giữ vị trí cuối cùng | 137 | 0 | 0 | 0.72 | 93 % | - |
| cam57 | đi ngẫu nhiên, không tường, không thông tin âm | 137 | 0 | 0 | 1.07 | 86 % | 97 % |
| cam57 | đi ngẫu nhiên + tường, không thông tin âm | 137 | 0 | 0 | 1.02 | 87 % | 97 % |
| cam57 | đi ngẫu nhiên + tường + thông tin âm, không lan tỏa | 137 | 0 | 0 | 0.68 | 90 % | 96 % |
| cam57 | **mặc định**: đi ngẫu nhiên + tường + thông tin âm + lan tỏa | 137 | 0 | 0 | 0.9 | 80 % | 96 % |
| cam57 | đi có đích + tường + thông tin âm + lan tỏa | 137 | 0 | 0 | 1.61 | 61 % | 91 % |
| cam58 | giữ vị trí cuối cùng | 22 | 10 | 0 | 1.15 | 86 % | - |
| cam58 | đi ngẫu nhiên, không tường, không thông tin âm | 22 | 10 | 0 | 1.43 | 73 % | 100 % |
| cam58 | đi ngẫu nhiên + tường, không thông tin âm | 22 | 10 | 0 | 2.11 | 50 % | 100 % |
| cam58 | đi ngẫu nhiên + tường + thông tin âm, không lan tỏa | 22 | 10 | 0 | 1.81 | 68 % | 100 % |
| cam58 | **mặc định**: đi ngẫu nhiên + tường + thông tin âm + lan tỏa | 22 | 10 | 0 | 2.19 | 45 % | 100 % |
| cam58 | đi có đích + tường + thông tin âm + lan tỏa | 22 | 10 | 0 | 2.05 | 45 % | 100 % |
| cam60 | giữ vị trí cuối cùng | 149 | 36 | 0 | 13.25 | 0 % | - |
| cam60 | đi ngẫu nhiên, không tường, không thông tin âm | 149 | 36 | 0 | 9.4 | 0 % | 100 % |
| cam60 | đi ngẫu nhiên + tường, không thông tin âm | 149 | 36 | 0 | 9.3 | 0 % | 87 % |
| cam60 | đi ngẫu nhiên + tường + thông tin âm, không lan tỏa | 149 | 36 | 0 | 14.72 | 0 % | 0 % |
| cam60 | **mặc định**: đi ngẫu nhiên + tường + thông tin âm + lan tỏa | 149 | 36 | 0 | 9.04 | 0 % | 99 % |
| cam60 | đi có đích + tường + thông tin âm + lan tỏa | 149 | 36 | 0 | 9.43 | 0 % | 74 % |
