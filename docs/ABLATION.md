# Ablation

> Sinh bởi `python -m benchmarks.ablation`. Cột FPS chỉ có ý nghĩa với biến thể phải chạy lại model; biến thể ghi `cache` dùng lại kết quả detection/ReID nên thời gian không so sánh được.

## Ablation v4.0

Mỗi dòng bỏ **một** thay đổi của v4.0 khỏi config phát hành; mọi thứ khác giữ nguyên. Dữ liệu: HDA cam56–cam60.

| Biến thể | MTMC IDF1 | MTMC HOTA | HOTA/camera | MOTA/camera | IDF1/camera | IDSW | GID dự đoán | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4.0 đầy đủ | 63.4 | 56.2 | 57.7 | 73.3 | 67.0 | 200 | 71 | cache |
| Bỏ cả ba thay đổi (= ghép của v3.0) | 59.0 (-4.4) | 53.7 | 55.4 | 72.7 | 61.4 | 229 | 130 | cache |
| Không khử độ lệch camera (ngưỡng 0.70 như v3.0) | 63.4 (-0.0) | 56.4 | 57.6 | 73.2 | 66.7 | 203 | 105 | cache |
| Mỗi camera tối đa 1 CID trong một GID (như v3.0) | 60.0 (-3.4) | 53.9 | 55.4 | 72.7 | 61.4 | 229 | 98 | cache |
| Không dùng mạng camera | 62.3 (-1.2) | 55.1 | 57.8 | 73.3 | 67.2 | 199 | 71 | cache |
| Mạng camera chỉ đồng bộ đồng hồ (không cấm, không bonus) | 62.3 (-1.2) | 55.1 | 57.8 | 73.3 | 67.2 | 199 | 71 | cache |
| Mạng camera chỉ cấm cặp không thể (không bonus) | 62.2 (-1.2) | 55.0 | 57.7 | 73.3 | 67.0 | 200 | 72 | cache |

Số trong ngoặc là chênh lệch MTMC IDF1 so với v4.0 đầy đủ: âm nghĩa là thay đổi bị bỏ có ích. Phân tích từng dòng nằm ở [CHANGELOG.md](CHANGELOG.md#v40-nhánh-versionv40).

## Ablation v3.0

Mỗi dòng bỏ **một** thay đổi của v3.0 khỏi config phát hành; mọi thứ khác giữ nguyên. Dữ liệu: HDA cam56–cam60.

| Biến thể | MTMC IDF1 | MTMC HOTA | HOTA/camera | MOTA/camera | IDF1/camera | IDSW | GID dự đoán | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3.0 đầy đủ | 59.0 | 53.7 | 55.4 | 72.7 | 61.4 | 229 | 130 | 81.6 |
| ByteTrack thay BoT-SORT + OSNet | 45.3 (-13.7) | 41.5 | 43.6 | 54.1 | 49.5 | 322 | 145 | 83.5 |
| Không ghi bù frame đầu của track | 59.9 (+0.9) | 53.3 | 53.1 | 67.7 | 60.1 | 211 | 118 | 81.3 |
| Lấy mẫu ReID mỗi 5 frame (như v2.x) | 53.7 (-5.2) | 50.9 | 54.4 | 72.3 | 59.2 | 244 | 157 | 82.0 |
| Không motion link trong camera | 59.7 (+0.7) | 54.0 | 55.3 | 72.2 | 61.4 | 241 | 136 | cache |
| Không lọc tracklet ngắn | 58.1 (-0.9) | 53.4 | 55.5 | 73.7 | 61.3 | 275 | 161 | cache |
| Lọc tracklet < 10 frame (thay vì 5) | 60.6 (+1.6) | 53.5 | 52.4 | 64.0 | 58.5 | 163 | 89 | cache |
| Hungarian từng cặp camera thay phân cụm | 58.0 (-1.0) | 51.4 | 55.4 | 72.7 | 61.4 | 229 | 71 | cache |
| Descriptor trung bình thay so khớp tập-với-tập | 55.0 (-4.0) | 50.4 | 55.4 | 72.7 | 61.4 | 229 | 89 | cache |

Số trong ngoặc là chênh lệch MTMC IDF1 so với v3.0 đầy đủ: âm nghĩa là thay đổi bị bỏ có ích. Phân tích từng dòng nằm ở [CHANGELOG.md](CHANGELOG.md#v30-nhánh-versionv30).
