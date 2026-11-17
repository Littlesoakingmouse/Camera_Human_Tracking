# Module bản đồ tòa nhà (`src/floor_map/`)

Module vẽ đường đi của từng người (Global ID) trên bản đồ toàn tòa nhà, và **đoán vị trí khi người đó không nằm trong camera nào**. Đầu vào là `frame_tracks.csv` của pipeline; module chạy sau pipeline và không thay đổi phần tracking.

Số liệu đánh giá: [FLOOR_MAP_EVAL.md](FLOOR_MAP_EVAL.md).

## Cách chạy (HDA)

```powershell
python -m src.floor_map.hda                       # một lần: data/maps/hda_building.json
python -m src.floor_map.run `
    --tracks benchmarks/runs/v3.0/pipeline/frame_tracks.csv `
    --hda-dataset data/benchmark/hda/dataset.json `
    --out outputs_floor_map --video
python -m benchmarks.eval_floor_map               # đánh giá trên ground truth HDA
python scripts/test_floor_map.py                  # test không cần model
```

| Đầu ra | Nội dung |
|---|---|
| `trajectories.csv` | Mỗi người, mỗi thời điểm: `state` (`observed` / `predicted` / `lost`), `x, y` (mét), `sx, sy` (độ lệch chuẩn), camera đang thấy, `segment` (đoạn liền mạch), `since_seen` (giây kể từ lần cuối thấy) |
| `camera_quality.csv` | Mỗi camera: tỉ lệ điểm chân rơi trên sàn, homography hợp lệ không, có được tin dùng không, diện tích vùng nhìn |
| `floor_<tầng>_trajectories.png` | Toàn bộ quỹ đạo: nét liền = camera thấy, nét đứt = dự đoán |
| `floor_map.mp4` | Video theo thời gian (0.5 s mỗi khung, phát 10 khung/s = nhanh gấp 5 lần), các tầng có dữ liệu đặt cạnh nhau. Chấm đặc = camera đang thấy; nét liền = đường đã đi trong 30 s; người mất dấu dưới 20 s: đám chấm các vị trí có thể + vòng 2σ (nếu < 6 m) + đuôi nét đứt đã làm mượt; mất dấu lâu hơn: chỉ vài chấm mờ |
| `prediction_clouds.npz` | Mẫu hạt của từng dòng dự đoán (để vẽ lại hoặc phân tích) |

## Kiến trúc

```text
frame_tracks.csv ──► add_times: thời gian chung = start_time + frame / fps (từng camera)
                 ──► localize: điểm chân → homography → (x, y) mét + hiệp phương sai
                 ──► build_world: lưới vùng đi được, cửa, vùng nhìn camera, độ tin cậy camera, điểm đến
                 ──► BuildingTracker: Kalman khi thấy, particle filter khi không thấy
                 ──► render: ảnh + video
```

| File | Vai trò |
|---|---|
| `building.py` | Định dạng chuẩn: tầng, tường, cửa, camera, homography, thời gian ghi hình; phép chiếu ảnh ↔ sàn, Jacobian, kiểm tra homography |
| `hda.py` | Chuyển bản đồ `.fig` và homography của HDA sang định dạng chuẩn |
| `grid.py` | Lưới vùng đi được, vùng nhìn camera, khoảng cách đi bộ (geodesic), suy ra cửa thiếu, điểm đến |
| `localize.py` | Điểm chân, xử lý box bị cắt mép, độ bất định theo mét, chất lượng hiệu chỉnh |
| `world.py` | Lắp ráp trạng thái chung của tòa nhà |
| `tracker.py` | Kalman + particle filter cho từng Global ID |
| `render.py` | Ảnh tổng hợp và video bản đồ |

## 1. Chuẩn hóa dữ liệu

**Định dạng chung** (`Building`): đơn vị mét, mỗi tầng một hệ trục X phải / Y lên. Camera có `floor`, `image_size`, `image_to_floor` (homography), `position`, `recording` (`start_time`, `fps`). File chuẩn được ghi ra `data/maps/` và không commit, vì là dữ liệu dẫn xuất từ HDA (giấy phép cấm phân phối lại).

**Từ HDA**, các điểm cần sửa hoặc bổ sung so với dữ liệu gốc:

| Vấn đề | Cách xử lý |
|---|---|
| Bản đồ vẽ chung tường với đồ đạc (lưới sàn lab màu xám nhạt, dãy bàn màu đỏ) | Chỉ lấy đường xanh và xám đậm làm tường |
| Lối đi vẽ bằng nét đứt xanh (ví dụ lối vào lab rộng 2.5 m giữa cam57 và cam58) | Coi là cửa, không phải tường |
| Tên file bản đồ: cam50–58, cam60 thuộc tầng 7; cam17–19, cam40, **cam59** thuộc tầng 8 | Gán tầng theo file `.fig` chứa camera |
| Homography tính theo ảnh gốc (cam60: 2560×1600) | `Camera.rescaled()` khi pipeline xử lý ảnh đã thu nhỏ |
| Không có FPS và giờ bắt đầu | Đọc từ đồng hồ in trên frame đầu và cuối: cam56–59 khoảng 2 FPS, **cam60 1 FPS**, cùng ngày 17/01/2012 |
| Bản đồ không có cầu thang, thang máy, lối ra | Chưa mô hình hóa việc chuyển tầng (xem Giới hạn) |

## 2. Định vị

**Điểm chân** là trung điểm cạnh dưới của box: chỉ điểm này nằm trên mặt sàn nên homography mới chiếu đúng.

**Box bị cắt mép dưới** (chân ra ngoài ảnh, rất phổ biến khi camera đặt gần): chiều cao thật được ước lượng từ bề rộng box và tỉ lệ người trung bình (rộng/cao ≈ 0.41 trên HDA):

```text
chiều_cao = max(h, w / 0.41)          chân_v = y + chiều_cao
```

**Độ bất định**: nhiễu pixel (10% bề rộng theo ngang, 5% chiều cao theo dọc; 25% nếu bị cắt mép) được chuyển sang mét qua Jacobian của homography, cộng thêm 0.15 m sai số hiệu chỉnh. Người ở xa camera, nơi một pixel ứng với nhiều centimet, tự động nhận độ bất định lớn hơn.

**Tự kiểm tra camera** (`camera_quality.csv`): một camera bị coi là không tin cậy, nên không dùng vị trí và không dùng thông tin âm của nó, khi:
- homography không hợp lệ về hình học: góc dưới ảnh chiếu ra sau đường chân trời, quá xa (trên 60 m), hoặc phần dưới ảnh nhìn thấy diện tích gần 0. Đây là trường hợp của **cam56**, có ma trận gần suy biến;
- hoặc dưới 60% điểm chân đầy đủ của camera rơi vào vùng đi được (**cam59** chỉ 42%).

## 3. Bản đồ dạng lưới

- **Vùng đi được**: tường được vẽ lên lưới 10 cm. Phần bên ngoài tòa nhà được tìm bằng cách đổ màu từ biên, sau khi tạm lấp các khe nhỏ hơn 1.2 m (cửa sổ vẽ nét đứt). Cửa bên trong vẫn mở vì chỉ tường thật chặn di chuyển.
- **Cửa bị thiếu trên bản vẽ**: nếu cùng một camera thấy một người bước thẳng (dưới 2.5 m trong 1 bước) từ vùng này sang một vùng không liên thông với nó, thì ở đó phải có lối đi. Khi có ít nhất 5 lần như vậy giữa cùng hai vùng, một lối rộng 1 m được mở ở điểm tường gần nhất. Trên HDA cách này tìm được một cửa ở (6.38, 4.11), nhờ đó tầng 7 trở thành một vùng liên thông.
- **Vùng nhìn của camera** = (ô chiếu vào trong ảnh **và** không bị tường che theo đường thẳng) **hoặc** (ô trong ảnh, gần nơi camera này đã từng phát hiện người). Vế sau cần thiết vì bản vẽ HDA lẫn tường thật với lan can và khung mở, nên chỉ dùng tầm nhìn hình học sẽ bỏ sót.
- **Điểm đến** (chỉ dùng cho `motion="goal"`): tâm vùng nhìn của mỗi camera (nơi chắc chắn có người qua lại), cộng các điểm rải đều trên sàn, tổng cộng 16 điểm mỗi tầng. Với mỗi điểm đến, khoảng cách đi bộ (đi vòng qua tường, qua cửa) tới mọi ô được tính trước.

## 4. Các camera "giao tiếp" qua một trạng thái chung

Mỗi Global ID có **một** trạng thái trên bản đồ, mọi camera cùng cập nhật vào đó.

**Khi có camera thấy người** (Kalman, trạng thái vị trí + vận tốc):
- Mọi camera thấy người ở cùng thời điểm đều cập nhật vào cùng bộ lọc, có trọng số theo độ bất định của từng phép đo.
- Phép đo nằm ngoài sàn quá 0.5 m bị bỏ (lỗi chiếu).
- Phép đo lệch quá xa dự đoán (Mahalanobis² > 13.8) bị loại. Sau 3 lần loại liên tiếp, bộ lọc khởi động lại tại phép đo mới và quỹ đạo được ngắt nét; đây thường là dấu hiệu ID bị nhầm.
- Vận tốc bị giới hạn ở 2 m/s.

**Khi không camera nào thấy** (sau 2 giây không có phép đo), particle filter 400 hạt:

1. **Di chuyển**: mặc định mỗi hạt đi với vận tốc ban đầu lấy từ Kalman, vận tốc thay đổi ngẫu nhiên (0.6 m/s mỗi giây) và bị giới hạn ở 2 m/s. Tùy chọn `motion="goal"`: mỗi hạt chọn một điểm đến (ưu tiên cùng hướng với vận tốc cuối), đi theo đường ngắn nhất qua cửa và dọc hành lang, 15% hạt đứng yên. Trên HDA mô hình có đích **kém chính xác hơn và quá tự tin hơn** mô hình ngẫu nhiên (xem [FLOOR_MAP_EVAL.md](FLOOR_MAP_EVAL.md)), nên không phải mặc định. Lý do khả dĩ: điểm đến chọn theo hình học, không theo nơi người thật hay đi.
2. **Không xuyên tường**: bước đi cắt qua tường thì bị chặn.
3. **Thông tin âm**: ở mỗi bước, mọi camera tin cậy đang ghi hình mà **không** thấy người này sẽ giảm trọng số các hạt nằm trong vùng nhìn của nó (nhân với 1 − 0.6). "Camera X nhìn hành lang này và người đó không ở đây."
4. **Lan tỏa**: mỗi bước, 8% số hạt được đặt lại ngẫu nhiên ở một ô **đi bộ tới được** kể từ lần cuối thấy (khoảng cách đi bộ ≤ 2 m/s × thời gian đã trôi qua). Khi không camera nào thu hẹp được vùng tìm kiếm, vùng nghi vấn nở ra đúng theo thời gian, thay vì tụ quanh một hướng đi đoán sai. Trên HDA, thành phần này nâng tỉ lệ vị trí thật nằm trong 2σ từ 0% lên khoảng 74% ở trường hợp khó nhất (xem [FLOOR_MAP_EVAL.md](FLOOR_MAP_EVAL.md)).
5. **Rải lại**: nếu mọi hạt đều bị bác bỏ, hạt được rải lại trên các ô đi bộ tới được, trừ vùng camera đang nhìn.
6. Sau 90 giây không thấy, trạng thái chuyển thành `lost`.

Vị trí dự đoán được báo là hạt gần trọng tâm nhất, để không bao giờ rơi vào tường, kèm độ lệch chuẩn của đám hạt. Khi bất kỳ camera nào thấy lại người đó, Kalman khởi động lại từ phép đo.

Mọi thành phần đều có cờ trong `TrackerConfig` (`motion`, `use_walls`, `use_negative`, `diffuse_rate`, …), truyền qua `--set`, ví dụ `--set use_negative=false`.

## 5. Giới hạn

- **Chuyển tầng**: bản đồ HDA không có cầu thang và thang máy. Một người sang tầng khác chỉ được nhận lại khi camera tầng đó thấy, nên không có dự đoán trong lúc chuyển.
- **Phụ thuộc chất lượng ID**: nếu tracker gán nhầm hai người vào một GID, module vẽ một quỹ đạo "nhảy". Bộ lọc giảm thiểu bằng loại phép đo và ngắt nét, nhưng không sửa được ID.
- **HDA phủ camera thưa** và chỉ 1–2 FPS: dự đoán trên quãng dài (hàng chục mét giữa hai camera) có độ bất định lớn; đây là giới hạn của thông tin, không riêng của mô hình.
- **Chưa chạy online**: module xử lý sau khi pipeline chạy xong. Thuật toán chạy tuần tự theo thời gian nên chuyển sang realtime được, nhưng chưa làm.
