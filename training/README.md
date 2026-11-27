# Fine-tune OSNet-AIN trên HDA và train trên Kaggle

Code này hiện thực tab "Kế hoạch refine OSNet" của báo cáo dự án: fine-tune OSNet-AIN trên HDA chia 2 fold theo người, kèm augmentation mô phỏng ảnh chất lượng thấp. Kiến trúc giữ nguyên, nên weight sau khi train thay thẳng vào pipeline mà không đổi tốc độ.

## Các file

| File | Chạy ở đâu | Việc |
|---|---|---|
| `training/prepare_reid_hda.py` | Máy của bạn (cần HDA gốc) | Trích 19 104 crop, chia fold, tạo `data/kaggle/hda-reid-data.zip` |
| `training/make_kaggle_bundle.py` | Máy của bạn | Đóng gói code + weight khởi đầu thành `data/kaggle/hda-reid-code.zip`, tạo notebook `data/kaggle/kaggle_train_reid.ipynb` |
| `training/reid_train/train.py` | Kaggle (hoặc máy có GPU) | Huấn luyện, chọn epoch theo tập kiểm định, đánh giá trước/sau |
| `training/reid_train/data.py` | | Đọc dữ liệu, augmentation ảnh xấu, sampler P×K ưu tiên khác camera |
| `training/reid_train/model.py`, `losses.py`, `evaluate.py` | | OSNet-AIN của project, loss ID + triplet, chỉ số rank-1 / mAP |

## Bước 1. Chuẩn bị trên máy (một lần)

```powershell
python training/prepare_reid_hda.py --hda-root ../HDA_Dataset_V1.3
python training/make_kaggle_bundle.py
```

Kết quả trong `data/kaggle/`:

| File | Dung lượng | Nội dung |
|---|---|---|
| `hda-reid-data.zip` | khoảng 165 MB | `images/` (crop cao tối đa 256 px), `meta.csv`, `folds.json` |
| `hda-reid-code.zip` | khoảng 16 MB | code train, định nghĩa OSNet, weight `osnet_ain_x1_0.pth` |
| `kaggle_train_reid.ipynb` | | notebook chạy toàn bộ |

Chia fold (ghi cố định trong `folds.json`):

| | Fold A | Fold B |
|---|---|---|
| Người | 41 | 42 |
| Crop | 9 461 | 9 643 |
| Người ở ≥ 2 camera | 32 | 31 |
| Người có trong benchmark cam56–60 | 33 | 33 |

Khoảng 20% người của fold train được tách ra làm tập kiểm định để chọn epoch; fold còn lại chỉ dùng để chấm.

## Bước 2. Tạo hai dataset riêng tư trên Kaggle

1. Vào kaggle.com → **Datasets** → **New Dataset**.
2. Kéo thả `hda-reid-data.zip`, đặt tên `hda-reid-data`, chọn **Private**, bấm **Create**. Kaggle tự giải nén file zip.
3. Lặp lại với `hda-reid-code.zip`, tên `hda-reid-code`, **Private**.

> **Bắt buộc để Private.** Giấy phép HDA chỉ cho người đã ký dùng, cấm phân phối lại và yêu cầu ngăn người khác truy cập. Không chia sẻ hai dataset này, không công khai notebook có output chứa ảnh.

## Bước 3. Tạo notebook

1. **Code** → **New Notebook** → menu **File** → **Import Notebook** → chọn `kaggle_train_reid.ipynb`.
2. Panel bên phải → **Add Input** → **Your Work / Datasets** → thêm `hda-reid-data` và `hda-reid-code`.
3. **Settings** → **Accelerator**: `GPU T4 x2` hoặc `GPU P100`. Lần đầu dùng GPU, Kaggle yêu cầu xác minh số điện thoại. Không cần bật Internet.
4. Chạy thử ô đầu tiên: phải in ra đường dẫn dữ liệu, khoảng 19 104 ảnh và tên GPU.

## Bước 4. Train

Notebook có sẵn các ô theo thứ tự:

| Ô | Việc | Thời gian (ước tính, chưa đo trên Kaggle) |
|---|---|---|
| Fold A | Train trên fold A, chấm trên fold B | 30–60 phút |
| Fold B | Ngược lại | 30–60 phút |
| Tổng hợp | Bảng rank-1 / mAP trước và sau, ở ảnh gốc, ≤ 64 px, ≤ 32 px | vài giây |
| Model cuối | Train trên cả 83 người với số epoch hai fold đã chọn, xuất `osnet_ain_hda_finetuned.pth` | 30–60 phút |

Hai cách chạy:
- **Tương tác:** bấm **Run All**, giữ tab mở. Phiên Kaggle tối đa 12 giờ.
- **Chạy nền (khuyên dùng):** **Save Version** → **Save & Run All (Commit)**. Có thể đóng trình duyệt; kết quả nằm trong tab **Output** của phiên bản đó.

Nên để mặc định `EPOCHS = 60`; code tự dừng sớm khi mAP trên tập kiểm định không tăng sau 4 lần đánh giá (20 epoch).

### Trộn thêm một bộ ReID lớn (khuyên dùng)

Với 41 người mỗi fold, trộn thêm một bộ lớn giúp model không quên kiến thức chung. Thêm bộ đó làm input của notebook rồi đặt biến `EXTRA` trong ô thứ ba:

```python
EXTRA = 'market:/kaggle/input/<tên-dataset>/.../bounding_box_train'   # định dạng Market-1501
EXTRA = 'msmt17:/kaggle/input/<tên-dataset>/MSMT17_V1'                 # định dạng MSMT17 (list_train.txt + train/)
```

Mỗi batch khi đó gồm một nửa HDA, một nửa bộ lớn, mỗi bộ có đầu phân loại riêng. Các bộ này chỉ dùng cho nghiên cứu; kiểm tra điều khoản của bản bạn tải.

### Tham số hay chỉnh

| Tham số | Mặc định | Khi nào đổi |
|---|---|---|
| `--epochs` | 60 | Giảm để thử nhanh |
| `--freeze-epochs` | 5 | Số epoch đầu chỉ train lớp embedding |
| `--lr` | 3.5e-4 | Giảm còn 1e-4 nếu mAP kiểm định giảm ngay từ đầu |
| `--p`, `--k` | 16, 4 | Hết bộ nhớ GPU thì giảm `--p` |
| `--no-augment` | tắt | Bật để đo riêng tác dụng của augmentation (ablation) |

## Bước 5. Đọc kết quả và chấp nhận model

Ô tổng hợp in bảng dạng:

```
fold resolution R1 before R1 after mAP before mAP after epoch
A      original      49.8     ...       23.5      ...      ...
```

- **"before"** là OSNet-AIN hiện tại, **"after"** là model đã fine-tune, đều đo trên người của fold chấm, tức là người model chưa từng thấy.
- **Chỉ chấp nhận** khi mAP tăng ở **cả hai fold**, kể cả ở ≤ 32 px (tiêu chí trong kế hoạch).
- Chạy thử 60 vòng lặp trên máy (RTX 3050), mAP fold B đã tăng từ 23.5 lên 25.2. Đây chỉ là kiểm tra code chạy đúng, chưa phải kết quả train thật.

Tải về từ tab Output: `osnet_ain_hda_finetuned.pth` (model cuối) và `reid_runs.zip` (log, `results.json`, weight của từng fold).

## Bước 6. Dùng weight mới trong pipeline

1. Chép `osnet_ain_hda_finetuned.pth` vào `models/reid/`.
2. Trong `configs/config.yaml` đổi `reid.model_path: models/reid/osnet_ain_hda_finetuned.pth` (giữ `architecture: osnet_ain_x1_0`).
3. Chạy pipeline như cũ. Weight xuất ra cho embedding trùng khớp với pipeline (đã kiểm tra: cosine 0.99999999 giữa code train và `src/reid.py`).
4. Embedding thay đổi nên các ngưỡng ghép (0.70 liên camera, 0.78 trong camera) có thể cần chỉnh lại; dùng cache của benchmark để thử nhanh.

**Lưu ý khi chấm benchmark:** model cuối đã được train trên cả 83 người của HDA, nên **không** dùng nó để báo cáo điểm benchmark HDA (đã thấy trước đáp án). Điểm trung thực là kết quả của hai fold; muốn đo MTMC IDF1 toàn pipeline thì dùng weight của fold A và chỉ chấm người của fold B (bước 7 của kế hoạch, cần thêm tùy chọn lọc người vào `benchmarks/run_benchmark.py`).

## Chạy không cần Kaggle

Máy có GPU chạy thẳng:

```powershell
python -m training.reid_train.train --data data/reid_hda --fold train_A_eval_B --weights models/reid/osnet_ain_x1_0.pth --out runs/reid/A
```

## Train chỉ trên MSMT17, giữ HDA để test

`training/reid_train/train_msmt17.py` train OSNet-AIN **chỉ trên MSMT17**. Không ảnh HDA nào được dùng để train hay để chọn epoch, nên benchmark HDA (cả chấm ReID lẫn MTMC IDF1 toàn pipeline) vẫn là bài test công bằng. Không dùng `osnet_ain_hda_finetuned.pth`.

| Tập | Vai trò |
|---|---|
| MSMT17 `list_train.txt` + `list_val.txt`, trừ 100 người | Train (941 người, khoảng 29 400 ảnh) |
| 100 người MSMT17 giữ lại (có ở ≥ 2 camera) | Chọn epoch (`best.pth`). Giữ lại cả người, vì `list_val.txt` chỉ là ảnh khác của người đã train |
| HDA, cả 83 người (`--hda data/reid_hda`) | Chỉ chấm trước và sau khi train, ở ảnh gốc, ≤ 64 px, ≤ 32 px |
| MSMT17 query/gallery chính thức (`--test`) | Chấm chuẩn MSMT17 (3 060 người chưa thấy; 11 659 query, 82 161 gallery) |

### Chọn weight khởi đầu

Weight hiện tại của pipeline `models/reid/osnet_ain_x1_0.pth` có classifier **4 101 lớp**: torchreid đã train nó trên **toàn bộ MSMT17, kể cả người của tập test**. Chạy thử cho thấy mAP trên 100 người giữ lại đã là 99.1% trước khi train, nên với weight này:

- tập giữ lại không chọn được epoch (đã bão hòa), và điểm MSMT17 test bị lạc quan (script in cảnh báo, ghi `msmt17_test_contaminated: true`);
- điểm HDA vẫn công bằng, vì model chưa từng thấy HDA.

**Nên xuất phát từ weight ImageNet** của OSNet-AIN (`osnet_ain_x1_0_imagenet.pth` trong model zoo của torchreid, tự tải về `models/reid/`). Khi đó mọi điểm đều trung thực. `--weights none` khởi tạo ngẫu nhiên, yếu hơn nhiều với 32 nghìn ảnh.

### Chạy

```powershell
# Kiểm tra code chạy (vài phút)
python -m training.reid_train.train_msmt17 --msmt17 ../MSMT17_V1 --weights models/reid/osnet_ain_x1_0.pth --hda data/reid_hda --out runs/reid/msmt17_smoke --epochs 1 --max-iters 30

# Train thật từ ImageNet, chấm MSMT17 test ở cuối
python -m training.reid_train.train_msmt17 --msmt17 ../MSMT17_V1 --weights models/reid/osnet_ain_x1_0_imagenet.pth --hda data/reid_hda --out runs/reid/msmt17_imagenet --epochs 120 --freeze-epochs 0 --test
```

Từ ImageNet nên đặt `--freeze-epochs 0` (backbone chưa biết gì về ReID, không nên đóng băng) và nhiều epoch hơn (mỗi epoch khoảng 460 vòng lặp; dừng sớm khi mAP người giữ lại không tăng sau 4 lần đánh giá). Augmentation ảnh xấu (cắt thân, độ phân giải thấp, JPEG, mờ) bật mặc định, vì đó là điều kiện của HDA; `--no-augment` để đo riêng tác dụng của nó.

Kết quả in cuối và lưu trong `results.json`:

```
             MSMT17 held-out: rank-1  ... -> ... | mAP ... -> ...
                HDA original: rank-1  41.9 -> ... | mAP  15.8 -> ...
                 HDA <= 64px: ...
                 HDA <= 32px: rank-1  27.8 -> ... | mAP   8.7 -> ...
```

Mốc so sánh trên HDA là model hiện tại của pipeline (41.9 / 15.8 ở ảnh gốc). Chỉ thay model khi HDA tăng ở cả ba độ phân giải. Sau đó chạy benchmark toàn pipeline với `reid.model_path` mới; đây là điểm MTMC IDF1 trung thực.

**Trên Kaggle:** `make_kaggle_bundle.py` đã đưa `train_msmt17.py` vào gói code. Tải MSMT17 lên thành dataset **Private** (giấy phép MSMT17 chỉ cấp theo yêu cầu, không phân phối lại) và gọi script như trên với đường dẫn `/kaggle/input/...`.

**Đã sửa lỗi:** `load_msmt17` trước đây lấy nhầm số thứ tự ảnh (trường thứ 2 trong tên `0000_045_12_...`) làm camera; camera là trường thứ 3. Lỗi này làm sampler "ưu tiên khác camera" và việc loại ảnh cùng camera khi chấm hoạt động sai, kể cả khi dùng `--extra msmt17:` với `train.py`.
