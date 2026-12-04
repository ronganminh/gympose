# Gym Pose Recognition (NGHI / POSE / TAP)

Nhận diện trạng thái trong video gym: **NGHI** (nghỉ / nói chuyện), **POSE** (tạo dáng khoe cơ),
**TAP** (đang tập).

Pipeline: `YOLOv8n-pose` (imgsz 384) → 269 đặc trưng / cửa sổ 60 frame → `HistGradientBoosting`
→ timeline **NGHI / POSE / TAP / KHONG_RO** → cắt clip theo nhãn, hoặc video gắn nhãn + khung xương.

## Cấu trúc

```
gympose/
  config.py            đường dẫn, hằng số (cửa sổ, ngưỡng KHONG_RO, chỉ số COCO)
  pose_features.py     CỐT LÕI: trích keypoint + tính 269 đặc trưng, dùng chung train / infer
  infer.py             sliding-window trên video -> timeline + video annotated
  segment_video.py     1 video hoặc cả folder: --mode cut (cắt clip theo nhãn) | annotate
  pick_photos.py       chọn frame đẹp nhất trong clip POSE -> ảnh
  split_long_clips.py  cắt clip dài thành đoạn ngắn
  build_dataset.py · train.py · find_mislabeled.py   train kiểu cũ (từ clip mp4, RandomForest)
train_kp/
  build_features.py · evaluate.py · train_final.py   train từ cache keypoint (khuyến nghị)
  test_video.py · score_video.py                     test model trên video thật
models/
  gympose_rf.joblib    model hiện tại (v2ub · aug · HGB) — phải đi cùng scale_ratios.json
  scale_ratios.json    tỉ lệ quy đổi mốc nửa trên (cánh tay, vai-mũi, rộng vai) về đơn vị torso
  yolov8n-pose.pt      weight YOLO
outputs/
  eval_results.csv     bảng so sánh 25 cấu hình (CV 5 fold theo video gốc)
  features.csv         đặc trưng kiểu cũ (171 cột) cho build_dataset / train
train_colab.ipynb        Colab: build_dataset + train kiểu cũ
train_gympose_v2.ipynb   Colab: trích keypoint toàn bộ clip -> _kp_cache.tar (bước 1–2), train v1/v2
infer_colab.ipynb        Colab: NHẬN DIỆN video (đường dẫn hoặc link Drive) -> clip theo nhãn / video annotated + tong_hop.csv
train_kp_colab.ipynb     Colab: clone repo -> cache keypoint (+ clip mới) -> train_kp 3 bước -> lưu model ra Drive / push repo
```

## 1. Nhận diện trên video

```bash
pip install -r requirements.txt

# 1 video: cắt đoạn theo nhãn -> outputs/segments_<tên>/{NGHI,POSE,TAP,KHONG_RO}/ + timeline.csv
python -m gympose.segment_video --video video.mp4

# cả folder, 2 video song song, bỏ đoạn < 5 s, ghi ra thư mục khác
python -m gympose.segment_video --dir videos/ --workers 2 --min-seg 5 --out ket_qua/

# video gắn nhãn + khung xương
python -m gympose.segment_video --video video.mp4 --mode annotate

# chỉ timeline
python -m gympose.infer --video video.mp4 --no-video
```

Trên Colab: mở **`infer_colab.ipynb`**, đặt Secret `github_token`, điền `INPUT` (file / thư mục Drive hoặc link chia sẻ Drive), Run all.
Kết quả ghi thẳng ra Drive kèm `tong_hop.csv`. Kaggle: xem `KAGGLE.md`.

**Nhãn `KHONG_RO`.** Cửa sổ có keypoint không tin cậy (video quay sát ngực / bụng, mất đầu lẫn hông)
không được đoán bừa mà gán `KHONG_RO`; ở chế độ `cut` các đoạn này nằm trong thư mục `KHONG_RO/` để xem tay.
Quy tắc (`pose_features.window_quality` / `is_unreliable`):

```
jitter thang đo > 0.08   hoặc   conf vai < 0.30   hoặc   tỉ lệ frame chuẩn hoá được < 0.20
```

Ngưỡng nằm trong `config.py`; đặt `UNKNOWN_ENABLED = False` để quay về 3 nhãn như cũ.
Trên data train quy tắc chỉ chạm 3.5 % cửa sổ POSE, 5 % TAP, 14 % NGHI.

## 2. Train lại

### Khuyến nghị: từ cache keypoint (local, không cần GPU, ~20 phút)

Chỉ cần `_kp_cache.tar` (Drive, thư mục `gym_data/`): keypoint đã trích của 2 334 clip bằng notebook
`train_gympose_v2.ipynb` (bước 1–2). **Không cần tải clip.**

```bash
mkdir -p data/kp_cache && tar -xf _kp_cache.tar -C data/kp_cache      # 2334 file .npz = (T,17,3) + fps

python train_kp/build_features.py          # ~2.5 phút -> outputs/feat_*.csv + models/scale_ratios.json
python train_kp/evaluate.py                # ~13 phút, tuỳ chọn -> outputs/eval_results.csv (--quick: chỉ RF)
python train_kp/train_final.py --fset v2ub --train aug --model hgb     # ~2 phút -> models/gympose_rf.joblib
```

Thêm clip mới: gán nhãn → chạy lại notebook để thêm keypoint vào cache → chạy lại 3 lệnh trên.

Trên Colab: mở `train_kp_colab.ipynb`, đặt Secret `github_token`, sửa `GYMPOSE_DATA`, Run all. Notebook tự clone repo,
phục hồi cache từ `_kp_cache.tar`, trích thêm clip mới (GPU), chạy 3 bước trên và lưu model ra Drive (tuỳ chọn push lên repo).

### Kiểu cũ: từ clip mp4

`python -m gympose.build_dataset` rồi `python -m gympose.train` (hoặc `train_colab.ipynb`) vẫn chạy:
trích keypoint thẳng từ mp4 và train RandomForest. Nhưng cách này **không** có tăng cường che hông,
nên kém hẳn trên video quay nửa người (xem bảng dưới). Dùng khi chưa có cache keypoint.

### Test trên video thật

```bash
python train_kp/test_video.py --video "video.mp4"     # timeline + video ghép đôi (có model cũ trong Downloads thì so sánh)
python train_kp/score_video.py outputs/<video>_kp.npz # chấm theo ground truth gán tay (sửa GT trong file)
```

## 3. Kết quả

CV 5 fold, chia nhóm theo **video gốc** (clip cùng video không lọt cả train lẫn test). Mỗi cấu hình test
2 lần: trên clip gốc, và trên clip **đã che hông / gối / cổ chân** (giả lập video quay nửa người).

| Cấu hình | acc gốc | macro-F1 gốc | recall POSE gốc | acc che hông | recall POSE che hông |
|---|---|---|---|---|---|
| v1 · RandomForest (bản tháng 7) | 0.821 | 0.799 | 0.637 | 0.408 | **0.000** |
| v2 · HGB (chỉ thang đo dự phòng) | 0.832 | 0.814 | 0.688 | 0.423 | 0.000 |
| **v2ub · aug · HGB (đang dùng)** | **0.837** | **0.817** | 0.680 | **0.826** | **0.669** |

Bảng đầy đủ: `outputs/eval_results.csv`. POSE vẫn là lớp yếu nhất (hay lẫn sang NGHI); muốn tăng cần thêm data POSE.

## 4. Thay đổi so với bản tháng 7

**a. CV bị rò rỉ.** Chia nhóm theo tiền tố `TK_…` nhưng 69 % clip (dạng `000_1-31s_conf0.60__p00`) không có
tiền tố → mỗi file thành 1 nhóm, các phần `p00/p01` của cùng đoạn rơi vào cả train lẫn test.
`train_kp/build_features.py` dựng lại video gốc từ chuỗi index + thời gian (`group_src`); acc thật của bản cũ
là 0.821 chứ không phải 0.845.

**b. "Không thấy hông = NGHI".** Trong data train 25 % clip NGHI chỉ thấy hông ở ≤ 18 % frame, còn POSE / TAP
thấy hông gần 100 % → model gán NGHI cho gần hết video quay nửa trên. Sửa bằng:
- thang đo dự phòng khi mất hông (`upper_arm` → `sho_to_nose` → `sho_width`, gốc toạ độ = giữa vai);
  frame thấy hông cho kết quả **y hệt** bản cũ;
- **train tăng cường**: mỗi clip thêm 1 bản che hông / gối / cổ chân, cùng nhóm CV — tạo khác biệt lớn nhất
  (acc che hông 0.42 → 0.83);
- 15 đặc trưng nửa trên `ub_*` (góc cánh tay so với phương thẳng đứng, khuỷu cao hơn vai, double-biceps…) + `kpconf_*`.

**c. Cận cảnh cực gần → keypoint hỏng → TAP sai.** Video quay sát ngực cho keypoint nhiễu gấp 15–30 lần clip
train (torso nhảy 18 % giữa 2 frame, clip train < 1 %); model thấy "chuyển động mạnh" → TAP. Tăng imgsz
640 / 1280, đổi yolo11s-pose, lọc median đều không sửa được → nhãn `KHONG_RO` (mục 1). Trên video test cận
cảnh: 70/83 cửa sổ POSE bị gán sai trước đây → KHONG_RO, chỉ 3/42 cửa sổ NGHI bị ảnh hưởng.

## 5. Lưu ý tương thích

- `models/gympose_rf.joblib`, `models/scale_ratios.json` và `gympose/pose_features.py` phải cùng phiên bản.
  `infer.py` chọn cột **theo tên**: dùng joblib mới với `pose_features.py` cũ sẽ thiếu 98 cột và bị điền 0 âm
  thầm (chạy được nhưng sai).
- Keypoint phải trích bằng **yolov8n-pose, imgsz 384** như lúc tạo cache; đổi model / imgsz thì trích lại cache và train lại.
- `detect_rate` trong `timeline.csv` nay tính theo chuẩn hoá mới (frame chỉ thấy vai vẫn tính là thấy người),
  nên cao hơn bản cũ trên video nửa người.
- Tách train / test luôn theo video gốc (`group_src`), không chỉ theo `TK_`.
