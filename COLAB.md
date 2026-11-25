# Chạy gym-pose trên Google Colab (GPU)

Code này **device-agnostic**: Ultralytics YOLO tự dùng GPU nếu có → build_dataset / segment_video
nhanh hơn nhiều so với CPU. Không cần sửa code.

## 1. Giải nén + cài thư viện
```python
# Upload gympose_source.zip qua panel Files, hoac tu Drive
!unzip -o gympose_source.zip -d /content/gympose_pkg
%cd /content/gympose_pkg
!pip install -q ultralytics scikit-learn pandas matplotlib joblib
```

## 2. Kiểm tra GPU
```python
import torch; print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

## 3. Đưa VIDEO vào (chọn 1 trong 2)
**Cách A — mount Google Drive (khuyến nghị cho video lớn):**
```python
from google.colab import drive; drive.mount('/content/drive')
# Sau do sua duong dan trong gympose/config.py -> ROOT tro toi thu muc chua NGHI/POSE/TAP tren Drive
```
**Cách B — upload trực tiếp** các thư mục `NGHI/ POSE/ TAP/` và video dài vào `/content/gympose_pkg/`.

> `gympose/config.py` dùng `ROOT = thư mục cha của gympose/`. Nếu để data cạnh `gympose/` thì chạy được ngay.
> Nếu data ở Drive, sửa `ROOT` trong `config.py` cho đúng.

## 4. Chạy (GPU tự động)
```python
# Trich dac trung toan bo data train -> outputs/features.csv  (phan cham nhat, GPU nhanh hon nhieu)
!python -m gympose.build_dataset

# Train RandomForest + confusion matrix
!python -m gympose.train

# --- Cat video theo nhan -> outputs/segments_<ten>/{NGHI,POSE,TAP}/ ---
# Cach 1: 1 video
!python -m gympose.segment_video --video "duong_dan_video.mp4"

# Cach 2: CA MOT FOLDER (xu ly tat ca .mp4/.mov/.mkv... trong folder)
# --workers: so video chay SONG SONG (Colab GPU nen 2-4 -> nhanh hon nhieu)
# --batch:   batch frame cho YOLO tren GPU (32-64)
# --quiet:   giam log, chi in ket qua moi video
# --out:     thu muc output (mac dinh outputs/). Co the ghi thang ra Drive de khoi tai zip.
!python -m gympose.segment_video --dir "/content/drive/MyDrive/video_record_record" \
        --workers 3 --batch 64 --quiet \
        --out "/content/drive/MyDrive/ket_qua_gympose"
```

> Moi video -> `<out>/segments_<ten_video>/{NGHI,POSE,TAP}/` + `timeline.csv`.
> Neu `--out` tro vao Drive thi ket qua luu thang len Drive, khong can buoc nen zip + tai ve.

> **Vi sao song song nhanh hon:** YOLOv8n rat nho nen GPU gan nhu ranh (RAM GPU ~0.2/15GB);
> nut co chai la giai ma frame + tinh dac trung (CPU). Chay nhieu video song song se chong lap
> phan CPU cua video nay voi phan GPU cua video kia. Tren Colab free (~2 vCPU) dung `--workers 2-3`;
> Colab Pro/GPU manh co the `--workers 4`. Neu bi het RAM thi giam workers.

## 4b. TRAIN LẠI trên Colab GPU (nhanh, không đơ máy local)
Cần upload data train (`NGHI/ POSE/ TAP/ ver2/`) — để trên Drive rồi trỏ `GYMPOSE_DATA` vào đó:
```python
import os
from google.colab import drive; drive.mount('/content/drive')
# thu muc Drive chua NGHI/ POSE/ TAP/ ver2/
os.environ["GYMPOSE_DATA"] = "/content/drive/MyDrive/gym_data"

!python -m gympose.build_dataset      # trich dac trung 1153 clip -> outputs/features.csv (GPU nhanh)
!python -m gympose.train              # -> models/gympose_rf.joblib + confusion_matrix.png
!python -m gympose.find_mislabeled    # (tuy chon) liet ke clip nghi mislabel
```
> `GYMPOSE_DATA` mặc định là thư mục source; đặt biến này để trỏ data sang Drive mà **không phải sửa code**.
> Data zip: nén `NGHI POSE TAP ver2` thành 1 file, upload lên Drive, giải nén vào `/content/drive/MyDrive/gym_data`.
> Sau khi train xong, tải `models/gympose_rf.joblib` về để dùng cho inference.

## 5. Đóng gói toàn bộ output thành zip để tải về
```python
import shutil
from google.colab import files
shutil.make_archive("outputs_all", "zip", "outputs")   # nen ca thu muc outputs/
files.download("outputs_all.zip")                        # tai ve may
```

## Mẹo tăng tốc GPU
- Tăng batch khi trích keypoint: sửa `batch=16` -> `batch=32/64` trong
  `extract_keypoints_from_frames` / `extract_keypoints_streaming` (`gympose/pose_features.py`).
- Model đã train sẵn (`models/gympose_rf.joblib`) + `outputs/features.csv` đã kèm trong zip →
  có thể chạy `train`/`segment_video` ngay mà không cần build lại từ đầu.

## Gói này đã có sẵn
- `gympose/` — toàn bộ code.
- `models/gympose_rf.joblib` + `models/scale_ratios.json` — model v2ub/aug/HGB (269 đặc trưng, có nhãn KHONG_RO); 2 file phải đi cùng nhau.
- `models/yolov8n-pose.pt` — weight YOLO (khỏi tải lại).
- `outputs/features.csv` — đặc trưng 718 clip đã trích (retrain nhanh, khỏi build lại).
- `requirements.txt`, `README.md`.
