# Chạy gym-pose trên Kaggle (GPU) — input từ Google Drive, an toàn timeout

Kaggle Notebook giới hạn thời gian chạy (thường ~12h, GPU ~9-12h). Code có sẵn **`--time-budget`**
để dừng sớm & lưu kết quả đã xong, và **`--resume`** để "Save Version" chạy tiếp lần sau.

## 1. Cài + giải nén source
```python
!pip install -q ultralytics scikit-learn pandas matplotlib joblib gdown
!unzip -o /kaggle/input/<ten-dataset>/gympose_source.zip -d /kaggle/working/pkg
%cd /kaggle/working/pkg
```
> Upload `gympose_source.zip` thành 1 Kaggle Dataset rồi Add vào notebook (đường dẫn `/kaggle/input/...`).

## 2. Tải video từ link Google Drive (dùng gdown)
Kaggle không mount Drive như Colab → tải folder Drive về ổ local Kaggle:
```python
import gdown
# Link folder Drive (dat quyen "Anyone with the link")
gdown.download_folder("https://drive.google.com/drive/folders/XXXXXXXX",
                      output="/kaggle/working/videos", quiet=False, use_cookies=False)
```
> Hoặc 1 file: `gdown.download("https://drive.google.com/uc?id=FILE_ID", "video.mp4")`.

## 3. Chạy — có giới hạn thời gian + resume
```python
# CAT segment vao 3 folder (NGHI/POSE/TAP)
!python -m gympose.segment_video --dir "/kaggle/working/videos" \
        --out "/kaggle/working/ket_qua" \
        --workers 2 --batch 64 --quiet \
        --time-budget 11.5 --resume
```
```python
# HOAC xuat VIDEO co ve khung xuong + nhan + %  (output nhe, cap 1080p)
!python -m gympose.segment_video --dir "/kaggle/working/videos" \
        --out "/kaggle/working/ket_qua" --mode annotate --annot-max-h 1080 \
        --workers 2 --batch 64 --quiet \
        --time-budget 11.5 --resume
```

- `--time-budget 11.5` → chạy tối đa 11h30 rồi **dừng, giữ nguyên các video đã xong**.
- `--resume` → lần chạy sau **bỏ qua video đã có output**, làm tiếp phần còn lại.
- Mỗi video được lưu output NGAY khi xong → save version không mất dữ liệu.

## 4. Cách chạy nhiều phiên cho batch lớn (Save Version)
1. Bấm **Save Version → Save & Run All (Commit)** → Kaggle chạy nền, không cần mở máy.
2. Khi hết giờ, code tự dừng và output nằm trong `/kaggle/working/ket_qua` (được lưu theo version).
3. Add chính output version trước làm input (hoặc để `--out` ra 1 Kaggle Dataset), rồi **Save Version** lần nữa
   với `--resume` → chạy tiếp phần chưa xong. Lặp tới khi hết video.

## 5. Đóng gói output để tải về
```python
import shutil
shutil.make_archive("/kaggle/working/outputs_all", "zip", "/kaggle/working/ket_qua")
# File /kaggle/working/outputs_all.zip xuat hien trong Output de tai ve
```

## Ghi chú
- Video đọc từ ổ local Kaggle nên `stage_local` không phải copy (đã tự xử lý nếu cần).
- `--workers`: Kaggle thường 2-4 vCPU → dùng 2. Nếu hết RAM thì giảm về 1.
- GPU tự động được Ultralytics dùng (bật GPU trong Settings của notebook).
