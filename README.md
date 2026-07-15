# Gym Pose Recognition (NGHI / POSE / TAP)

Nhận diện trạng thái trong video gym: **NGHI** (nghỉ), **POSE** (tạo dáng khoe cơ),
**TAP** (đang tập). Pipeline: `YOLOv8n-pose` → đặc trưng tĩnh + động → `RandomForest (scikit-learn)`
→ timeline + video gắn nhãn.

## Kiến trúc

```
gympose/
  config.py          # đường dẫn, hằng số (window, ngưỡng, chỉ số COCO)
  pose_features.py   # CỐT LÕI: trích keypoint + tính 112 đặc trưng (dùng chung train/infer)
  build_dataset.py   # quét NGHI/POSE/TAP -> outputs/features.csv
  train.py           # RandomForest + group-aware CV -> models/gympose_rf.joblib + confusion matrix
  infer.py           # sliding-window trên video -> timeline + video annotated
```

### Đặc trưng (112 chiều / clip)
- **Tĩnh** (góc khuỷu/vai/hông/gối, vị trí cổ tay so với vai & đầu, khoảng cách tay) → mỗi tín hiệu gộp
  `mean/std/min/max/median` theo thời gian.
- **Động** (cốt lõi tách TAP): vận tốc khớp tay/khuỷu, **tính chu kỳ reps** (FFT trên tín hiệu dọc cổ tay),
  và **tỉ lệ frame phát hiện được người** (NGHI quay lưng → thấp).
- Chuẩn hoá bất biến vị trí/tỉ lệ: dời gốc về mid-hip, chia chiều dài thân.

## Cách dùng

```bash
pip install -r requirements.txt

# 1) Trích đặc trưng toàn bộ data -> outputs/features.csv
python -m gympose.build_dataset

# 2) Train + đánh giá (group-aware để tránh rò rỉ) -> model + confusion matrix
python -m gympose.train

# 3) Nhận diện trên video bất kỳ -> timeline + video annotated
python -m gympose.infer --video duong_dan_video.mp4
#   thêm --no-video nếu chỉ cần timeline (outputs/<ten>_segments.csv/json)
```

## Lưu ý
- Tách train/test theo nhóm `TK_<account>` (trích từ tên file) để clip cùng video gốc không lọt
  cả train lẫn test → tránh accuracy ảo.
- NGHI↔POSE dễ lẫn (cả hai đều cởi trần khoe thân); xem `outputs/confusion_matrix.png` để đánh giá.
- YOLO chỉ thấy khớp người (không thấy tạ) → TAP được tách chủ yếu nhờ chuyển động lặp.
