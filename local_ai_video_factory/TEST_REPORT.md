# Báo cáo test (2026-12-04)

Chỉ ghi những gì **đã thực sự chạy**.

## 1. Bộ pytest: 39 test

| Môi trường | Kết quả |
|---|---|
| Windows 11, Python local, FFmpeg local | **39 passed** |
| Google Colab T4, Python 3.13, FFmpeg 6.1.1 (commit d5b8def) | Lần 1: 37 passed, 2 failed → sửa → **39 passed** (108s) |

Lỗi ở lần 1 trên Colab: `faster-whisper` gọi `av.open(metadata_errors=...)`, nhưng bản PyAV cài trên Colab không hỗ trợ tham số này.
Cách sửa: audio được giải mã bằng FFmpeg thành numpy rồi mới đưa cho Whisper, nên không còn phụ thuộc PyAV.

Các tình huống được phủ:

| Tình huống | Test |
|---|---|
| Video hợp lệ (ngang 16:9) | `test_end_to_end_with_fake_ollama`, `test_render_full_and_qc` |
| Video dọc, video letterbox | fixture `portrait`, `letterbox` + `test_letterbox_detected`, `test_probe_portrait_without_audio` |
| Video không có tiếng | fixture `landscape` không audio → `aevalsrc` im lặng, QC vẫn có audio stream |
| File hỏng | `test_probe_corrupt_file`, `corrupt.mp4` → trạng thái `invalid`, không làm dừng pipeline |
| File trùng (đổi tên) | `duplicate` theo hash nội dung, không xử lý lại |
| Edit plan sai | `test_plan_validation_catches_errors`, `test_plan_fix_repairs`, `test_plan_unfixable_raises`: clip ngoài phạm vi, quá ngắn hay quá dài, tổng thời lượng sai → tự sửa |
| Render lỗi | xfade sai → lần 2 ở chế độ *safe* thành công; nguồn hỏng → `failed` có ghi lỗi |
| Ollama không chạy | fallback heuristic, mô tả để trống (không bịa) |
| Thiếu model | `test_model_unavailable_falls_back` → heuristic |
| JSON sai / timestamp ngoài scene | retry, kẹp mốc thời gian vào scene |
| Bị ngắt giữa chừng + resume | crash bằng `BaseException` khi render, xoá temp → chạy lại dùng **đúng plan cũ** (plan_hash giống), không gọi AI lại |
| Video mới thêm vào | lần quét sau nhận video mới |
| QC | phát hiện video đen, sai độ phân giải, thiếu faststart |
| Phụ đề thật (faster-whisper tiny) | giọng TTS → có phụ đề, ngắt dòng đúng. Tiếng sine → **không** tạo phụ đề |

## 2. Notebook trên Colab T4: chạy các cell thật của `video_factory_colab.ipynb`

Thư mục Drive được thay bằng `/content/VF_test` vì Drive mount cần đăng nhập bằng tay.

| Cell | Kết quả |
|---|---|
| 1 Environment | Tesla T4 15 GB, RAM 12.7 GB, disk 234 GB |
| 2 Thư mục | OK, 7 clip input (cắt từ video tập gym thật, 720×1280, 5–30s) |
| 3 Clone + pip | OK |
| 4 FFmpeg | OK, 6.1.1 |
| 5 Cài Ollama | OK (34s) |
| 6 Start Ollama | OK (4s) |
| 7 Pull `qwen3-vl:4b` | OK (35s) |
| 8 Verify GPU | **OK: model nằm hoàn toàn trên VRAM (3.3 GB)**. Lần nạp đầu mất 185s |
| 9–13 Pipeline thật với Qwen3-VL | **CHƯA CÓ KẾT QUẢ**: chạy quá 30 phút thì kết nối Colab MCP bị ngắt, nên không đọc được output |

Sau đó đã thêm:
- Giới hạn `model.max_tokens` (`num_predict`, mặc định 768) để một request không thể sinh văn bản vô hạn.
- Cảnh báo khi một request Ollama mất hơn 60s.

**Cần chạy lại cell 9–13 trên Colab để xác nhận end-to-end với Qwen3-VL thật.**

## 3. Chưa kiểm chứng

- End-to-end với Qwen3-VL thật: thời gian mỗi scene và chất lượng mô tả/tiêu đề tiếng Việt.
- Mount Google Drive thật và resume qua 2 phiên Colab khác nhau. Logic resume đã được test bằng pytest, nhưng chưa test trên Drive thật.
- `use_nvenc: true`.
