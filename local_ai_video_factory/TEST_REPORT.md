# Báo cáo test (2026-12-04)

Chỉ ghi những gì **đã thực sự chạy**.

## 1. Bộ pytest: 39 test

| Môi trường | Kết quả |
|---|---|
| Windows 11, Python local, FFmpeg 8.0.1 | **53 passed** (2026-12-05: + 3 test gom theo tài khoản TK, + 11 test beat / chuyển cảnh / học phong cách) |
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
| 9–13 Pipeline thật | **Chạy xong**, ra 1 video. Xem các lần chạy bên dưới |

### Các lần chạy pipeline thật với Qwen3-VL trên T4

Input: 7 clip gym thật (720×1280, có tiếng, 5.8–29.9s, tổng ~107s). Nhạc nền: 1 file sine tự tạo (không bản quyền).

| Lần | Code | Model | Phân tích AI | Render | Tổng | Kết quả |
|---|---|---|---|---|---|---|
| 1 | d5b8def | `qwen3-vl:4b` | 16 scene, ~45s/scene | full **bị OOM-kill** → safe OK; QC báo sai thời lượng → render lại | 1024s | 29.3s, có video nhưng không có chuyển cảnh |
| 2 | 82fee74 | `qwen3-vl:4b-instruct` | 16 scene, **~7–8s/scene** | full vẫn bị OOM-kill → safe OK | 395s | 37.1s, QC 11/11 |
| 3 | d0a7587 | `qwen3-vl:4b-instruct` | 16 scene | **full (fade + zoom) OK ngay lần 1** | 500s | **35.0s, 12 clip, QC 11/11** |

Đầu ra lần 3: `20261204_Tình_yêu_và_cơ_bắp_f7ceba.mp4`.
- Video: H.264 1080×1920 yuv420p 30fps. Âm thanh: AAC 48kHz. Có faststart.
- Tiêu đề và overlay tiếng Việt do model viết từ mô tả thật của scene.
- Mỗi clip có mô tả AI khớp với hình. Ví dụ: "makes a heart shape with his hands", "eating dessert from a container", "shows his back muscles".
- Phụ đề: Whisper đo được tỉ lệ lời nói 0.16 < 0.25, nên **không tạo phụ đề** (đúng thiết kế, không bịa).
- Kiểm tra bằng contact sheet: khung 9:16 crop theo người, overlay tiêu đề hiện đúng, không có khung đen.

Lỗi thật phát hiện được và đã sửa (đều nhờ chạy trên Colab):

| Lỗi | Nguyên nhân | Sửa |
|---|---|---|
| AI chậm 6–7 lần | Tag `qwen3-vl:4b` là bản *thinking*. Ollama vẫn suy nghĩ khoảng 1000 token dù gửi `think:false` | Mặc định dùng `qwen3-vl:4b-instruct`. Cảnh báo nếu model vẫn trả `thinking` |
| Một request sinh 7125 token (lặp vô hạn) | Model lặp | `model.max_tokens` (`num_predict` = 768) |
| `subject_center_x = 500` | Qwen-VL dùng toạ độ 0–1000 dù schema ghi 0–1 | Tự chia 1000 |
| Whisper CUDA lỗi `libcublas.so.12` | Colab (Python 3.13) không có cuBLAS 12 cho CTranslate2 | Nạp xong thì thử 1s; lỗi thì chuyển CPU int8 |
| FFmpeg bị kill (rc = -9) | `dmesg`: *Memory cgroup out of memory* (`/jupyter-children`), vì Ollama runner + whisper + FFmpeg dùng chung giới hạn RAM | Lập plan cho mọi render trước, rồi gỡ model vision (`keep_alive=0`, đợi `/api/ps` rỗng) và giải phóng whisper trước khi render |
| QC báo sai thời lượng sau khi render safe | QC so với thời lượng plan có chuyển cảnh | QC so với timeline thực của lần render thành công |

Đo bộ nhớ FFmpeg khi render riêng 14 clip: xfade đỉnh 2.8 GB, concat 3.3 GB.

Thời gian ở lần 3 (T4, 2 vCPU): phân tích ~3 phút, Whisper CPU ~2 phút, render ~3 phút cho video 35s.

Kịch bản trùng, hỏng, kill giữa lúc render rồi resume trên Colab: đã viết test nhưng **chưa chạy xong** vì runtime Colab bị reset (máy mới, mất file). Các kịch bản này đã được test bằng pytest (mục 1).

## 3. Beat sync, chuyển cảnh, học phong cách (2026-12-05, chỉ chạy trên Windows)

| Kiểm tra | Kết quả |
|---|---|
| Tìm beat trên click track 120 BPM | BPM sai < 3, khoảng cách beat lệch trung vị < 30ms. Tiếng sine không nhịp → không ép beat |
| Học phong cách từ 2 video mẫu tổng hợp (cắt mỗi 2 beat, có chớp trắng) | Nhận đúng: shot ~1s, có flash, 120 BPM, 100% cắt đúng beat (ngẫu nhiên ~32%) → `beat_sync`, `beats_per_cut = 2`, `transition_mix` cut + fadewhite |
| Pipeline đầy đủ: nhạc click + trộn cut/flash + beat sync | Render xong, QC đạt, mọi điểm cắt cách mốc 2 beat < 60ms |
| `fadewhite` trên video thật render | Có khung trắng tại điểm cắt (độ sáng 186–255 so với nền 74) |
| RAM FFmpeg render 1080×1920 | 15 clip: 2.38 GB, 24 clip: 3.35 GB |

**Lỗi thật phát hiện được:** mọi clip không có tiếng (clip cắt từ gympose dùng `-an`) + có nhạc → FFmpeg báo `output unconnected`, không render được. Test cũ không bắt được vì luôn có ít nhất 1 clip có tiếng. Đã sửa (`anullsink`) và thêm test.

Chưa chạy trên Colab và chưa thử với video viral thật.

## 4. Punch zoom + sound effect + notebook A/B (2026-12-05, chỉ chạy trên Windows)

Bộ pytest: **63 test đạt** (thêm 10 test trong `tests/test_fx.py`).

| Kiểm tra | Kết quả |
|---|---|
| Mốc punch (điểm cắt, đỉnh flash, mỗi 2 beat), mốc SFX | Đúng vị trí tính tay; cùng `render_id` thì ra y hệt |
| Render hình tĩnh (smptebars) có punch | Khung lúc punch khác khung thường (lệch trung bình > 4), ngoài punch hình đứng yên (< 2) |
| Âm thanh render có SFX | Có tiếng dập ở điểm cắt 2.0s, im lặng giữa clip |
| File SFX của người dùng (`hit*.wav` 1 kHz) | Dùng đúng file đó (đỉnh phổ 1 kHz) thay cho SFX tổng hợp |
| Pipeline đầy đủ bật punch + SFX | Render lần "full", QC đạt |
| Render lại video A thành B (`fx_rerender`) | Giữ nguyên clip, điểm cắt, nhạc; thời lượng lệch < 0.15s; chạy lại thì bỏ qua; bản ghép A\|B đúng kích thước |
| Cell 5–7 của `video_factory_fx_colab.ipynb` chạy trên máy với video A thật từ pipeline | B: 11 punch, 5 SFX, QC đạt; có file A\|B |
| RAM / thời gian 24 clip 1080×1920 (nguồn testsrc2 1080×1920, nặng hơn nguồn ở mục 3) | Không hiệu ứng: 4.47 GB, 18.3s. Có punch + SFX: 4.64 GB, 19.5s |

Mặc định cả hai hiệu ứng **tắt**, nên notebook chính vẫn render như cũ. Chưa chạy trên Colab, và chưa nghe thử trên nhạc thật.

## 5. Chưa kiểm chứng

- Phụ đề trên video có nhiều lời nói thật bằng tiếng Việt. Mới test giọng TTS tiếng Anh, và video thật có ít lời.
- Whisper trên GPU Colab (hiện chạy CPU do thiếu cuBLAS 12).
- Mount Google Drive thật và resume qua 2 phiên Colab khác nhau. Logic resume đã được test bằng pytest, nhưng chưa test trên Drive thật.
- `use_nvenc: true`.
