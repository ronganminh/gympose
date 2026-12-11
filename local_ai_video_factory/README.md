# Local AI Video Factory (Google Colab)

Hệ thống này tự dựng video ngắn **9:16** từ các clip bạn bỏ vào Google Drive.
Phần AI là **Qwen3-VL 4B**, chạy **local** bằng Ollama trên GPU của Colab. Không cần API cloud, không đăng video đi đâu và không dùng nhạc có bản quyền: chỉ dùng nhạc bạn tự bỏ vào thư mục `music/`.

```
VideoFactory/input/*.mp4
  → quét (bỏ file đang upload dở, file hỏng, file trùng)
  → tìm scene (PySceneDetect) + bỏ cảnh đen/mờ/trùng (OpenCV)
  → Qwen3-VL chấm từng scene (JSON có schema; Ollama lỗi thì chấm bằng chỉ số ảnh)
  → chọn clip đa dạng → sắp xếp theo story (hook → nội dung → kết)
  → edit plan JSON (validate → tự sửa → validate lại)
  → phụ đề faster-whisper (chỉ khi thật sự có lời nói)
  → render FFmpeg 1 lượt (crop / nền mờ, zoom nhẹ, chuyển cảnh, nhạc ducking, loudnorm -14 LUFS)
  → QC (độ phân giải, codec, thời lượng, frame đen, lỗi decode, clipping âm thanh, faststart)
  → VideoFactory/output/*.mp4 + *.plan.json
```

Video đầu ra: **1080×1920, H.264 (yuv420p) + AAC, 30fps, faststart**, mặc định dài 20–60s (mục tiêu 35s).

## 1. Chuẩn bị Google Drive

```
MyDrive/VideoFactory/
├── raw/      ← video tập DÀI chưa cắt: notebook tự nhận diện + cắt clip TAP/POSE rồi đưa sang input/
├── segments/ ← kết quả gympose: timeline.csv + clip theo nhãn NGHI/POSE/TAP/KHONG_RO (tự tạo)
├── input/    ← clip ngắn (.mp4 .mov .mkv .avi .webm): tự bỏ vào, hoặc do bước trích xuất chép sang
├── output/   ← video thành phẩm + .plan.json (tự tạo)
├── music/    ← nhạc nền của bạn .mp3/.m4a/.wav (clip cắt từ gympose không có tiếng gốc → nên có nhạc)
├── reference/← (tuỳ chọn) video viral mẫu để học nhịp cắt / chuyển cảnh / cắt theo beat
└── state/    ← SQLite tiến độ + log (tự tạo; ĐỪNG xoá nếu muốn resume)
```

Notebook tự tạo các thư mục này ở cell 2.

## 2. Chạy trên Colab

1. Mở `notebooks/video_factory_colab.ipynb` trên Colab.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
   Cách mở nhanh: https://colab.research.google.com/github/ronganminh/gympose/blob/main/local_ai_video_factory/notebooks/video_factory_colab.ipynb (lần đầu cho Colab quyền đọc repo private), rồi bấm *Sao chép vào Drive*.
3. Thêm Colab Secret `github_token` (biểu tượng chìa khoá bên trái): token GitHub có quyền `repo` vì repo đang private. Nhớ bật *Notebook access*.
4. Chọn **Runtime → Run all**.

| Cell | Việc |
|---|---|
| Cấu hình | Đường dẫn Drive, model, thời lượng... (`SETTINGS_OVERRIDES` ghi đè `config/settings.yaml`) |
| 1 | Kiểm tra GPU, VRAM, RAM, ổ đĩa |
| 2 | Mount Drive, tạo thư mục |
| 3 | Clone code + `pip install -r requirements.txt` |
| 3B | **Trích xuất (gympose)**: video trong `raw/` (hoặc link Drive ở `RAW_INPUT`) → nhận diện NGHI/POSE/TAP/KHONG_RO → cắt clip vào `segments/` → chép clip thuộc `EXTRACT_LABELS` (mặc định TAP + POSE) sang `input/`. Video đã trích xuất thì bỏ qua. `EXTRACT = False` để tắt |
| 4 | Cài FFmpeg + font DejaVu (có dấu tiếng Việt) |
| 4B | **Học phong cách** từ video trong `reference/` → `state/style/EDITSTYLE.md` + `style.json`, tự áp vào pipeline. Không có video mẫu thì bỏ qua. `LEARN_STYLE = False` để tắt |
| 5 | Cài Ollama |
| 6 | Khởi động `ollama serve` (chạy nền) |
| 7 | Tải `qwen3-vl:4b-instruct` (~3–4 GB, chỉ lần đầu của mỗi runtime) |
| 8 | Nạp model, kiểm tra model nằm trên VRAM (`/api/ps`) |
| 9 | Đọc config, tự chọn profile (gpu / low_vram / cpu) |
| 10 | Quét input, hiện bảng trạng thái từng video |
| 11 | Chạy toàn bộ pipeline (không cần thao tác tay) |
| 12 | Tóm tắt: số video, render, lỗi |
| 13 | Liệt kê file output + xem thử video mới nhất |

**Chế độ theo dõi:** đặt `"automation": {"watch": True}` thì cell 11 chạy liên tục và tự nhận video mới bỏ vào `input/`. Nó tự dừng sau `watch_idle_exit` giây (mặc định 900) nếu không có video mới.

**Chạy bằng dòng lệnh** (Colab hoặc Linux có GPU):

```bash
python scripts/run_pipeline.py --setup            # cài + chạy Ollama, tải model, rồi xử lý
python scripts/run_pipeline.py --watch            # chạy liên tục
python scripts/run_pipeline.py --no-ai            # không dùng Ollama (chấm bằng chỉ số ảnh)
VF__video__target_duration=45 python scripts/run_pipeline.py   # ghi đè config bằng biến môi trường
```

### Chạy trên GitHub Actions (không cần Colab, không đăng nhập Drive)

Workflow `.github/workflows/video-factory.yml` ở gốc repo. **Mỗi video chạy thành 1 job**: link thư mục được tự tách ra thành từng video. Các job chạy **song song** (tối đa 20 cùng lúc, tối đa 256 video mỗi lần chạy). Video thành phẩm lưu ở **Artifacts** của lần chạy.

1. Trên Drive, chuột phải thư mục hoặc file → *Chia sẻ* → *Bất kỳ ai có đường liên kết* → *Người xem*. Copy link.
2. Trên GitHub: tab **Actions** → **video-factory** → **Run workflow**, rồi điền:
   - `links`: một hoặc nhiều link file hoặc thư mục, cách nhau bằng dấu cách, dấu phẩy hoặc xuống dòng.
   - `music_link`: link nhạc nền (file hoặc thư mục), dùng chung cho mọi job. Để trống thì video không có nhạc.
   - `extract`: tick nếu link là video tập dài, để gympose cắt clip TAP/POSE trước. Bỏ tick nếu link đã là clip ngắn.
   - `videos`: số video ra từ **mỗi file video gốc** (mặc định 3). Các video dùng clip khác nhau; khi hết clip mới thì video sau trộn một phần clip của các video trước.
   - `fx`: bật punch zoom và sound effect.
3. Chạy xong, mở lần chạy đó, kéo xuống mục **Artifacts** và tải `video-01`, `video-02`... Mỗi artifact là kết quả của một video gốc, kèm 2 ảnh thumbnail đẹp nhất cho mỗi video thành phẩm trong thư mục `anh/` (đổi số ảnh ở ô `images`, 0 = không chụp). Ảnh chọn từ mọi clip POSE của video gốc, loại tay che mặt / trùng tư thế / chuyển động mạnh; ô `ai = anh` (mặc định) cho AI local qwen3-vl chấm lại như thumbnail, `none` để bỏ AI cho nhanh (danh sách số thứ tự ↔ tên video nằm ở trang tóm tắt của lần chạy).

Giới hạn:
- Máy GitHub không có GPU nên gympose cắt clip chậm hơn Colab (video 30 phút mất khoảng 12–20 phút). Mỗi job chạy tối đa khoảng 6 giờ.
- Mặc định chấm cảnh bằng chỉ số hình ảnh (`ai = none`). Chọn `ollama` thì AI xem hình trên CPU, rất chậm.
- Repo public nên log và artifact ai có tài khoản GitHub cũng xem và tải được. Artifact tự xoá sau `retention_days` ngày (mặc định 7).

Tải video về máy tự động: bấm đúp `scripts/tai_video.bat`, dán run id hoặc link run (để trống = tải mọi lần chạy mới chưa tải). Script tải artifact, giải nén video vào thư mục theo **ngày tải** `%USERPROFILE%\Videos\VideoFactory\YYYY-MM-DD\`, ảnh vào `...\YYYY-MM-DD\anh\<tên video>\` (`--no-anh` để bỏ ảnh), rồi xoá zip; rớt mạng thì tự tải tiếp; artifact đã tải được nhớ trong `.da_tai.json` nên không tải lại. Cần GitHub CLI đã đăng nhập (`winget install GitHub.cli`, `gh auth login`).

Chạy thử job trên máy: `python local_ai_video_factory/scripts/gha_job.py --link <thư mục hoặc link> --out out [--no-extract] [--fx]` (chạy từ gốc repo).

## 3. Model

- Mặc định dùng `qwen3-vl:4b-instruct` (`model.name`): Qwen3-VL 4B bản *instruct*. Tag `qwen3-vl:4b` mặc định là bản *thinking*: Ollama vẫn cho nó "suy nghĩ" khoảng 1000 token mỗi ảnh dù đã tắt, nên chậm hơn 6–7 lần (đo trên T4: 60s so với 8s mỗi scene). Có thể đổi sang model vision khác có trên Ollama.
- Runtime Colab mới sẽ phải tải lại model. Muốn giữ model trên Drive thì đặt `"model": {"models_dir": "/content/drive/MyDrive/VideoFactory/ollama_models"}`. Cách này tải 1 lần nhưng mỗi lần nạp model từ Drive sẽ chậm hơn.
- Model chỉ được gửi **ảnh frame đại diện** đã thu nhỏ (`image_max_side`), không gửi cả video.
- Ollama trả JSON theo schema (`format`). JSON sai thì hỏi lại tối đa `max_retries` lần. Mốc thời gian vượt khỏi scene thì bị kẹp lại. Model không trả được kết quả thì dùng điểm heuristic, và mô tả để trống (không bịa nội dung).
- Kết quả AI được cache trong SQLite theo (hash video, model@digest, scene). Chạy lại sẽ không phân tích lại; đổi model thì phân tích lại.
- GPU < 6 GB (`performance.low_vram_gb`) hoặc CPU: tự giảm kích thước ảnh, context và số frame mỗi scene.
- Trước khi chạy Whisper, model vision được unload (`keep_alive: 0`) để nhường VRAM.

## 4. Các thông số quan trọng (`config/settings.yaml`)

| Mục | Ý nghĩa |
|---|---|
| `video.target_duration / min_duration / max_duration` | Thời lượng mục tiêu / tối thiểu / tối đa |
| `video.framing` | `auto` (video ngang → nền mờ, dọc/vuông → crop theo chủ thể), `crop`, `blur_fill` |
| `video.preset` | `fast` / `balanced` / `high` (chất lượng x264) |
| `editing.grouping` | `auto` (gom video ngắn chung 1 output, video dài ra riêng), `combined`, `per_video` |
| `editing.group_by_source` | Gom clip theo video gốc (dựa vào tên clip `<tên gốc>__TAP__...` do bước trích xuất đặt). `account` (mặc định): cùng tài khoản `TK <tên> YYYY MM DD ...` → **1 video thành phẩm**, mọi buổi/part của tài khoản đó gom chung. `account_date`: cùng tài khoản + cùng ngày. `file`: mỗi file gốc riêng. `none`: tắt. Clip tự bỏ vào `input/` (không có tên dạng này) vẫn gom theo `grouping` |
| `editing.transition` | Tên hiệu ứng `xfade` của FFmpeg: `fade`, `dissolve`, `slideleft`... |
| `editing.transition_mix` | Trộn nhiều kiểu chuyển cảnh theo tỉ lệ, vd `{cut: 0.6, fadewhite: 0.4}` |
| `editing.beat_sync / beats_per_cut` | Cắt đúng beat nhạc, mỗi 1/2/4 beat |
| `editing.hook_max_seconds` | Clip mở đầu dài tối đa |
| `style_profile` | Đường dẫn `style.json` học từ video mẫu (cell 4B tự điền) |
| `editing.auto_subtitle` | Phụ đề tự động khi clip có lời nói |
| `editing.text_overlay` | Tiêu đề ngắn ở đầu video, AI viết từ mô tả thật của scene |
| `audio.*` | Âm lượng nhạc, ducking, fade, loudnorm |
| `scanner.stable_seconds` | File phải đứng yên N giây mới xử lý (tránh file đang upload dở) |
| `automation.max_retries` | Số lần thử lại video/render lỗi |

### Ví dụ: 10 video buổi tập
`raw/` có `TK hung dang fitness 2026 06 17 ....mp4`, `TK hung dang fitness 2026 06 18 ....mp4`, `TK jordan cao 2026 06 17 ..._part16.mp4`...
1. Cell 3B cắt từng video → `segments/segments_<tên gốc>/` → chép clip TAP/POSE sang `input/` thành `<tên gốc>__TAP__001_....mp4`.
2. Pipeline phân tích từng clip, rồi gom theo tài khoản: mọi clip của `hung dang fitness` → 1 video, `jordan cao` → 1 video.
3. Mỗi video chọn tối đa `editing.max_scenes` (15) cảnh hay nhất, dài `target_duration` (35s, tối đa 60s).
Lần chạy sau thêm buổi mới của cùng tài khoản → clip mới thành **1 video mới** (clip cũ đã dùng không bị gom lại).

## 4b. Nhạc, chuyển cảnh và học phong cách từ video mẫu

**Cắt theo beat** (`editing.beat_sync: true`, mặc định bật):
- Tìm BPM và beat của bài nhạc được chọn trong `music/` (numpy + FFmpeg, không gửi nhạc đi đâu), rồi chỉnh độ dài từng clip để điểm cắt (giữa chuyển cảnh) rơi đúng beat.
- `beats_per_cut`: cắt mỗi 1 / 2 / 4 beat. Nhạc ít nhịp rõ (độ tin cậy < `beat_min_confidence`) thì không ép.
- Kết quả ghi trong `.plan.json` → `beat_sync` (BPM, số điểm cắt khớp beat).

**Chuyển cảnh trộn** (`editing.transition_mix`), ví dụ `{cut: 0.6, fadewhite: 0.4}`:
- `cut` = cắt thẳng, `fadewhite` = chớp flash trắng (dài `flash_duration`), `fadeblack` = chớp đen, `fade` = hoà tan.
- Chọn theo hash nên render lại vẫn ra y hệt.

**Học phong cách** (cell 4B, hoặc `python scripts/learn_style.py --dir reference --out state/style`):
- Bỏ 5–20 video viral mẫu vào `VideoFactory/reference/`. Chỉ **đo số liệu**, không dùng hình/nhạc của video mẫu.
- Đo: độ dài shot (trung vị, p10, p90), hook, số cắt/phút, kiểu chuyển cảnh ở mỗi điểm cắt (cut / flash / black / dissolve), BPM, tỉ lệ cắt đúng beat (so với xác suất trúng ngẫu nhiên), độ to LUFS.
- Suy ra `style.json`: thời lượng, độ dài clip, hook, `transition_mix`, `beat_sync`, `beats_per_cut`, `max_scenes`, `target_lufs`. Thứ tự ưu tiên: `settings.yaml` < `style.json` < `SETTINGS_OVERRIDES` trong notebook.
- Tối đa 24 clip / video để không tràn RAM khi render (đo: 15 clip 2.4 GB, 24 clip 3.4 GB ở 1080×1920). Nhịp quá dày thì rút ngắn thời lượng.
- Chưa đo: zoom/whip, speed ramp, hiệu ứng chữ, sound effect, màu. Cách đo nhịp cắt phỏng theo `open-edits/reverse-engineer` (MIT).

**Punch zoom + sound effect** (mặc định **tắt**; bật bằng `editing.punch_zoom: true`, `sfx.enabled: true`):
- Punch zoom: hình phóng to nhanh `punch_zoom_amount` (12%) rồi trở về trong `punch_zoom_duration` (0.3s). Xảy ra ngay điểm cắt (đỉnh flash) và mỗi `punch_every_beats` beat bên trong clip. Render bằng `zoompan`. Đo ở 24 clip 1080×1920: thêm 0.17 GB RAM, chậm hơn ~7%.
- Sound effect: whoosh trước chuyển cảnh flash/fade, tiếng dập bass ở flash, ở khung đầu và mỗi `hit_every_cuts` lần cắt thẳng.
  - Âm thanh **tự tổng hợp** bằng numpy (không bản quyền), hoặc dùng file của bạn trong `sfx_folder` (`whoosh*.wav`, `hit*.wav`).
  - Mọi SFX ghép sẵn thành 1 file WAV, FFmpeg chỉ thêm 1 input. Lần render "an toàn" (bỏ chuyển cảnh) tự tính lại thời điểm.
- **So sánh A/B:** `notebooks/video_factory_fx_colab.ipynb` lấy video notebook chính đã xong (`output/*.plan.json`) và render lại cùng clip, cùng nhạc, chỉ thêm hiệu ứng, ra `output_fx/`, kèm bản ghép A|B trong `compare/`.
  - Không cần GPU/Ollama, nên chạy song song với notebook chính được.
  - Code tương ứng: `src/fx_rerender.py`.

## 5. Resume và chống trùng

- Mỗi video được nhận dạng bằng hash nội dung, nên đổi tên file vẫn bị coi là trùng.
- Trạng thái nằm trong `state/jobs.sqlite` (bản trên Drive được đồng bộ an toàn bằng sqlite backup + ghi atomic).
- Colab bị ngắt thì chạy lại notebook:
  - Video đã phân tích xong không làm lại.
  - Render đang dở dùng **đúng edit plan cũ** (plan_hash giống hệt).
  - Job đang ở bước `analyzing` hoặc `planning` quay về chạy lại.
- Job lỗi tự thử lại tối đa `automation.max_retries` lần, qua các lần chạy.
- Render tự thử lại 3 mức: đầy đủ → an toàn (không zoom, không chuyển cảnh) → tối giản (không phụ đề, logo, loudnorm). QC không đạt thì render lại một lần nữa ở mức an toàn.

## 6. Xử lý sự cố

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| Cell 1 báo không có GPU | Đổi runtime sang T4 GPU. Chạy CPU vẫn được nhưng rất chậm |
| Clone lỗi | Thiếu Secret `github_token`, chưa bật Notebook access, hoặc token hết hạn |
| Cell 7 tải model lỗi | Mạng chập chờn: chạy lại cell 7 |
| Cell 8 `gpu: False` | Model nạp lên RAM. Kiểm tra runtime GPU; VRAM bị chiếm thì Restart runtime |
| Video `invalid` | File hỏng hoặc không đọc được (xem cột `loi` ở cell 10) |
| Video `duplicate` | Trùng nội dung với video đã xử lý, nên bỏ qua |
| Video chưa được xử lý | Có thể đang upload (kích thước còn thay đổi). Lần quét sau sẽ lấy |
| Chưa ra output dù đã analyzed | Tổng nội dung dùng được < `min_source_seconds`; hệ thống chờ thêm video để gom |
| Render lỗi | Xem `state/logs/ffmpeg.log` và cột `render_error` ở cell 12 |
| Không có phụ đề | Video không có tiếng, hoặc lời nói < `min_speech_ratio`. Không tạo phụ đề giả |
| Muốn làm lại từ đầu | Xoá `VideoFactory/state/` (mất toàn bộ tiến độ và cache AI) |

## 7. Cấu trúc thư mục

```
local_ai_video_factory/
├── notebooks/video_factory_colab.ipynb       (notebook chính)
├── notebooks/video_factory_fx_colab.ipynb    (so sánh A/B: zoom + sound effect)
├── config/settings.yaml
├── src/            environment, drive_manager, job_manager, video_scanner, scene_detector,
│                   frame_extractor, ai_analyzer, clip_ranker, story_generator, edit_planner,
│                   subtitle_generator, audio_processor, video_renderer, quality_checker, pipeline,
│                   beat_detector, style_learner, fx (punch zoom + SFX), fx_rerender (A/B)
├── scripts/run_pipeline.py
├── tests/          test_units, test_integration (FFmpeg thật + Ollama giả), test_subtitles_real
├── output_examples/
└── requirements.txt
```

## 8. Test

```bash
python -m pytest -q                       # tất cả
python -m pytest -q tests/test_units.py   # chỉ unit
```

Các test tự sinh video bằng FFmpeg (`lavfi`): ngang, dọc, letterbox, có/không tiếng, cảnh đen đầu, file hỏng, file trùng.
Ollama được giả lập bằng một HTTP server nhỏ, có các chế độ: OK, JSON sai lần đầu, thiếu model, timestamp ngoài phạm vi.

Kết quả chạy thật: xem [TEST_REPORT.md](TEST_REPORT.md).

## 9. Giới hạn

- Qwen3-VL 4B hiểu nội dung ở mức khá. Tiêu đề và overlay chỉ được viết từ mô tả AI thật; không có mô tả thì bỏ trống.
- Video rất dài (> 10–15 phút) sẽ phân tích lâu. Mỗi video tối đa `scene.max_scenes_per_video` scene được gửi AI.
- Nhạc nền chỉ lấy từ `music/` của bạn. Bạn tự chịu trách nhiệm về bản quyền nhạc mình bỏ vào.
- Không có chức năng đăng lên mạng xã hội (theo yêu cầu).
