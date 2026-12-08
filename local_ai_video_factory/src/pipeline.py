"""Bo dieu phoi: quet -> phan tich (scene + AI) -> gom nhom -> edit plan -> render -> QC -> xuat ra Drive.

Moi buoc ghi trang thai vao SQLite (chep len Drive dinh ky) => Colab bi ngat thi chay lai la tiep tuc:
- video da 'analyzed' khong phan tich lai (cache AI theo hash + model version);
- render da 'completed' khong render lai; edit plan da luu duoc dung lai.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import time
from pathlib import Path

import requests

from . import edit_planner, quality_checker, video_renderer
from .ai_analyzer import OllamaClient, SceneAnalyzer
from .clip_ranker import Candidate, select
from .config import Cfg
from .drive_manager import DriveManager
from .frame_extractor import extract_for_scenes
from .job_manager import JobManager
from .scene_detector import Scene, detect_scenes, filter_scenes
from .story_generator import build_story
from .subtitle_generator import SubtitleGenerator, write_ass
from .utils import LOG, atomic_write_text, safe_name, setup_logging, text_hash
from .video_scanner import (analysis_source, check_stable, content_shape, detect_letterbox, hash_file,
                            list_candidates, probe_video)


_SEP = r"[\s_.\-]+"
_TK_RE = re.compile(r"^\s*TK" + _SEP + r"(?P<acc>.+?)" + _SEP +
                    r"(?P<y>\d{4})[\s_.\-](?P<m>\d{1,2})[\s_.\-](?P<d>\d{1,2})(?!\d)", re.I)


_VARIANT_RE = re.compile(r"^(?P<base>r_[0-9a-f]+)_v(?P<k>\d+)$")


def render_variant(rid: str) -> tuple[str, int]:
    """'r_abc' -> ('r_abc', 1); 'r_abc_v3' -> ('r_abc', 3). Cac ban cua cung 1 nhom clip."""
    m = _VARIANT_RE.match(rid)
    return (m["base"], int(m["k"])) if m else (rid, 1)


def source_key(name: str, mode: str = "account") -> str | None:
    """Khoa gom nhom theo video goc. None = khong xac dinh (gom theo thu tu nhu cu).
    Ten clip tu buoc trich xuat: '<ten goc>__<NHAN>__<clip>.mp4'. Ten goc kieu
    'TK hung dang fitness 2026 06 17 12 38 20_part02' / 'TK_tuanteps_2026.06.24_20-32-04'."""
    if not mode or mode == "none":
        return None
    stem = Path(name).stem
    has_src = "__" in stem
    src = stem.split("__")[0] if has_src else stem
    m = _TK_RE.match(src)
    if m and mode in ("account", "account_date"):
        acc = re.sub(_SEP, " ", m["acc"]).strip().lower()
        if mode == "account_date":
            acc += f" {int(m['y']):04d}-{int(m['m']):02d}-{int(m['d']):02d}"
        return "tk:" + acc
    if not has_src:
        return None                         # clip tu bo vao input/ -> khong biet nguon
    base = re.sub(r"[_\s-]*part\d+$", "", src, flags=re.I)
    return "file:" + re.sub(_SEP, " ", base).strip().lower()


class Pipeline:
    def __init__(self, cfg: Cfg, profile: dict | None = None, client: OllamaClient | None = None,
                 stable_recheck: float = 2.0):
        self.cfg = cfg
        self.profile = profile or {}
        self.drive = DriveManager(cfg)
        self.drive.prepare()
        log_file = self.drive.state / "logs" / f"pipeline_{dt.date.today().isoformat()}.log"
        setup_logging(log_file)
        self.ffmpeg_log = self.drive.state / "logs" / "ffmpeg.log"
        state_msg = self.drive.restore_state() if cfg["automation"].get("resume_enabled", True) else "tat resume"
        self.jobs = JobManager(self.drive.local_db, on_commit=self.drive.sync_state)
        rec = self.jobs.recover_interrupted()
        LOG.info("State: %s | job dang do duoc dua ve: %s", state_msg, rec)
        if cfg["automation"].get("auto_retry", True):
            n = self.jobs.retry_failed(int(cfg["automation"]["max_retries"]))
            if any(n.values()):
                LOG.info("Thu lai job loi (chua qua %s lan): %s", cfg["automation"]["max_retries"], n)
        m = cfg["model"]
        if client is None and m.get("provider", "ollama") == "ollama":
            client = OllamaClient(m["host"], m["name"], float(m["temperature"]), float(m["timeout"]),
                                  int(self.profile.get("num_ctx", m["num_ctx"])), str(m.get("keep_alive", "30m")),
                                  int(m.get("max_tokens", 768)))
        self.client = client
        self.stable_recheck = stable_recheck
        self.temp = Path(cfg["temp_folder"])
        self._subs: SubtitleGenerator | None = None

    # ================================================================ 1. scan
    def scan(self) -> dict:
        sc = self.cfg["scanner"]
        paths = list_candidates(self.drive.input, sc["extensions"])
        items = check_stable(paths, float(sc["stable_seconds"]), self.stable_recheck)
        stat = {"found": len(paths), "new": 0, "uploading": 0, "invalid": 0, "duplicate": 0, "known": 0}
        for it in items:
            if it.status == "uploading":
                stat["uploading"] += 1
                continue
            known = self.jobs.find_by_path(str(it.path))
            if known and known.get("size") == it.size:
                stat["known"] += 1
                continue
            if it.status == "invalid":
                vid = "bad_" + text_hash(str(it.path), it.size)
                if self.jobs.add_video(vid, str(it.path), it.path.name, it.size, "invalid", error=it.reason):
                    stat["invalid"] += 1
                continue
            try:
                vid = hash_file(it.path)
            except OSError as e:
                LOG.warning("Khong doc duoc %s: %s", it.path.name, e)
                continue
            existing = self.jobs.get_video(vid)
            if existing:
                if existing["path"] != str(it.path):
                    stat["duplicate"] += 1
                    self.jobs.log("duplicate", vid, f"{it.path} trung voi {existing['path']}")
                    LOG.info("  TRUNG: %s = %s (bo qua)", it.path.name, existing["name"])
                continue
            info, err = probe_video(it.path, float(sc["min_duration"]))
            if info is None:
                self.jobs.add_video(vid, str(it.path), it.path.name, it.size, "invalid", error=err)
                stat["invalid"] += 1
                LOG.warning("  LOI: %s - %s", it.path.name, err)
                continue
            self.jobs.add_video(vid, str(it.path), it.path.name, it.size, "pending", meta=info.to_dict())
            stat["new"] += 1
            LOG.info("  MOI: %s | %.1fs %dx%d %s %.0ffps %s", it.path.name, info.duration, *info.display_wh,
                     info.vcodec, info.fps, "co tieng" if info.has_audio else "KHONG tieng")
        return stat

    # ================================================================ 2. analyze
    def _analyzer(self) -> SceneAnalyzer:
        if not hasattr(self, "_an"):
            self._an = SceneAnalyzer(self.client, self.jobs, int(self.cfg["model"].get("max_retries", 3)),
                                     float(self.cfg["editing"]["min_clip_duration"]),
                                     bool(self.cfg["model"].get("fallback_heuristic", True)))
            LOG.info("Phan tich bang: %s", self._an.model_key if self._an.ai_ok else "HEURISTIC (khong co AI)")
        return self._an

    def _seen_hashes(self, exclude: str) -> list[str]:
        out = []
        for v in self.jobs.videos("analyzed"):
            if v["id"] == exclude:
                continue
            for s in v.get("scenes") or []:
                if not s.get("skip_reason") and (s.get("metrics") or {}).get("dhash"):
                    out.append(s["metrics"]["dhash"])
        return out

    def analyze_video(self, v: dict) -> bool:
        vid, path = v["id"], Path(v["path"])
        self.jobs.update_video(vid, status="analyzing")
        an = self._analyzer()
        t0 = time.time()
        try:
            if not path.exists():
                raise FileNotFoundError(f"file nguon da bi xoa: {path}")
            from .utils import MediaInfo
            meta = v.get("meta") or {}
            info = MediaInfo(**{k: meta[k] for k in MediaInfo.__dataclass_fields__ if k in meta})
            crop = meta.get("crop", "unset")
            if crop == "unset":
                crop = detect_letterbox(path, info)
                meta["crop"] = crop
                meta["content_shape"] = content_shape(info, crop)
                self.jobs.update_video(vid, meta=meta)
            src = analysis_source(path, info, self.temp / "proxy", vid)
            scenes = detect_scenes(src, info.duration, info.fps, self.cfg)
            W, H = info.display_wh
            crop_frac = (crop["x"] / W, crop["y"] / H, crop["w"] / W, crop["h"] / H) if crop else None
            frames_dir = self.temp / "frames" / vid
            extract_for_scenes(src, scenes, frames_dir,
                               int(self.profile.get("frames_per_scene", self.cfg["scene"]["frames_per_scene"])),
                               int(self.profile.get("image_max_side", self.cfg["model"]["image_max_side"])),
                               crop_frac)
            filter_scenes(scenes, self.cfg, self._seen_hashes(vid))
            usable = [s for s in scenes if not s.skip_reason]
            LOG.info("  %s: %d scene, dung duoc %d", path.name, len(scenes), len(usable))
            out = []
            for s in scenes:
                d = s.to_dict()
                if not s.skip_reason:
                    d["ai"] = an.analyze(vid, path.name, s)
                out.append(d)
            for d in out:                       # frame tam khong luu vao DB
                (d.get("metrics") or {}).pop("frames", None)
            self.jobs.update_video(vid, status="analyzed", scenes=out, model_version=an.model_key, error=None)
            shutil.rmtree(frames_dir, ignore_errors=True)
            LOG.info("  -> xong %s (%.0fs) | AI %s", path.name, time.time() - t0, an.stats)
            return True
        except Exception as e:  # noqa: BLE001
            LOG.exception("  Phan tich %s loi", path.name)
            self.jobs.fail_video(vid, f"{type(e).__name__}: {e}")
            return False

    # ================================================================ 3. group
    def _usable_seconds(self, v: dict) -> float:
        tot = 0.0
        mx = float(self.cfg["editing"]["max_clip_duration"])
        for s in v.get("scenes") or []:
            a = s.get("ai")
            if s.get("skip_reason") or not a or a.get("story_role") == "skip":
                continue
            tot += min(mx, float(a["recommended_end"]) - float(a["recommended_start"]))
        return tot

    def group(self, flush: bool = True) -> list[str]:
        e, vcfg = self.cfg["editing"], self.cfg["video"]
        mode = e.get("grouping", "auto")
        target, min_d = float(vcfg["target_duration"]), float(vcfg["min_duration"])
        vids = [v for v in self.jobs.unassigned_analyzed() if self._usable_seconds(v) > 0]
        none_usable = [v for v in self.jobs.unassigned_analyzed() if self._usable_seconds(v) <= 0]
        for v in none_usable:
            self.jobs.update_video(v["id"], render_id="none", error="khong co scene dung duoc")
        groups: list[list[dict]] = []
        pool: list[dict] = []
        by_src: dict[str, list[dict]] = {}
        src_mode = e.get("group_by_source", "none")
        for v in list(vids):
            k = source_key(v["name"], src_mode)
            if k:
                by_src.setdefault(k, []).append(v)
                vids.remove(v)
        for k, g in by_src.items():
            if not flush and sum(self._usable_seconds(v) for v in g) < min_d:
                continue                    # che do watch: doi them clip cung nguon
            groups.append(g)                # moi nguon (vd 1 tai khoan TK) -> 1 video thanh pham
        for v in vids:
            if mode == "per_video" or (mode == "auto" and self._usable_seconds(v) >= target):
                groups.append([v])
            else:
                pool.append(v)
        maxn = int(e.get("max_videos_per_output", 12))
        while pool:
            chunk = pool[:maxn]
            if sum(self._usable_seconds(v) for v in chunk) < min_d and not flush:
                break                       # che do watch: doi them video cho du thoi luong
            groups.append(chunk)
            pool = pool[maxn:]
        # nhom qua it noi dung -> KHONG xuat video vai giay; giu video cho lan sau (them video moi se du)
        min_src = float(vcfg.get("min_source_seconds") or min_d * 0.5)
        keep = []
        for g in groups:
            have = sum(self._usable_seconds(v) for v in g)
            if have < min_src:
                LOG.info("Chua du noi dung (%.1fs < %.1fs) cho: %s -> cho them video", have, min_src,
                         ", ".join(v["name"] for v in g)[:150])
                continue
            keep.append(g)
        groups = keep
        rids = []
        n_var = max(1, int(e.get("videos_per_group", 1) or 1))
        for g in groups:
            ids = sorted(v["id"] for v in g)
            base = "r_" + text_hash(ids)
            for k in range(1, n_var + 1):          # ban 2, 3...: uu tien clip chua dung o ban truoc
                rid = base if k == 1 else f"{base}_v{k}"
                self.jobs.create_render(rid, ids, self._analyzer().model_key)
                rids.append(rid)
            LOG.info("Nhom %s: %d video (%s) -> %d ban", base, len(g), ", ".join(v["name"] for v in g)[:150],
                     n_var)
        return rids

    def _sibling_clips(self, rid: str) -> list[list[str]]:
        """Danh sach clip (key) cua tung ban truoc trong cung nhom (ban 1, 2, ... k-1)."""
        base, k = render_variant(rid)
        out = []
        for j in range(1, k):
            sib = self.jobs.get_render(base if j == 1 else f"{base}_v{j}")
            out.append([c["key"] for c in ((sib or {}).get("plan") or {}).get("selection", {}).get("chosen", [])])
        return out

    # ================================================================ 4. plan
    def _candidates(self, video_ids: list[str]) -> list[Candidate]:
        out = []
        for vid in video_ids:
            v = self.jobs.get_video(vid)
            if not v:
                continue
            meta = v.get("meta") or {}
            for s in v.get("scenes") or []:
                if s.get("skip_reason") or not s.get("ai"):
                    continue
                out.append(Candidate(vid, v["name"], v["path"], Scene.from_dict(s), s["ai"],
                                     bool(meta.get("has_audio")), meta.get("content_shape") or meta.get("orientation", "landscape"),
                                     meta.get("crop") or None))
        return out

    def _beat_sync(self, story, music_path: str, rid: str):
        """Cat clip dung beat nhac. Tra (story, music_offset, info). Nhac khong ro beat -> giu nguyen."""
        from .beat_detector import beat_grid, detect_beats
        from .story_generator import choose_transition, snap_to_beats
        e, vcfg = self.cfg["editing"], self.cfg["video"]
        info = detect_beats(music_path, Path(self.cfg["state_folder"]) / "beats")
        min_conf = float(e.get("beat_min_confidence", 0.1))
        if not info["beats"] or info["confidence"] < min_conf:
            LOG.info("  beat sync: bo qua (bpm=%.0f, tin cay %.2f < %.2f)", info["bpm"], info["confidence"], min_conf)
            return story, 0.0, {"applied": False, "bpm": info["bpm"], "confidence": info["confidence"]}
        period = 60.0 / info["bpm"]
        offset = info["beats"][0] if info["beats"][0] < 2 * period else 0.0   # video bat dau dung 1 beat
        total = sum(c.duration for c in story.clips) + 10
        grid = beat_grid(info, total, offset, int(e.get("beats_per_cut", 1)))
        trans = [choose_transition(rid, i, e)[1] for i in range(len(story.clips))]
        clips, hit = snap_to_beats(story.clips, grid, trans, float(e["min_clip_duration"]),
                                   float(e["max_clip_duration"]), float(e.get("hook_max_seconds") or 3.0))
        story.clips = clips
        LOG.info("  beat sync: %.1f BPM, %d/%d diem cat dung beat", info["bpm"], hit, len(clips))
        all_beats = beat_grid(info, total, offset, 1)
        return story, offset, {"applied": True, "bpm": info["bpm"], "confidence": info["confidence"],
                               "beats_per_cut": int(e.get("beats_per_cut", 1)), "snapped": hit,
                               "clips": len(clips), "music_offset": round(offset, 3), "_beats": all_beats}

    def plan_render(self, rid: str) -> dict:
        r = self.jobs.get_render(rid)
        self.jobs.update_render(rid, status="planning")
        e, vcfg = self.cfg["editing"], self.cfg["video"]
        cands = self._candidates(r["video_ids"])
        sibs = [x for x in self._sibling_clips(rid) if x]
        if sibs:
            mx = float(e["max_clip_duration"])
            secs = lambda cs: sum(min(mx, c.scene.duration) for c in cs)     # noqa: E731
            used = {k_ for x in sibs for k_ in x}
            fresh = [c for c in cands if c.key not in used]
            if secs(fresh) >= float(vcfg["min_duration"]):
                LOG.info("  %s: bo %d clip da dung o ban truoc, con %d clip moi", rid, len(cands) - len(fresh),
                         len(fresh))
                cands = fresh
            else:
                # het clip moi: clip moi + 1 phan clip cua MOI ban truoc (chon ngau nhien co dinh theo ban)
                # -> ban nay khong trung han ban nao truoc do
                take: set[str] = set()
                for x in sibs:
                    n = -(-len(x) // len(sibs))
                    take |= set(sorted(x, key=lambda k_: text_hash(rid, k_))[:n])
                mixed = [c for c in cands if c.key not in used or c.key in take]
                if secs(mixed) >= float(vcfg["min_duration"]):
                    cands = mixed
                LOG.info("  %s: chi con %.1fs clip moi -> tron voi %d clip cua cac ban truoc", rid, secs(fresh),
                         len(take))
        trans = float(e["transition_duration"]) if e.get("auto_transition") else 0.0
        chosen, rejected = select(cands, float(vcfg["target_duration"]), float(e["min_clip_duration"]),
                                  float(e["max_clip_duration"]), int(e["max_scenes"]), trans)
        if not chosen:
            raise ValueError("khong chon duoc scene nao (tat ca bi loai)")
        client = self.client if self._analyzer().ai_ok else None
        story = build_story(chosen, self.cfg, client)
        music = edit_planner.choose_music(self.drive.list_music(), rid) if e.get("auto_music") else (None, 0.0)
        music_offset, beat_info = 0.0, None
        if music[0] and e.get("beat_sync"):
            story, music_offset, beat_info = self._beat_sync(story, music[0], rid)
        logo = self.cfg.get("logo_path")
        beats = (beat_info or {}).pop("_beats", None)
        plan = edit_planner.build_plan(story, rid, self.cfg, music, logo, music_offset, beat_info, beats)
        durs = edit_planner.source_durations_from([c["source"] for c in plan["clips"]])
        plan, fixes = edit_planner.finalize_plan(plan, durs)
        if fixes:
            edit_planner.apply_fx(plan, self.cfg, beats)
        if plan["estimated_duration"] < float(vcfg["min_duration"]):
            plan["min_duration"] = round(plan["estimated_duration"], 2)
            plan["notes"] = [f"nguon chi du cho {plan['estimated_duration']:.1f}s (< min_duration)"]
        plan["selection"] = {
            "chosen": [{"key": c.key, "score": c.score, "final": c.final_score, "notes": c.notes} for c in chosen],
            "rejected": [{"key": c.key, "notes": c.notes[-2:]} for c in rejected][:80],
        }
        if fixes:
            LOG.info("  plan tu sua: %s", "; ".join(fixes))
        atomic_write_text(self.drive.state / "plans" / f"{rid}.json", json.dumps(plan, ensure_ascii=False, indent=2))
        self.jobs.update_render(rid, plan=plan, status="rendering", error=None)
        LOG.info("  plan %s: %s | %d clip, %.1fs, style=%s, nhac=%s", rid, plan["title"], len(plan["clips"]),
                 plan["estimated_duration"], plan["style"], Path(plan["audio"]["source"]).name
                 if plan["audio"]["source"] else "khong")
        return plan

    # ================================================================ 5. render + QC
    def _subtitles(self) -> SubtitleGenerator:
        if self._subs is None:
            s = self.cfg["subtitle"]
            self._subs = SubtitleGenerator(self.profile.get("whisper_model", s["model"]),
                                           self.profile.get("whisper_device", "cpu"), s.get("language"),
                                           int(s["max_chars_per_line"]), int(s["max_lines"]),
                                           float(s["min_speech_ratio"]))
        return self._subs

    def render_one(self, rid: str) -> bool:
        r = self.jobs.get_render(rid)
        plan = r.get("plan")
        work = self.temp / "render" / rid
        try:
            if not plan or r["status"] in ("pending", "planning"):
                plan = self.plan_render(rid)
            self.jobs.update_render(rid, status="rendering")
            W, H = self.cfg.width, self.cfg.height
            cues, sinfo = [], {"enabled": False, "reason": "tat"}
            if plan["subtitles"]["enabled"]:
                try:
                    cues, sinfo = self._subtitles().transcribe_plan(plan, self.temp)
                    self._subtitles().release()      # tra RAM/VRAM cho FFmpeg (render nhieu clip ton RAM)
                except Exception as e:  # noqa: BLE001 - phu de hong khong lam hong ca video
                    sinfo = {"enabled": False, "reason": f"loi whisper: {e}"}
                    LOG.warning("  phu de loi: %s", e)
            plan["subtitles"]["result"] = sinfo
            s = self.cfg["subtitle"]
            ass = write_ass(work / "subs.ass", W, H, cues, plan.get("overlay_text", ""),
                            float(self.cfg["editing"].get("overlay_seconds", 2.5)), s["font"], int(s["font_size"]))
            out_name = f"{dt.date.today():%Y%m%d}_{safe_name(plan.get('title') or 'video', 40)}_{rid[2:8]}{'' if render_variant(rid)[1] == 1 else f'_v{render_variant(rid)[1]}'}.mp4"
            local_out = work / out_name
            if not self.cfg["automation"].get("auto_render", True):
                self.jobs.update_render(rid, plan=plan, status="planning", error="auto_render=false")
                return False
            rr = video_renderer.render(plan, local_out, work, ass, self.cfg, self.ffmpeg_log)
            if not rr["ok"]:
                raise RuntimeError("render that bai: " + " || ".join(rr["errors"]))
            plan["render"] = rr
            self.jobs.update_render(rid, status="quality_check", plan=plan)
            qc = {"ok": True, "skipped": True}
            if self.cfg["automation"].get("auto_qc", True):
                need_audio = True
                # thoi luong ky vong = timeline thuc te cua lan render thanh cong (che do safe khong co
                # chuyen canh nen dai hon plan.estimated_duration)
                qc_plan = {**plan, "estimated_duration": rr["duration"]}
                qc = quality_checker.check(local_out, qc_plan, self.cfg, require_audio=need_audio)
                if not qc["ok"]:
                    LOG.warning("  QC khong dat: %s -> render lai che do an toan", qc["problems"])
                    fixed = dict(plan)
                    fixed["clips"] = [{**c, "zoom": False, "punch": [], "transition": "cut", "transition_duration": 0.0}
                                      for c in plan["clips"]]
                    fixed["estimated_duration"] = edit_planner.timeline_duration(fixed)
                    safe_cfg = Cfg({**self.cfg, "video": {**self.cfg["video"], "preset": "fast", "use_nvenc": False}})
                    rr2 = video_renderer.render(fixed, local_out, work, ass, safe_cfg, self.ffmpeg_log)
                    if rr2["ok"]:
                        qc = quality_checker.check(local_out, {**fixed, "estimated_duration": rr2["duration"]},
                                                   self.cfg, require_audio=need_audio)
                        plan = fixed if qc["ok"] else plan
                    if not qc["ok"]:
                        raise RuntimeError("QC khong dat sau khi render lai: " + "; ".join(qc["problems"]))
            final = self.drive.publish_output(local_out, out_name)
            atomic_write_text(self.drive.output / (final.stem + ".plan.json"),
                              json.dumps(plan, ensure_ascii=False, indent=2))
            self.jobs.update_render(rid, status="completed", plan=plan, qc=qc, output_path=str(final), error=None)
            self.drive.sync_state(force=True)
            LOG.info("  HOAN THANH: %s (%.1fs)", final, qc.get("duration", plan["estimated_duration"]))
            shutil.rmtree(work, ignore_errors=True)
            return True
        except Exception as e:  # noqa: BLE001
            LOG.exception("  Render %s loi", rid)
            self.jobs.fail_render(rid, f"{type(e).__name__}: {e}")
            self.drive.sync_state(force=True)
            return False

    def _unload_vision_model(self) -> None:
        """Go model vision (keep_alive=0) de tra RAM/VRAM cho whisper + FFmpeg; doi toi khi /api/ps het model."""
        if not self.client:
            return
        try:
            requests.post(f"{self.client.host}/api/generate", json={"model": self.client.model, "keep_alive": 0},
                          timeout=30)
            for _ in range(30):
                if not requests.get(f"{self.client.host}/api/ps", timeout=5).json().get("models"):
                    LOG.info("Da go %s khoi bo nho truoc khi render", self.client.model)
                    return
                time.sleep(1)
        except (requests.RequestException, ValueError):
            pass

    # ================================================================ run
    def run_once(self, flush: bool = True) -> dict:
        t0 = time.time()
        s = self.scan()
        LOG.info("Quet: %s", s)
        if not self.cfg["automation"].get("auto_process", True):
            return {"scan": s}
        pend = self.jobs.videos("pending")
        for i, v in enumerate(pend, 1):
            LOG.info("[%d/%d] Phan tich %s", i, len(pend), v["name"])
            self.analyze_video(v)
        rids = self.group(flush=flush)
        todo = [r["id"] for r in self.jobs.renders("pending", "planning", "rendering", "quality_check")]
        todo.sort(key=lambda x: render_variant(x)[1])  # ban 1 cua moi nhom lap plan truoc -> ban 2, 3 tranh clip
        # lap plan cho TAT CA render truoc (can AI de dat tieu de), roi moi go model vision khoi RAM/VRAM:
        # tren Colab, Ollama runner + FFmpeg + whisper chung 1 memory cgroup -> render nhieu clip bi OOM-kill
        for rid in todo:
            r = self.jobs.get_render(rid)
            if not r.get("plan") or r["status"] in ("pending", "planning"):
                try:
                    self.plan_render(rid)
                except Exception as e:  # noqa: BLE001
                    LOG.exception("  Lap plan %s loi", rid)
                    self.jobs.fail_render(rid, f"{type(e).__name__}: {e}")
        todo = [r["id"] for r in self.jobs.renders("rendering", "quality_check")]
        if todo:
            self._unload_vision_model()
        for rid in todo:
            LOG.info("Render %s", rid)
            self.render_one(rid)
        if self._subs:
            self._subs.release()
        self.drive.sync_state(force=True)
        res = {"scan": s, "analyzed": len(pend), "new_groups": len(rids), "rendered": len(todo),
               "seconds": round(time.time() - t0, 1), "summary": self.jobs.summary()}
        LOG.info("Xong luot: %s", res)
        return res

    def run(self) -> dict:
        a = self.cfg["automation"]
        if not a.get("watch", False):
            return self.run_once(flush=True)
        interval, idle_exit = float(a["watch_interval"]), float(a["watch_idle_exit"])
        last_new = time.time()
        res: dict = {}
        LOG.info("Che do WATCH: quet moi %.0fs, thoat sau %.0fs khong co video moi", interval, idle_exit)
        while True:
            res = self.run_once(flush=False)
            if res["scan"]["new"] or res["scan"]["uploading"]:
                last_new = time.time()
            if idle_exit and time.time() - last_new > idle_exit:
                LOG.info("Khong co video moi %.0fs -> gom phan con lai va thoat", idle_exit)
                res = self.run_once(flush=True)
                break
            time.sleep(interval)
        return res

    def close(self) -> None:
        self.drive.sync_state(force=True)
        self.jobs.close()
