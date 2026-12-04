"""Google Drive: mount (Colab), tao cau truc thu muc, dong bo state (SQLite) len/xuong Drive,
copy thanh pham ra Drive.

SQLite KHONG chay truc tiep tren Drive FUSE (khoa file + ghi nho le de hong DB). Cach lam:
DB lam viec o temp_folder (local), dinh ky + sau moi job chep NGUYEN TU len state_folder tren Drive.
Khi khoi dong: neu ban tren Drive moi hon ban local -> keo ve (runtime moi sau khi bi ngat)."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .utils import LOG, atomic_copy, ensure_dirs


class DriveManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.input = Path(cfg["input_folder"])
        self.output = Path(cfg["output_folder"])
        self.music = Path(cfg["music_folder"]) if cfg.get("music_folder") else None
        self.state = Path(cfg["state_folder"])
        self.temp = Path(cfg["temp_folder"])
        self.local_db = self.temp / "state" / "jobs.sqlite"
        self.remote_db = self.state / "jobs.sqlite"
        self._last_sync = 0.0

    # -------------------------------------------------------------- mount
    @staticmethod
    def mount(mount_point: str = "/content/drive") -> bool:
        try:
            from google.colab import drive  # type: ignore
        except ImportError:
            LOG.info("Khong phai Colab - bo qua mount Drive (dung duong dan local)")
            return False
        if Path(mount_point, "MyDrive").exists():
            return True
        drive.mount(mount_point)
        return Path(mount_point, "MyDrive").exists()

    def prepare(self) -> None:
        ensure_dirs(self.input, self.output, self.state, self.temp, self.temp / "state",
                    self.state / "logs", self.state / "plans")
        if self.music:
            ensure_dirs(self.music)

    # -------------------------------------------------------------- state sync
    def restore_state(self) -> str:
        """Keo DB tu Drive ve local neu Drive moi hon (hoac local chua co)."""
        if not self.remote_db.exists():
            return "moi (chua co state tren Drive)"
        if not self.local_db.exists() or self.remote_db.stat().st_mtime > self.local_db.stat().st_mtime + 1:
            atomic_copy(self.remote_db, self.local_db)
            return f"phuc hoi tu Drive ({self.remote_db})"
        return "dung ban local (moi hon Drive)"

    def sync_state(self, force: bool = False) -> bool:
        """Chep DB len Drive bang SQLite backup API (nhat quan ca khi dang ghi), toi da moi N giay."""
        every = float(self.cfg["automation"].get("state_sync_seconds", 30))
        if not force and time.time() - self._last_sync < every:
            return False
        if not self.local_db.exists():
            return False
        snap = self.local_db.with_suffix(".snapshot")
        src = sqlite3.connect(self.local_db)
        dst = sqlite3.connect(snap)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        try:
            atomic_copy(snap, self.remote_db)
            self._last_sync = time.time()
            return True
        except OSError as e:
            LOG.warning("Khong chep duoc state len Drive: %s", e)
            return False

    # -------------------------------------------------------------- outputs
    def publish_output(self, local_file: Path, name: str) -> Path:
        dst = self.output / name
        if dst.resolve() != Path(local_file).resolve():
            atomic_copy(local_file, dst)
        return dst

    def list_music(self, exts=(".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac")) -> list[Path]:
        if not self.music or not self.music.is_dir():
            return []
        return sorted(p for p in self.music.iterdir() if p.is_file() and p.suffix.lower() in exts)
