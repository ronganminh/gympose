"""Quan ly job bang SQLite: trang thai tung video + tung video thanh pham, cache ket qua AI, retry, resume.

Bang `videos`  (1 dong / video nguon):  pending -> scanning -> analyzing -> analyzed | failed | invalid | duplicate
Bang `renders` (1 dong / video dau ra): pending -> planning -> rendering -> quality_check -> completed | failed
Bang `analysis` : cache ket qua AI theo (video_hash, model, scene_id) -> khong phan tich lai.

Moi video nguon co: id (= input hash), status, model_version, render_id (-> edit plan, output path), error, retries.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

VIDEO_STATES = ("pending", "scanning", "analyzing", "analyzed", "failed", "invalid", "duplicate")
RENDER_STATES = ("pending", "planning", "rendering", "quality_check", "completed", "failed")
# trang thai "dang lam do" -> khi resume dua ve buoc tuong ung de chay lai
_IN_PROGRESS_VIDEO = {"scanning": "pending", "analyzing": "pending"}
# render dang do: plan DA LUU -> giu "rendering" de render lai bang dung plan cu (khong lap plan moi)
_IN_PROGRESS_RENDER = {"planning": "pending", "rendering": "rendering", "quality_check": "rendering"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,            -- input hash
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    size INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    meta TEXT,                      -- JSON MediaInfo + letterbox
    scenes TEXT,                    -- JSON scene list (+ chi so hinh anh)
    model_version TEXT,
    render_id TEXT,
    duplicate_of TEXT,
    error TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS analysis (
    video_id TEXT NOT NULL, model TEXT NOT NULL, scene_id TEXT NOT NULL,
    result TEXT NOT NULL, source TEXT NOT NULL,   -- 'ai' | 'heuristic'
    created_at REAL,
    PRIMARY KEY (video_id, model, scene_id)
);
CREATE TABLE IF NOT EXISTS renders (
    id TEXT PRIMARY KEY,
    video_ids TEXT NOT NULL,        -- JSON list
    status TEXT NOT NULL DEFAULT 'pending',
    model_version TEXT,
    plan TEXT,                      -- JSON edit plan da validate
    output_path TEXT,
    qc TEXT,                        -- JSON ket qua QC
    error TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS events (
    ts REAL, kind TEXT, ref TEXT, message TEXT
);
"""


class JobManager:
    def __init__(self, db_path: str | Path, on_commit=None):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.on_commit = on_commit      # vd: DriveManager.sync_state

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        if self.on_commit:
            self.on_commit()

    def log(self, kind: str, ref: str, message: str) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO events VALUES (?,?,?,?)", (time.time(), kind, ref, message[:4000]))

    # ------------------------------------------------------------ resume
    def recover_interrupted(self) -> dict:
        """Job dang do khi runtime bi ngat -> dua ve trang thai chay lai duoc."""
        n = {"videos": 0, "renders": 0}
        with self.tx() as c:
            for st, back in _IN_PROGRESS_VIDEO.items():
                n["videos"] += c.execute("UPDATE videos SET status=?, updated_at=? WHERE status=?",
                                         (back, time.time(), st)).rowcount
            for st, back in _IN_PROGRESS_RENDER.items():
                n["renders"] += c.execute("UPDATE renders SET status=?, updated_at=? WHERE status=?",
                                          (back, time.time(), st)).rowcount
            # 'rendering' ma chua co plan -> lap plan lai
            c.execute("UPDATE renders SET status='pending' WHERE status='rendering' AND plan IS NULL")
        return n

    def retry_failed(self, max_retries: int) -> dict:
        n = {"videos": 0, "renders": 0}
        with self.tx() as c:
            n["videos"] = c.execute("UPDATE videos SET status='pending' WHERE status='failed' AND retries < ?",
                                    (max_retries,)).rowcount
            n["renders"] = c.execute("UPDATE renders SET status='pending' WHERE status='failed' AND retries < ?",
                                     (max_retries,)).rowcount
        return n

    # ------------------------------------------------------------ videos
    def get_video(self, vid: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
        return _row(r)

    def find_by_path(self, path: str) -> dict | None:
        return _row(self.conn.execute("SELECT * FROM videos WHERE path=? ORDER BY updated_at DESC",
                                      (path,)).fetchone())

    def add_video(self, vid: str, path: str, name: str, size: int, status: str = "pending",
                  meta: dict | None = None, error: str | None = None, duplicate_of: str | None = None) -> bool:
        """Them video moi. Tra False neu hash da ton tai (khong xu ly trung)."""
        now = time.time()
        with self.tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO videos (id,path,name,size,status,meta,error,duplicate_of,created_at,updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (vid, path, name, size, status, json.dumps(meta) if meta else None, error, duplicate_of, now, now))
            return cur.rowcount == 1

    def update_video(self, vid: str, **fields: Any) -> None:
        if not fields:
            return
        for k in ("meta", "scenes"):
            if k in fields and not isinstance(fields[k], (str, type(None))):
                fields[k] = json.dumps(fields[k])
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE videos SET {cols} WHERE id=?", (*fields.values(), vid))

    def fail_video(self, vid: str, error: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE videos SET status='failed', error=?, retries=retries+1, updated_at=? WHERE id=?",
                      (error[-4000:], time.time(), vid))

    def videos(self, *statuses: str) -> list[dict]:
        if statuses:
            q = f"SELECT * FROM videos WHERE status IN ({','.join('?' * len(statuses))}) ORDER BY created_at"
            rows = self.conn.execute(q, statuses).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM videos ORDER BY created_at").fetchall()
        return [_row(r) for r in rows]

    def unassigned_analyzed(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM videos WHERE status='analyzed' AND render_id IS NULL ORDER BY created_at").fetchall()
        return [_row(r) for r in rows]

    # ------------------------------------------------------------ analysis cache
    def get_analysis(self, vid: str, model: str, scene_id: str) -> dict | None:
        r = self.conn.execute("SELECT result, source FROM analysis WHERE video_id=? AND model=? AND scene_id=?",
                              (vid, model, scene_id)).fetchone()
        if not r:
            return None
        d = json.loads(r["result"])
        d["_source"] = r["source"]
        return d

    def put_analysis(self, vid: str, model: str, scene_id: str, result: dict, source: str) -> None:
        clean = {k: v for k, v in result.items() if not k.startswith("_")}
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO analysis VALUES (?,?,?,?,?,?)",
                      (vid, model, scene_id, json.dumps(clean, ensure_ascii=False), source, time.time()))

    # ------------------------------------------------------------ renders
    def create_render(self, rid: str, video_ids: list[str], model_version: str) -> None:
        now = time.time()
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO renders (id,video_ids,status,model_version,created_at,updated_at)"
                      " VALUES (?,?,?,?,?,?)", (rid, json.dumps(video_ids), "pending", model_version, now, now))
            c.executemany("UPDATE videos SET render_id=? WHERE id=?", [(rid, v) for v in video_ids])

    def get_render(self, rid: str) -> dict | None:
        return _row(self.conn.execute("SELECT * FROM renders WHERE id=?", (rid,)).fetchone())

    def update_render(self, rid: str, **fields: Any) -> None:
        for k in ("plan", "qc"):
            if k in fields and not isinstance(fields[k], (str, type(None))):
                fields[k] = json.dumps(fields[k], ensure_ascii=False)
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE renders SET {cols} WHERE id=?", (*fields.values(), rid))

    def fail_render(self, rid: str, error: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE renders SET status='failed', error=?, retries=retries+1, updated_at=? WHERE id=?",
                      (error[-4000:], time.time(), rid))

    def renders(self, *statuses: str) -> list[dict]:
        if statuses:
            q = f"SELECT * FROM renders WHERE status IN ({','.join('?' * len(statuses))}) ORDER BY created_at"
            rows = self.conn.execute(q, statuses).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM renders ORDER BY created_at").fetchall()
        return [_row(r) for r in rows]

    # ------------------------------------------------------------ report
    def summary(self) -> dict:
        v = dict(self.conn.execute("SELECT status, COUNT(*) FROM videos GROUP BY status").fetchall())
        r = dict(self.conn.execute("SELECT status, COUNT(*) FROM renders GROUP BY status").fetchall())
        return {"videos": v, "renders": r}

    def report_rows(self) -> list[dict]:
        rows = self.conn.execute("""
            SELECT v.name, v.id AS input_hash, v.status AS video_status, v.retries AS video_retries,
                   v.model_version, v.error AS video_error, r.id AS render_id, r.status AS render_status,
                   r.output_path, r.retries AS render_retries, r.error AS render_error
            FROM videos v LEFT JOIN renders r ON v.render_id = r.id ORDER BY v.created_at""").fetchall()
        return [dict(x) for x in rows]


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in ("meta", "scenes", "plan", "qc", "video_ids"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except (TypeError, ValueError):
                pass
    return d
