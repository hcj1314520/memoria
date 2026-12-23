"""相册索引：SQLite 元数据 + 内存态向量矩阵。

为什么是"SQLite + numpy"而不是向量数据库？
- 单机相册规模通常在 10^3~10^4 张，512 维 float32 矩阵只有几十 MB，
  全量矩阵乘一次耗时毫秒级，完全没必要引入 Faiss/Milvus；
- 真正的瓶颈是模型推理（每张约 0.2s），而不是检索。
因此这里用最朴素、最好部署的方案：元数据落 SQLite，向量常驻内存。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .config import INDEX_DB
from .utils import from_blob, l2_normalize, to_blob

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    path          TEXT    NOT NULL UNIQUE,   -- 绝对路径
    sha1          TEXT    NOT NULL UNIQUE,   -- 文件指纹，精确去重
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    filesize      INTEGER NOT NULL,
    mtime         REAL    NOT NULL,
    phash         TEXT    NOT NULL,          -- 感知哈希，近似去重
    taken_at      TEXT,                      -- EXIF 拍摄时间，可能为空
    tags          TEXT    NOT NULL,          -- JSON: [{name, group, score}]
    detections    TEXT    NOT NULL,          -- JSON: [{label, score, box}]
    caption       TEXT    NOT NULL,          -- 结构化描述
    embedding     BLOB    NOT NULL,          -- float32 x 512
    created_at    TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_photos_phash ON photos(phash);

CREATE TABLE IF NOT EXISTS albums (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    summary       TEXT    NOT NULL,
    cover_photo   INTEGER REFERENCES photos(id) ON DELETE SET NULL,
    size          INTEGER NOT NULL,
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS album_items (
    album_id      INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id      INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY (album_id, photo_id)
);
"""


@dataclass
class PhotoRecord:
    id: int
    path: str
    sha1: str
    width: int
    height: int
    filesize: int
    mtime: float
    phash: str
    taken_at: str | None
    tags: list[dict]
    detections: list[dict]
    caption: str
    embedding: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(512, np.float32))

    @property
    def name(self) -> str:
        return Path(self.path).name

    def tag_names(self) -> list[str]:
        return [t["name"] for t in self.tags]

    def top_tags(self, n: int = 3) -> list[str]:
        return self.tag_names()[:n]


@dataclass
class AlbumRecord:
    id: int
    name: str
    summary: str
    cover_photo: int | None
    size: int
    photo_ids: list[int]


class PhotoIndex:
    """照片库的增删查与向量检索。"""

    def __init__(self, db_path: str | Path = INDEX_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._cache_ids: np.ndarray | None = None
        self._cache_matrix: np.ndarray | None = None

    # ------------------------------------------------------------ 基础 ----
    def close(self) -> None:
        self._conn.close()

    def invalidate(self) -> None:
        self._cache_ids = None
        self._cache_matrix = None

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])

    def find_by_sha1(self, sha1: str) -> int | None:
        row = self._conn.execute("SELECT id FROM photos WHERE sha1 = ?", (sha1,)).fetchone()
        return int(row["id"]) if row else None

    def find_by_path(self, path: str) -> int | None:
        row = self._conn.execute("SELECT id FROM photos WHERE path = ?", (path,)).fetchone()
        return int(row["id"]) if row else None

    # ------------------------------------------------------------ 写入 ----
    def add_photo(
        self,
        *,
        path: str,
        sha1: str,
        width: int,
        height: int,
        filesize: int,
        mtime: float,
        phash: str,
        taken_at: str | None,
        tags: Sequence[dict],
        detections: Sequence[dict],
        caption: str,
        embedding: np.ndarray,
    ) -> int | None:
        """插入一张照片；若 sha1 已存在则返回 None（幂等入库）。"""
        if self.find_by_sha1(sha1) is not None:
            return None
        cur = self._conn.execute(
            """INSERT INTO photos
               (path, sha1, width, height, filesize, mtime, phash, taken_at,
                tags, detections, caption, embedding, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                path, sha1, width, height, filesize, mtime, phash, taken_at,
                json.dumps(list(tags), ensure_ascii=False),
                json.dumps(list(detections), ensure_ascii=False),
                caption, to_blob(embedding),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        self._conn.commit()
        self.invalidate()
        return int(cur.lastrowid)

    # ------------------------------------------------------------ 读取 ----
    @staticmethod
    def _row_to_photo(row: sqlite3.Row) -> PhotoRecord:
        return PhotoRecord(
            id=row["id"], path=row["path"], sha1=row["sha1"],
            width=row["width"], height=row["height"], filesize=row["filesize"],
            mtime=row["mtime"], phash=row["phash"], taken_at=row["taken_at"],
            tags=json.loads(row["tags"]), detections=json.loads(row["detections"]),
            caption=row["caption"],
            embedding=l2_normalize(from_blob(row["embedding"])),
        )

    def get(self, photo_id: int) -> PhotoRecord | None:
        row = self._conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()
        return self._row_to_photo(row) if row else None

    def all_photos(self, limit: int | None = None) -> list[PhotoRecord]:
        sql = "SELECT * FROM photos ORDER BY id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._row_to_photo(r) for r in self._conn.execute(sql)]

    # ------------------------------------------------------------ 检索 ----
    def _matrix(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cache_matrix is None or self._cache_ids is None:
            rows = self._conn.execute("SELECT id, embedding FROM photos ORDER BY id").fetchall()
            if not rows:
                self._cache_ids = np.zeros(0, dtype=np.int64)
                self._cache_matrix = np.zeros((0, 512), dtype=np.float32)
            else:
                self._cache_ids = np.array([r["id"] for r in rows], dtype=np.int64)
                self._cache_matrix = l2_normalize(
                    np.stack([from_blob(r["embedding"]) for r in rows])
                )
        return self._cache_ids, self._cache_matrix

    def search_by_vector(
        self,
        vector: np.ndarray,
        top_k: int = 12,
        tag_filter: Iterable[str] | None = None,
    ) -> list[tuple[PhotoRecord, float]]:
        """余弦检索；tag_filter 为标签白名单（先过滤再排序）。"""
        ids, mat = self._matrix()
        if len(ids) == 0:
            return []
        sims = mat @ l2_normalize(np.asarray(vector, dtype=np.float32)).ravel()
        order = np.argsort(-sims)
        wanted = set(tag_filter) if tag_filter else None
        out: list[tuple[PhotoRecord, float]] = []
        for idx in order:
            photo = self.get(int(ids[idx]))
            if photo is None:
                continue
            if wanted and not (wanted & set(photo.tag_names())):
                continue
            out.append((photo, float(sims[idx])))
            if len(out) >= top_k:
                break
        return out

    # ------------------------------------------------------------ 统计 ----
    def stats(self) -> dict[str, Any]:
        total = self.count()
        photos = self.all_photos()
        tag_counter: dict[str, int] = {}
        object_counter: dict[str, int] = {}
        for p in photos:
            for t in p.tag_names():
                tag_counter[t] = tag_counter.get(t, 0) + 1
            for d in p.detections:
                object_counter[d["label"]] = object_counter.get(d["label"], 0) + 1
        by_group: dict[str, dict[str, int]] = {}
        for p in photos:
            for t in p.tags:
                by_group.setdefault(t.get("group", "其他"), {})
                g = by_group[t["group"]]
                g[t["name"]] = g.get(t["name"], 0) + 1
        top_tags = dict(sorted(tag_counter.items(), key=lambda kv: -kv[1])[:20])
        top_objects = dict(sorted(object_counter.items(), key=lambda kv: -kv[1])[:12])
        total_bytes = sum(p.filesize for p in photos)
        return {
            "total": total,
            "total_bytes": total_bytes,
            "avg_tags": round(sum(len(p.tags) for p in photos) / total, 2) if total else 0,
            "top_tags": top_tags,
            "top_objects": top_objects,
            "by_group": by_group,
            "albums": len(self.load_albums()),
        }

    # ------------------------------------------------------------ 分册 ----
    def save_albums(self, albums: Sequence[tuple[str, str, int | None, Sequence[int]]]) -> int:
        """覆盖式保存分册结果：先清空，再写入。"""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM album_items")
        cur.execute("DELETE FROM albums")
        now = datetime.now().isoformat(timespec="seconds")
        for name, summary, cover, photo_ids in albums:
            cur.execute(
                "INSERT INTO albums (name, summary, cover_photo, size, created_at) VALUES (?,?,?,?,?)",
                (name, summary, cover, len(photo_ids), now),
            )
            album_id = int(cur.lastrowid)
            cur.executemany(
                "INSERT INTO album_items (album_id, photo_id) VALUES (?,?)",
                [(album_id, pid) for pid in photo_ids],
            )
        self._conn.commit()
        return len(albums)

    def load_albums(self) -> list[AlbumRecord]:
        albums: list[AlbumRecord] = []
        for row in self._conn.execute("SELECT * FROM albums ORDER BY id"):
            ids = [
                int(r["photo_id"])
                for r in self._conn.execute(
                    "SELECT photo_id FROM album_items WHERE album_id = ? ORDER BY photo_id",
                    (row["id"],),
                )
            ]
            albums.append(
                AlbumRecord(row["id"], row["name"], row["summary"], row["cover_photo"],
                            row["size"], ids)
            )
        return albums

    def clear(self) -> None:
        self._conn.executescript("DELETE FROM album_items; DELETE FROM albums; DELETE FROM photos;")
        self._conn.commit()
        self.invalidate()
