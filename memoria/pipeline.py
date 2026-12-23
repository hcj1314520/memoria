"""编排层：把 CLIP、检测器、索引串成一条完整的照片处理流水线。

一张照片进入系统后依次经过：
    读取 → 缩放 → CLIP 图像向量 → 零样本打标 → 目标检测 → 结构化描述 → 入库
任何一步失败都不会中断批量任务，而是记入 failed 列表，保证"坏图不阻塞"。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from .caption import build_caption
from .clip_engine import ClipEngine, Tag, get_engine
from .config import TOP_K_TAGS
from .detector import Detection, Detector, get_detector
from .index import PhotoIndex
from .utils import exif_datetime, file_sha1, iter_images, load_image, phash, resize_for_model

logger = logging.getLogger(__name__)


@dataclass
class Analysis:
    """单张照片的完整分析结果。"""

    path: str
    image: Image.Image
    tags: list[Tag]
    detections: list[Detection]
    caption: str
    embedding: np.ndarray
    phash: str
    sha1: str
    taken_at: str | None = None
    timings: dict[str, float] = field(default_factory=dict)

    def tag_dicts(self) -> list[dict]:
        return [t.as_dict() for t in self.tags]

    def detection_dicts(self) -> list[dict]:
        return [d.as_dict() for d in self.detections]


class Pipeline:
    """高层接口：分析单图、批量入库、检索。"""

    def __init__(
        self,
        index: PhotoIndex | None = None,
        engine: ClipEngine | None = None,
        detector: Detector | None = None,
        top_k: int = TOP_K_TAGS,
    ) -> None:
        self.index = index or PhotoIndex()
        self.engine = engine or get_engine()
        self.detector = detector or get_detector()
        self.top_k = top_k

    # ------------------------------------------------------------ 分析 ----
    def analyze(self, image: Image.Image, path: str = "<memory>") -> Analysis:
        t0 = time.perf_counter()
        work = resize_for_model(image.convert("RGB"))

        t_clip = time.perf_counter()
        embedding = self.engine.encode_images([work])[0]
        t_clip = time.perf_counter() - t_clip

        t_det = time.perf_counter()
        detections = self.detector.detect(work)
        t_det = time.perf_counter() - t_det

        # 跨模型证据融合：检测器明确看到的物体，反过来给对应标签加分
        boost = {d.label: d.score for d in detections}
        tags = self.engine.tag_from_embedding(embedding, top_k=self.top_k, boost=boost)

        taken_at = exif_datetime(image)
        caption = build_caption(
            [t.as_dict() for t in tags],
            [d.as_dict() for d in detections],
            taken_at=taken_at, width=work.width, height=work.height,
        )
        try:
            fingerprint = file_sha1(path) if Path(path).exists() else ""
        except OSError:
            fingerprint = ""
        return Analysis(
            path=path, image=work, tags=tags, detections=detections, caption=caption,
            embedding=embedding, phash=phash(work), sha1=fingerprint, taken_at=taken_at,
            timings={
                "clip": round(t_clip, 3),
                "detect": round(t_det, 3),
                "total": round(time.perf_counter() - t0, 3),
            },
        )

    # ------------------------------------------------------------ 入库 ----
    def ingest_file(self, path: str | Path) -> int | None:
        """处理并写入一张照片；已存在时返回 None。"""
        path = Path(path)
        sha1 = file_sha1(path)
        if self.index.find_by_sha1(sha1) is not None:
            logger.info("跳过重复照片：%s", path.name)
            return None
        image = load_image(path)
        analysis = self.analyze(image, str(path))
        return self.index.add_photo(
            path=str(path),
            sha1=sha1,
            width=image.width,
            height=image.height,
            filesize=path.stat().st_size,
            mtime=path.stat().st_mtime,
            phash=analysis.phash,
            taken_at=analysis.taken_at,
            tags=analysis.tag_dicts(),
            detections=analysis.detection_dicts(),
            caption=analysis.caption,
            embedding=analysis.embedding,
        )

    def ingest_many(
        self,
        root: str | Path,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict:
        """批量入库一个目录，返回统计信息（含耗时与失败清单）。"""
        files = list(iter_images(root))
        added, skipped, failed = 0, 0, []
        t0 = time.perf_counter()
        for i, fp in enumerate(files, 1):
            try:
                pid = self.ingest_file(fp)
                if pid is None:
                    skipped += 1
                else:
                    added += 1
            except Exception as exc:  # 单张失败不影响整批
                logger.warning("处理失败 %s: %s", fp, exc)
                failed.append((fp.name, str(exc)))
            if progress:
                progress(i, len(files), fp.name)
        elapsed = time.perf_counter() - t0
        return {
            "scanned": len(files), "added": added, "skipped": skipped,
            "failed": failed, "seconds": round(elapsed, 2),
            "per_image": round(elapsed / len(files), 3) if files else 0.0,
        }

    # ------------------------------------------------------------ 检索 ----
    def search_text(self, query: str, top_k: int = 12) -> list[tuple]:
        vec = self.engine.encode_texts([query])[0]
        return self.index.search_by_vector(vec, top_k=top_k)

    def search_image(self, image: Image.Image, top_k: int = 12) -> list[tuple]:
        vec = self.engine.encode_images([resize_for_model(image.convert("RGB"))])[0]
        return self.index.search_by_vector(vec, top_k=top_k)

    def save_preview(self, analysis: Analysis, out_dir: Path) -> Path:
        """保存带检测框的预览图，供界面画廊展示。"""
        out_dir.mkdir(parents=True, exist_ok=True)
        annotated = self.detector.annotate(analysis.image, analysis.detections)
        out = out_dir / (Path(analysis.path).stem + "_preview.jpg")
        annotated.save(out, quality=88)
        return out
