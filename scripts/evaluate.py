"""离线评测：把"效果好不好"变成可复现的数字。

评测集来自 ``scripts/fetch_samples.py`` 抓取的关键词照片（manifest.tsv），
关键词即弱标签。指标包括：

1. 零样本打标 Hit@1/3/5 与平均排名；
2. 以文搜图 Recall@5 / MRR（用标签词作查询）；
3. 以图搜图 Recall@1（退化图能否找回原图）；
4. 重复检测的召回率与误报率；
5. 单图推理、检索、入库的耗时分布与内存占用。

结果写入 ``reports/metrics.json`` 与 ``reports/metrics.md``。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria.albums import find_duplicates  # noqa: E402
from memoria.config import CACHE_DIR, INDEX_DB, REPORT_DIR, SAMPLE_DIR  # noqa: E402
from memoria.index import PhotoIndex, PhotoRecord  # noqa: E402
from memoria.pipeline import Pipeline  # noqa: E402
from memoria.utils import hamming, l2_normalize  # noqa: E402

DEGRADED_DIR = CACHE_DIR / "eval_degraded"


# ------------------------------------------------------------ 资源监控 ----
class _ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def rss_mb() -> float:
    """当前进程常驻内存（MB）。"""
    try:
        # psutil 跨平台且读数稳定；ctypes 版本在 64 位 Windows 上结构体对齐易出错
        import psutil
        return round(psutil.Process().memory_info().rss / 1024 / 1024, 1)
    except Exception:
        try:
            info = _ProcessMemory()
            info.cb = ctypes.sizeof(_ProcessMemory)
            ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(info), info.cb
            )
            return round(info.WorkingSetSize / 1024 / 1024, 1)
        except Exception:
            return -1.0


def read_manifest(sample_dir: Path) -> list[tuple[Path, str]]:
    path = sample_dir / "manifest.tsv"
    rows: list[tuple[Path, str]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 2 and (sample_dir / parts[0]).exists():
                rows.append((sample_dir / parts[0], parts[1]))
    return rows


def make_degraded(files: list[Path]) -> list[Path]:
    """生成"同图不同版本"：缩小 + 降质 + 轻微调色，模拟微信传输/截图。"""
    if DEGRADED_DIR.exists():
        shutil.rmtree(DEGRADED_DIR)
    DEGRADED_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        img = Image.open(f).convert("RGB")
        w, h = int(img.width * 0.55), int(img.height * 0.55)
        small = img.resize((max(64, w), max(64, h)), Image.BILINEAR)
        small = ImageEnhance.Brightness(small).enhance(1.06)
        dest = DEGRADED_DIR / f"{f.stem}_small.jpg"
        small.save(dest, "JPEG", quality=55)
        out.append(dest)
    return out


def pct(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 3) if values else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(SAMPLE_DIR))
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 张（调试用）")
    args = ap.parse_args()

    sample_dir = Path(args.samples)
    items = read_manifest(sample_dir)
    if not items:
        print("未找到 manifest.tsv，请先运行 scripts/fetch_samples.py")
        return 1
    if args.limit:
        items = items[: args.limit]
    print(f"评测集：{len(items)} 张，{len({t for _, t in items})} 个标签")

    db_path = CACHE_DIR / "eval_index.db"
    if db_path.exists():
        db_path.unlink()
    pipe = Pipeline(index=PhotoIndex(db_path))
    print(f"基线内存 {rss_mb()} MB")

    # ------------------------------------------------ 1. 逐图分析与入库 ----
    analyses: dict[str, object] = {}
    clip_ms, det_ms, total_ms = [], [], []
    t_ingest = time.perf_counter()
    for i, (path, tag) in enumerate(items, 1):
        a = pipe.analyze(Image.open(path).convert("RGB"), str(path))
        analyses[path.name] = a
        clip_ms.append(a.timings["clip"] * 1000)
        det_ms.append(a.timings["detect"] * 1000)
        total_ms.append(a.timings["total"] * 1000)
        pipe.index.add_photo(
            path=str(path), sha1=a.sha1, width=a.image.width, height=a.image.height,
            filesize=path.stat().st_size, mtime=path.stat().st_mtime, phash=a.phash,
            taken_at=a.taken_at, tags=a.tag_dicts(), detections=a.detection_dicts(),
            caption=a.caption, embedding=a.embedding,
        )
        if i % 10 == 0:
            print(f"  已处理 {i}/{len(items)}")
    ingest_sec = time.perf_counter() - t_ingest

    # ------------------------------------------------ 2. 打标指标 ----
    hits = {1: 0, 3: 0, 5: 0}
    ranks_hit: list[int] = []
    for path, tag in items:
        names = [t.name for t in analyses[path.name].tags]
        if tag in names:
            rank = names.index(tag) + 1
            ranks_hit.append(rank)
            for k in hits:
                if rank <= k:
                    hits[k] += 1
    n = len(items)
    tagging = {
        "hit@1": round(hits[1] / n, 4),
        "hit@3": round(hits[3] / n, 4),
        "hit@5": round(hits[5] / n, 4),
        # 只统计命中样本的排名（未命中记 999 会把均值拉到几百，没有信息量）
        "mean_rank_hit": round(float(np.mean(ranks_hit)), 2) if ranks_hit else 0.0,
        "miss": n - hits[5],
    }

    # ------------------------------------------------ 3. 以文搜图 ----
    recall5, mrr, query_ms = 0, 0.0, []
    tag_to_files: dict[str, list[str]] = {}
    for path, tag in items:
        tag_to_files.setdefault(tag, []).append(path.name)
    for tag, files in tag_to_files.items():
        t0 = time.perf_counter()
        results = pipe.search_text(tag, top_k=10)
        query_ms.append((time.perf_counter() - t0) * 1000)
        names = [Path(p.path).name for p, _ in results]
        best = next((i + 1 for i, nm in enumerate(names) if nm in files), None)
        if best:
            mrr += 1.0 / best
            if best <= 5:
                recall5 += 1
    text_retrieval = {
        "queries": len(tag_to_files),
        "recall@5": round(recall5 / max(1, len(tag_to_files)), 4),
        "mrr": round(mrr / max(1, len(tag_to_files)), 4),
    }

    # ------------------------------------------------ 4. 以图搜图 ----
    degraded = make_degraded([p for p, _ in items])
    recall1 = 0
    for src, deg in zip([p for p, _ in items], degraded):
        a = pipe.analyze(Image.open(deg).convert("RGB"), str(deg))
        results = pipe.search_image(a.image, top_k=3)
        if results and Path(results[0][0].path).name == src.name:
            recall1 += 1
    image_retrieval = {"recall@1": round(recall1 / len(items), 4), "queries": len(items)}

    # ------------------------------------------------ 5. 重复检测 ----
    originals = [pipe.index.get(i) for i in range(1, pipe.index.count() + 1)]
    originals = [p for p in originals if p is not None]
    deg_records: list[PhotoRecord] = []
    for src, deg in zip([p for p, _ in items], degraded):
        a = pipe.analyze(Image.open(deg).convert("RGB"), str(deg))
        deg_records.append(PhotoRecord(
            id=-1000 - len(deg_records), path=str(deg), sha1=a.sha1,
            width=a.image.width, height=a.image.height, filesize=deg.stat().st_size,
            mtime=0.0, phash=a.phash, taken_at=None, tags=[], detections=[],
            caption="", embedding=a.embedding,
        ))
    groups = find_duplicates(originals + deg_records)
    group_of: dict[int, int] = {}
    for gi, g in enumerate(groups):
        for p in g.photos:
            group_of[p.id] = gi
    orig_by_name = {Path(p.path).name: p for p in originals}
    correct = 0
    for (src_path, _), deg in zip(items, deg_records):
        orig = orig_by_name.get(src_path.name)
        if orig is not None and group_of.get(orig.id) == group_of.get(deg.id) is not None:
            correct += 1
    # 误合并：同一组里出现了两张及以上不同的原始照片
    orig_ids = {p.id for p in originals}
    merged = sum(
        1 for g in groups if sum(1 for p in g.photos if p.id in orig_ids) > 1
    )
    dup = {
        "groups": len(groups),
        "degraded_queries": len(deg_records),
        "correct_groups": correct,
        "duplicate_recall": round(correct / max(1, len(deg_records)), 4),
        "false_merge_groups": merged,
    }

    # ------------------------------------------------ 6. 性能 ----
    search_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        pipe.search_text("海边的日落照片", top_k=10)
        search_ms.append((time.perf_counter() - t0) * 1000)
    perf = {
        "clip_ms_mean": round(statistics.mean(clip_ms), 1),
        "clip_ms_p95": pct(clip_ms, 95),
        "detect_ms_mean": round(statistics.mean(det_ms), 1),
        "detect_ms_p95": pct(det_ms, 95),
        "total_ms_mean": round(statistics.mean(total_ms), 1),
        "pipeline_per_image_s": round(ingest_sec / len(items), 3),
        "text_query_ms_mean": round(statistics.mean(query_ms), 1),
        "search_ms_p95": pct(search_ms, 95),
        "rss_mb": rss_mb(),
    }

    metrics = {
        "dataset": {"images": len(items), "labels": len(tag_to_files)},
        "tagging": tagging,
        "text_retrieval": text_retrieval,
        "image_retrieval": image_retrieval,
        "duplicate": dup,
        "performance": perf,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "| 指标 | 数值 |", "| --- | --- |",
        f"| 评测图片数 | {len(items)} |",
        f"| 零样本 Hit@1 / Hit@3 / Hit@5 | {tagging['hit@1']:.1%} / {tagging['hit@3']:.1%} / {tagging['hit@5']:.1%} |",
        f"| 命中样本平均排名 | {tagging['mean_rank_hit']} |",
        f"| 以文搜图 Recall@5 / MRR | {text_retrieval['recall@5']:.1%} / {text_retrieval['mrr']:.3f} |",
        f"| 以图搜图 Recall@1 | {image_retrieval['recall@1']:.1%} |",
        f"| 重复检测召回 / 误合并组 | {dup['duplicate_recall']:.1%} / {dup['false_merge_groups']} |",
        f"| CLIP 单图耗时（均值/P95） | {perf['clip_ms_mean']} / {perf['clip_ms_p95']} ms |",
        f"| 检测单图耗时（均值/P95） | {perf['detect_ms_mean']} / {perf['detect_ms_p95']} ms |",
        f"| 完整流水线吞吐 | {perf['pipeline_per_image_s']} s/张 |",
        f"| 文本检索耗时 P95 | {perf['search_ms_p95']} ms |",
        f"| 进程内存 | {perf['rss_mb']} MB |",
    ]
    (REPORT_DIR / "metrics.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n结果已写入 {REPORT_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
