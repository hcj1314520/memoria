"""命令行批量入库工具。

用法::

    python scripts/build_index.py                 # 处理 data/samples
    python scripts/build_index.py D:\\photos       # 处理指定目录
    python scripts/build_index.py D:\\photos --reset   # 先清空索引再入库
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria.config import INDEX_DB, SAMPLE_DIR  # noqa: E402
from memoria.pipeline import Pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Memoria 批量入库")
    ap.add_argument("dir", nargs="?", default=str(SAMPLE_DIR), help="照片目录")
    ap.add_argument("--reset", action="store_true", help="入库前清空数据库")
    ap.add_argument("--db", default=str(INDEX_DB), help="索引数据库路径")
    args = ap.parse_args()

    pipe = Pipeline()
    if args.reset:
        pipe.index.clear()
        print("已清空索引。")

    root = Path(args.dir)
    print(f"扫描目录：{root}（库文件 {args.db}）")
    t0 = time.perf_counter()

    def progress(i: int, total: int, name: str) -> None:
        sys.stdout.write(f"\r[{i}/{total}] {name[:48]:<48}")
        sys.stdout.flush()

    stats = pipe.ingest_many(root, progress=progress)
    print()
    print(
        f"完成：扫描 {stats['scanned']}，新入库 {stats['added']}，"
        f"跳过 {stats['skipped']}，失败 {len(stats['failed'])}，"
        f"总耗时 {stats['seconds']}s（{stats['per_image']}s/张）"
    )
    for name, err in stats["failed"][:5]:
        print(f"  ! {name}: {err[:80]}")
    s = pipe.index.stats()
    print(f"库内 {s['total']} 张，平均 {s['avg_tags']} 个标签")
    print("高频标签：", "、".join(f"{k}({v})" for k, v in list(s["top_tags"].items())[:8]))
    print(f"整体耗时 {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
