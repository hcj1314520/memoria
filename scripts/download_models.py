"""预下载模型权重（首次运行前的可选步骤）。

用法::

    python scripts/download_models.py

会把 Chinese-CLIP 与 Faster R-CNN 的权重下载到 ``data/weights``，
之后即使断网也能使用。国内网络默认走 hf-mirror 镜像。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 下载脚本允许联网（即使已有 .ready 标记）；先设变量再导入 config
os.environ["MEMORIA_FORCE_ONLINE"] = "1"

from memoria import config  # noqa: E402  先导入以设置 HF_ENDPOINT / HF_HOME


def main() -> int:
    from memoria.clip_engine import ClipEngine
    from memoria.detector import Detector

    print(f"[1/2] Chinese-CLIP -> {config.CLIP_MODEL}  (mirror={config.HF_ENDPOINT})")
    t0 = time.time()
    engine = ClipEngine()
    bank = engine.ensure_tag_bank()
    print(f"      OK: {engine.model_name}, 标签库 {bank.shape}, 用时 {time.time() - t0:.1f}s")

    print(f"[2/2] 检测模型 -> {config.DETECTOR}")
    t0 = time.time()
    det = Detector()
    _ = det.model
    print(f"      OK, 用时 {time.time() - t0:.1f}s")

    size = sum(p.stat().st_size for p in config.WEIGHTS_DIR.rglob("*") if p.is_file())
    print(f"权重目录 {config.WEIGHTS_DIR} 共 {size / 1024 / 1024:.0f} MB")
    from memoria.bootstrap import mark_ready
    mark_ready()
    print("已写入 .ready 标记：下次启动自动进入离线模式。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
