"""在导入任何会触发 huggingface_hub 的库之前设置环境变量。

huggingface_hub 在 **导入时** 读取 ``HF_ENDPOINT`` / ``HF_HOME`` /
``HF_HUB_OFFLINE`` 并缓存为常量，之后再改环境变量不生效。
因此 app.py 的第一行就要导入本模块，保证：

* 国内网络默认走 hf-mirror 镜像；
* 权重目录固定在项目内 ``data/weights``；
* 权重下载完成（生成 .ready 标记）后自动进入离线模式，
  启动和交互时不再做任何联网检查，避免等待与超时。
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("MEMORIA_DATA", _ROOT / "data"))
WEIGHTS_DIR = DATA_DIR / "weights"

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(WEIGHTS_DIR / "hf"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# 权重已经下载好 → 直接走本地缓存（仅进行本地文件查找，不发网络请求）
if (WEIGHTS_DIR / ".ready").exists() and os.getenv("MEMORIA_FORCE_ONLINE") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def mark_ready() -> None:
    """下载完成后写入标记；可选，但能让下次启动快很多。"""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    (WEIGHTS_DIR / ".ready").write_text("models downloaded\n", encoding="utf-8")
