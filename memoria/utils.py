"""通用工具：图像读取、指纹计算、EXIF 时间、向量归一化。"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from .config import MAX_IMAGE_SIDE

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# 统一的中文字体，用于检测框标注与图表；找不到时退回 PIL 默认字体。
_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def load_image(path: str | Path) -> Image.Image:
    """读取图片并修正 EXIF 方向，返回 RGB 图像。"""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def iter_images(root: str | Path) -> Iterable[Path]:
    """递归遍历目录下的图片文件（跳过隐藏文件）。"""
    root = Path(root)
    if root.is_file() and root.suffix.lower() in IMAGE_SUFFIXES:
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."):
            yield p


def resize_for_model(img: Image.Image, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    """长边超过 max_side 时等比缩小，避免 CPU 推理过慢。"""
    if max(img.size) <= max_side:
        return img
    scale = max_side / max(img.size)
    size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    return img.resize(size, Image.LANCZOS)


def file_sha1(path: str | Path, chunk: int = 1 << 20) -> str:
    """整文件 SHA-1：用于精确去重（同一张图被复制多次）。"""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _dct_matrix(n: int) -> np.ndarray:
    """正交 DCT-II 变换矩阵，避免额外依赖 scipy。"""
    m = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            m[i, j] = math.cos(math.pi * (2 * j + 1) * i / (2 * n))
    m[0] *= math.sqrt(1 / n)
    m[1:] *= math.sqrt(2 / n)
    return m


_DCT32 = _dct_matrix(32)


def phash(img: Image.Image, hash_size: int = 8) -> str:
    """感知哈希（pHash）：DCT 低频系数与中位数比较，得到 64bit 指纹。

    与像素级哈希不同，pHash 对缩放、压缩、轻微调色都不敏感，
    因此适合发现"同一张照片的不同版本"。
    """
    gray = img.convert("L").resize((32, 32), Image.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = _DCT32 @ arr @ _DCT32.T
    low = dct[:hash_size, :hash_size]
    med = np.median(low[1:, 1:])  # 去掉直流分量后再取中位数
    bits = (low > med).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def hamming(hex_a: str, hex_b: str) -> int:
    """两个十六进制指纹的汉明距离。"""
    return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")


def exif_datetime(img: Image.Image) -> str | None:
    """尽力从 EXIF 中读取拍摄时间，失败返回 None。"""
    try:
        exif = img.getexif()
        if not exif:
            return None
        raw = exif.get(306) or exif.get_ifd(0x8769).get(36867)
        if not raw:
            return None
        return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").isoformat(timespec="seconds")
    except Exception:  # EXIF 千奇百怪，解析失败不该影响主流程
        return None


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """按最后一维做 L2 归一化；归一化后点积即余弦相似度。"""
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.clip(norm, 1e-12, None)


def to_blob(vec: np.ndarray) -> bytes:
    """float32 向量序列化为 bytes，便于存入 SQLite BLOB。"""
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes, dim: int | None = None) -> np.ndarray:
    """把 SQLite 中的 BLOB 还原成向量；维度默认由字节数推断。"""
    vec = np.frombuffer(blob, dtype=np.float32).copy()
    return vec.reshape(dim) if dim else vec


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024
    return f"{n:.1f}GB"
