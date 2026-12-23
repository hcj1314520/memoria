"""抓取一组带关键词标注的示例照片，用于演示与离线评测。

数据来源：Bing 图片搜索（无需密钥）。每张图以"关键词"命名，
后续 ``scripts/evaluate.py`` 会把关键词当作弱标签来评估零样本打标效果。

用法::

    python scripts/fetch_samples.py            # 抓取全部关键词
    python scripts/fetch_samples.py --per 2    # 每个关键词 2 张
"""

from __future__ import annotations

import argparse
import html
import io
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memoria.config import SAMPLE_DIR  # noqa: E402

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")

# (文件前缀, 搜索词, 期望命中的标签)
KEYWORDS: list[tuple[str, str, str]] = [
    ("cat", "cat closeup pet", "猫"),
    ("dog", "dog portrait outdoor", "狗"),
    ("beach", "beach sunset sea", "海边"),
    ("snowmountain", "snow mountain lake landscape", "雪山"),
    ("citynight", "city skyline night lights", "城市夜景"),
    ("coffee", "coffee latte cafe table", "咖啡"),
    ("food", "chinese food dishes table", "美食"),
    ("flower", "colorful flowers garden", "花"),
    ("car", "car on road", "汽车"),
    ("people", "group of friends smiling", "人物"),
    ("wedding", "wedding couple ceremony", "婚礼"),
    ("forest", "green forest sunlight", "森林"),
    ("building", "modern skyscraper city building", "高楼建筑"),
    ("bicycle", "bicycle street", "自行车"),
    ("airport", "airport terminal interior", "机场"),
    ("cake", "birthday cake dessert", "蛋糕甜点"),
    ("airplane", "airplane flying sky", "飞机"),
    ("horse", "horse running field", "马"),
    ("bird", "bird on branch", "鸟"),
    ("desert", "desert sand dunes", "沙漠"),
    ("rain", "rainy street umbrella", "雨天"),
    ("book", "stack of books library", "书本"),
    ("laptop", "laptop on desk workspace", "笔记本电脑"),
    ("grassland", "grassland prairie landscape", "草原"),
    ("night_s", "starry night sky stars", "星空"),
    ("portrait", "portrait woman natural light", "人像特写"),
    ("bike_moto", "motorcycle on road", "摩托车"),
    ("train", "high speed train station", "火车"),
]

_MURL = re.compile(r'murl&quot;:&quot;(.*?)&quot;')


def search_image_urls(query: str, limit: int = 6) -> list[str]:
    """解析 Bing 图片搜索结果中的原图地址。"""
    url = "https://cn.bing.com/images/search"
    params = {"q": query, "form": "HDRSC2", "first": 1}
    resp = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=20)
    resp.raise_for_status()
    urls = [html.unescape(u) for u in _MURL.findall(resp.text)]
    # 去重并优先选择常见图片域名
    seen, out = set(), []
    for u in urls:
        if u in seen or not u.startswith("http"):
            continue
        seen.add(u)
        out.append(u)
    return out[:limit]


def download_image(url: str, dest: Path, min_side: int = 480) -> bool:
    try:
        resp = requests.get(url, headers={"User-Agent": UA}, timeout=25, stream=True)
        resp.raise_for_status()
        data = resp.content
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        if min(img.size) < min_side:
            return False
        if max(img.size) > 1280:
            scale = 1280 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, "JPEG", quality=88)
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2, help="每个关键词抓取张数")
    ap.add_argument("--out", default=str(SAMPLE_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    ok = 0
    for prefix, query, tag in KEYWORDS:
        saved = 0
        urls = []
        try:
            urls = search_image_urls(query, limit=args.per * 5)
        except Exception as exc:
            print(f"  ! 搜索失败 {query}: {exc}")
        for url in urls:
            if saved >= args.per:
                break
            dest = out_dir / f"{prefix}_{saved + 1}.jpg"
            if dest.exists():
                saved += 1
                continue
            if download_image(url, dest):
                saved += 1
                ok += 1
                manifest.append((dest.name, tag, query))
                time.sleep(0.3)
        print(f"{prefix:12s} {query:38s} -> {saved} 张 ({tag})")
        time.sleep(0.6)

    with open(out_dir / "manifest.tsv", "w", encoding="utf-8") as f:
        f.write("file\ttag\tquery\n")
        for row in manifest:
            f.write("\t".join(row) + "\n")
    print(f"\n完成：{ok} 张，保存在 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
