"""自动分册与重复照片检测。

两个能力都不依赖额外模型，全部在 CLIP 向量上完成：

* **自动分册**：K-Means++ 对图像向量聚类，再用簇内标签加权统计给相册命名；
* **重复检测**：pHash 汉明距离（近似重复）+ CLIP 余弦（语义重复）双通道，
  并用并查集把"链式相似"的照片合并成组。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .config import DUP_CLIP_SIMILARITY, DUP_PHASH_DISTANCE, GROUP_WEIGHTS
from .index import PhotoRecord
from .utils import hamming


# ------------------------------------------------------------ K-Means ----
def _kmeanspp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """K-Means++ 初始化：让初始质心尽量互相远离，收敛更稳。"""
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min(
            np.stack([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0), axis=0
        )
        total = float(d2.sum())
        if total <= 0:
            centers.append(x[rng.integers(len(x))])
            continue
        idx = int(rng.choice(len(x), p=d2 / total))
        centers.append(x[idx])
    return np.stack(centers)


def kmeans(x: np.ndarray, k: int, iters: int = 60, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """轻量 K-Means（欧氏距离），返回 (标签, 质心)。

    照片向量已归一化，欧氏距离与余弦距离单调等价，因此直接用欧氏更省算力。
    """
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(x)))
    centers = _kmeanspp_init(x, k, rng)
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        d = np.stack([np.sum((x - c) ** 2, axis=1) for c in centers], axis=1)
        new_labels = np.argmin(d, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            members = x[labels == ci]
            if len(members):
                centers[ci] = members.mean(axis=0)
            else:  # 空簇：用离质心最远的点重新播种
                far = int(np.argmax(np.min(d, axis=1)))
                centers[ci] = x[far]
    return labels, centers


def auto_k(n: int) -> int:
    """按照片数量自适应簇数：约每 3 张一簇，限制在 2~8 之间。"""
    if n < 2:
        return 1
    return int(max(2, min(8, round((n / 3) ** 0.5) + 1)))


# ------------------------------------------------------------ 自动分册 ----
@dataclass
class AlbumDraft:
    name: str
    summary: str
    cover: int | None
    photo_ids: list[int]


def _cluster_tags(members: list[PhotoRecord]) -> list[tuple[str, float]]:
    """簇内标签加权得分：组权重 × 平均置信度 × 出现频率。"""
    score: dict[str, float] = defaultdict(float)
    freq: Counter = Counter()
    for p in members:
        for t in p.tags:
            group = t.get("group", "其他")
            score[t["name"]] += GROUP_WEIGHTS.get(group, 0.5) * float(t["score"])
            freq[t["name"]] += 1
    n = max(1, len(members))
    ranked = [
        (name, s / n * (0.6 + 0.4 * freq[name] / n))
        for name, s in score.items()
    ]
    return sorted(ranked, key=lambda kv: -kv[1])


def build_albums(
    photos: list[PhotoRecord],
    k: int | None = None,
    min_size: int = 2,
) -> list[AlbumDraft]:
    """把照片聚成若干"主题相册"，并给出名字与封面。"""
    if not photos:
        return []
    x = np.stack([p.embedding for p in photos])
    k = k or auto_k(len(photos))
    labels, centers = kmeans(x, k)

    albums: list[AlbumDraft] = []
    for ci in range(len(centers)):
        members = [p for p, lab in zip(photos, labels) if lab == ci]
        if len(members) < min_size and len(photos) >= min_size * 2:
            continue
        ranked = _cluster_tags(members)
        top = [name for name, _ in ranked[:2]] or ["未命名"]
        name = "·".join(top) + " 集"
        objects = Counter(d["label"] for p in members for d in p.detections)
        obj_txt = "、".join(o for o, _ in objects.most_common(3))
        summary = f"{len(members)} 张照片"
        if obj_txt:
            summary += f"，常见主体：{obj_txt}"
        if ranked:
            summary += "；主题词：" + "、".join(f"{n}({s:.2f})" for n, s in ranked[:4])
        # 封面选最靠近簇心的照片，视觉上更"典型"
        center = centers[ci]
        cover_idx = int(np.argmax(x[[photos.index(m) for m in members]] @ center))
        albums.append(
            AlbumDraft(name, summary, members[cover_idx].id, [m.id for m in members])
        )
    albums.sort(key=lambda a: -len(a.photo_ids))
    return albums


# ------------------------------------------------------------ 重复检测 ----
class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class DuplicateGroup:
    photos: list[PhotoRecord]
    keep: PhotoRecord
    reason: str


def find_duplicates(
    photos: list[PhotoRecord],
    phash_distance: int = DUP_PHASH_DISTANCE,
    clip_similarity: float = DUP_CLIP_SIMILARITY,
) -> list[DuplicateGroup]:
    """返回疑似重复组，组内给出建议保留的那一张（分辨率 × 清晰度最大）。"""
    n = len(photos)
    if n < 2:
        return []
    uf = _UnionFind(n)
    emb = np.stack([p.embedding for p in photos])
    sims = emb @ emb.T
    for i in range(n):
        for j in range(i + 1, n):
            same_pixels = hamming(photos[i].phash, photos[j].phash) <= phash_distance
            same_semantics = sims[i, j] >= clip_similarity
            if same_pixels or same_semantics:
                uf.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    out: list[DuplicateGroup] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        members = [photos[i] for i in idxs]
        keep = max(members, key=lambda p: (p.width * p.height, p.filesize))
        reasons = []
        if any(hamming(a.phash, b.phash) <= phash_distance
               for i, a in enumerate(members) for b in members[i + 1:]):
            reasons.append("感知哈希相近")
        if any(float(np.dot(a.embedding, b.embedding)) >= clip_similarity
               for i, a in enumerate(members) for b in members[i + 1:]):
            reasons.append("语义向量高度相似")
        out.append(DuplicateGroup(members, keep, " + ".join(reasons)))
    out.sort(key=lambda g: -len(g.photos))
    return out
