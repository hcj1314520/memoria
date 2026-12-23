"""核心算法单元测试（不依赖模型权重，可在 1 秒内跑完）。

运行::

    python -m unittest discover -s tests -v
    python tests/test_core.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memoria.albums import auto_k, find_duplicates, kmeans  # noqa: E402
from memoria.caption import build_caption, suggest_album_name  # noqa: E402
from memoria.index import PhotoIndex, PhotoRecord  # noqa: E402
from memoria.utils import hamming, l2_normalize, phash  # noqa: E402


def _sample_image(seed: int = 0, size: int = 128) -> Image.Image:
    """构造一张有结构的测试图（渐变 + 色块），避免纯色导致哈希退化。"""
    rng = np.random.default_rng(seed)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    for x in range(size):
        arr[:, x] = (x * 2 % 256, (x * 3 + seed * 20) % 256, (seed * 40) % 256)
    for _ in range(6):
        x0, y0 = rng.integers(0, size - 20, 2)
        arr[x0 : x0 + 16, y0 : y0 + 16] = rng.integers(0, 255, 3, dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _record(pid: int, vec: np.ndarray, ph: str = "0" * 16, w: int = 1000, h: int = 800) -> PhotoRecord:
    return PhotoRecord(
        id=pid, path=f"photo_{pid}.jpg", sha1=f"{pid}", width=w, height=h,
        filesize=w * h, mtime=0.0, phash=ph, taken_at=None, tags=[], detections=[],
        caption="", embedding=vec,
    )


class TestFingerprint(unittest.TestCase):
    def test_phash_stable(self):
        img = _sample_image(1)
        self.assertEqual(phash(img), phash(img.copy()))

    def test_phash_robust_to_resize(self):
        """缩放 50% 后仍应判定为近似重复（汉明距离很小）。"""
        img = _sample_image(2, 256)
        small = img.resize((128, 128), Image.BILINEAR)
        self.assertLessEqual(hamming(phash(img), phash(small)), 6)

    def test_phash_separates_different_images(self):
        a, b = phash(_sample_image(3)), phash(_sample_image(4))
        self.assertGreater(hamming(a, b), 6)

    def test_hamming_bounds(self):
        self.assertEqual(hamming("0000000000000000", "0000000000000000"), 0)
        self.assertEqual(hamming("0000000000000000", "ffffffffffffffff"), 64)


class TestCaption(unittest.TestCase):
    TAGS = [
        {"name": "海边", "group": "场景", "score": 0.92},
        {"name": "日落黄昏", "group": "氛围", "score": 0.81},
        {"name": "风景大景", "group": "拍摄", "score": 0.73},
    ]

    def test_caption_contains_scene_and_objects(self):
        text = build_caption(self.TAGS, [{"label": "人", "score": 0.9, "box": [0, 0, 10, 10]}],
                             taken_at="2025-08-01T18:30:00", width=1600, height=900)
        self.assertIn("海边", text)
        self.assertIn("人", text)
        self.assertIn("傍晚", text)
        self.assertIn("横构图", text)

    def test_caption_empty_input(self):
        self.assertTrue(build_caption([], []))

    def test_album_name_fallback(self):
        self.assertEqual(suggest_album_name(self.TAGS, []), "海边 集")
        self.assertEqual(suggest_album_name([], [{"label": "猫", "score": 0.9}]), "猫 集")


class TestClustering(unittest.TestCase):
    def test_kmeans_recovers_three_clusters(self):
        rng = np.random.default_rng(0)
        centers = np.eye(3, 16)
        x = np.stack([centers[i] + rng.normal(0, 0.02, 16) for i in range(3) for _ in range(12)])
        labels, _ = kmeans(x, 3)
        groups = [set(np.where(labels == c)[0]) for c in range(3)]
        for g in groups:
            self.assertEqual(len(g), 12, "每个簇应包含 12 个点")

    def test_auto_k_range(self):
        self.assertEqual(auto_k(0), 1)
        self.assertEqual(auto_k(2), 2)
        self.assertTrue(2 <= auto_k(100) <= 8)

    def test_kmeans_single_point(self):
        labels, _ = kmeans(np.ones((1, 8), dtype=np.float32), 4)
        self.assertEqual(len(labels), 1)


class TestDuplicates(unittest.TestCase):
    def test_identical_vectors_grouped(self):
        v = l2_normalize(np.random.default_rng(5).normal(size=16))
        photos = [_record(1, v, "0000000000000000", 4000, 3000),
                  _record(2, v, "ffffffffffffffff", 1200, 900)]
        groups = find_duplicates(photos, clip_similarity=0.96)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].keep.id, 1, "应保留分辨率更高的那张")

    def test_unrelated_photos_not_grouped(self):
        rng = np.random.default_rng(7)
        photos = [_record(i, l2_normalize(rng.normal(size=16)),
                          f"{rng.integers(0, 2**63):016x}") for i in range(1, 5)]
        self.assertEqual(find_duplicates(photos, phash_distance=0, clip_similarity=0.99), [])


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.index = PhotoIndex(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.index.close()
        self.tmp.cleanup()

    def _insert(self, pid_vec: np.ndarray, sha: str, tags: list[dict]) -> int:
        return self.index.add_photo(
            path=f"C:/x/{sha}.jpg", sha1=sha, width=100, height=100, filesize=10,
            mtime=0.0, phash="0" * 16, taken_at=None, tags=tags, detections=[],
            caption="测试", embedding=pid_vec,
        )

    def test_insert_and_search_order(self):
        ra = l2_normalize(np.array([1.0, 0, 0, 0]))
        rb = l2_normalize(np.array([0, 1.0, 0, 0]))
        self._insert(ra, "a", [{"name": "猫", "group": "主体", "score": 0.9}])
        self._insert(rb, "b", [{"name": "雪山", "group": "场景", "score": 0.9}])
        self.assertEqual(self.index.count(), 2)

        results = self.index.search_by_vector(ra, top_k=2)
        self.assertEqual(results[0][0].sha1, "a")
        self.assertGreater(results[0][1], results[1][1])

    def test_sha1_is_idempotent(self):
        v = l2_normalize(np.array([1.0, 0, 0, 0]))
        self.assertIsNotNone(self._insert(v, "same", []))
        self.assertIsNone(self._insert(v, "same", []), "重复 SHA-1 应被跳过")
        self.assertEqual(self.index.count(), 1)

    def test_tag_filter(self):
        v = l2_normalize(np.array([1.0, 0, 0, 0]))
        self._insert(v, "c", [{"name": "猫", "group": "主体", "score": 0.9}])
        self.assertEqual(len(self.index.search_by_vector(v, top_k=3)), 1)
        self.assertEqual(len(self.index.search_by_vector(v, top_k=3, tag_filter=["狗"])), 0)

    def test_stats(self):
        v = l2_normalize(np.array([1.0, 0, 0, 0]))
        self._insert(v, "d", [{"name": "猫", "group": "主体", "score": 0.9}])
        stats = self.index.stats()
        self.assertEqual(stats["total"], 1)
        self.assertEqual(stats["top_tags"], {"猫": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
