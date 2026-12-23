"""CLIP 推理引擎：零样本中文打标 + 文本/图像向量编码。

设计要点
--------
1. **标签词库预编码**：把全部标签 × 全部提示词模板一次性编码成矩阵并缓存，
   之后每张照片只需一次图像前向，就能与整个标签库做余弦匹配。
2. **模板集成**：同一标签用多种句式取平均向量，降低单句模板的偏差。
3. **自适应打分**：CLIP 的原始余弦值集中在 0.2~0.4 区间，不适合直接当概率。
   这里用"该图所有标签相似度的 z-score → sigmoid"做重标定，得到稳定的
   0~1 置信度，方便前端展示与阈值过滤。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .config import (
    CACHE_DIR,
    CLIP_BATCH_SIZE,
    CLIP_FALLBACK,
    CLIP_MODEL,
    DETECTION_BOOST,
    DEVICE,
    PROMPT_TEMPLATES,
    TAG_PRIOR_ALPHA,
    TAG_GROUPS,
    TOP_K_TAGS,
)
from .utils import l2_normalize, resize_for_model

logger = logging.getLogger(__name__)


def _to_tensor(out):
    """兼容不同 transformers 版本的返回值。

    旧版本 ``get_*_features`` 直接返回 Tensor；5.x 起返回
    ``BaseModelOutputWithPooling``，投影后的向量在 ``pooler_output`` 中。
    """
    if hasattr(out, "detach"):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        value = getattr(out, attr, None)
        if value is not None and hasattr(value, "detach"):
            return value
    if isinstance(out, (tuple, list)) and out and hasattr(out[0], "detach"):
        return out[0]
    raise TypeError(f"无法从 {type(out)} 中提取特征向量")


@dataclass(frozen=True)
class Tag:
    """一个标签及其置信度。"""

    name: str
    group: str
    score: float

    def as_dict(self) -> dict:
        return {"name": self.name, "group": self.group, "score": round(self.score, 4)}


class ClipEngine:
    """封装 Chinese-CLIP 的加载、编码与打标。"""

    def __init__(self, model_name: str = CLIP_MODEL, device: str = DEVICE) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._tag_names: list[str] = []
        self._tag_groups: list[str] = []
        self._tag_index: dict[str, int] = {}
        self._prior: np.ndarray | None = None
        self._bank: np.ndarray | None = None

    # ------------------------------------------------------------ 模型 ----
    @property
    def model(self):
        if self._model is None:
            self._load()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self._load()
        return self._processor

    def _load(self) -> None:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        errors: list[str] = []
        for name in (self.model_name, CLIP_FALLBACK):
            try:
                logger.info("加载 CLIP 模型：%s", name)
                self._processor = ChineseCLIPProcessor.from_pretrained(name)
                self._model = ChineseCLIPModel.from_pretrained(name)
                self._model.eval().to(self.device)
                self.model_name = name
                logger.info("CLIP 就绪，向量维度 %d", self._model.config.projection_dim)
                return
            except Exception as exc:  # 主模型不可用时自动降级
                errors.append(f"{name}: {exc}")
                logger.warning("加载 %s 失败，尝试下一个来源", name)
        raise RuntimeError("无法加载 CLIP 模型：\n" + "\n".join(errors))

    # ------------------------------------------------------- 特征编码 ----
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """批量编码图像，返回 L2 归一化后的 (N, D) 矩阵。"""
        import torch

        feats: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), CLIP_BATCH_SIZE):
                batch = [resize_for_model(im) for im in images[start : start + CLIP_BATCH_SIZE]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                out = self.model.get_image_features(**inputs)
                feats.append(_to_tensor(out).detach().cpu().numpy().astype(np.float32))
        return l2_normalize(np.concatenate(feats, axis=0))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """编码中文文本，返回 L2 归一化后的 (N, D) 矩阵。"""
        import torch

        with torch.inference_mode():
            inputs = self.processor(
                text=list(texts), padding=True, truncation=True,
                max_length=64, return_tensors="pt",
            ).to(self.device)
            out = self.model.get_text_features(**inputs)
        return l2_normalize(_to_tensor(out).detach().cpu().numpy().astype(np.float32))

    # --------------------------------------------------------- 标签库 ----
    def _bank_cache_path(self) -> Path:
        key = hashlib.sha1(
            (self.model_name + "|" + "|".join(PROMPT_TEMPLATES) + "|" +
             "|".join(t for tags in TAG_GROUPS.values() for t in tags)).encode("utf-8")
        ).hexdigest()[:16]
        return CACHE_DIR / f"tagbank_{key}.npz"

    def ensure_tag_bank(self) -> np.ndarray:
        """构建（或从缓存加载）标签向量矩阵，形状 (标签数, D)。"""
        if self._bank is not None:
            return self._bank

        names: list[str] = []
        groups: list[str] = []
        for group, tags in TAG_GROUPS.items():
            for tag in tags:
                names.append(tag)
                groups.append(group)
        self._tag_names, self._tag_groups = names, groups
        self._tag_index = {n: i for i, n in enumerate(names)}

        cache = self._bank_cache_path()
        if cache.exists():
            try:
                data = np.load(cache)
                if data["bank"].shape[0] == len(names):
                    self._bank = data["bank"].astype(np.float32)
                    logger.info("命中标签库缓存：%s", cache.name)
                    return self._bank
            except Exception:
                logger.warning("标签库缓存损坏，重新编码")

        prompts: list[str] = []
        owner: list[int] = []
        for idx, tag in enumerate(names):
            for tpl in PROMPT_TEMPLATES:
                prompts.append(tpl.format(tag))
                owner.append(idx)
        logger.info("编码标签库：%d 个标签 / %d 条提示词", len(names), len(prompts))

        vecs = self.encode_texts(prompts)
        bank = np.zeros((len(names), vecs.shape[1]), dtype=np.float32)
        owner_arr = np.asarray(owner)
        for idx in range(len(names)):
            bank[idx] = vecs[owner_arr == idx].mean(axis=0)
        bank = l2_normalize(bank)

        self._bank = bank
        try:
            np.savez_compressed(cache, bank=bank, names=np.array(names), groups=np.array(groups))
        except Exception:
            logger.warning("标签库缓存写入失败，本次运行不受影响")
        return bank

    # ----------------------------------------------------------- 打标 ----
    def tag_prior(self) -> np.ndarray:
        """标签的"人缘"先验：与其余标签的平均相似度（标准化后）。

        CLIP 存在 hubness 现象——少数文本向量离所有图像都近（比如"风景大景"
        "高饱和度"）。减去这个先验，能显著减少"万能标签"占据 Top-6 的情况。
        """
        if self._prior is None:
            bank = self.ensure_tag_bank()
            sim = bank @ bank.T
            np.fill_diagonal(sim, np.nan)
            raw = np.nanmean(sim, axis=1)
            std = float(raw.std() + 1e-6)
            # 截断到 ±1：过度惩罚会把"长曝光""航拍俯视"这类冷门标签推到榜首
            self._prior = np.clip((raw - raw.mean()) / std, -1.0, 1.0).astype(np.float32)
        return self._prior

    def tag_image(
        self,
        image: Image.Image,
        top_k: int = TOP_K_TAGS,
        boost: dict[str, float] | None = None,
    ) -> list[Tag]:
        return self.tag_images([image], top_k=top_k, boost=[boost])[0]

    def tag_images(
        self,
        images: Sequence[Image.Image],
        top_k: int = TOP_K_TAGS,
        boost: Sequence[dict[str, float] | None] | None = None,
    ) -> list[list[Tag]]:
        emb = self.encode_images(images)
        return [
            self.tag_from_embedding(vec, top_k=top_k, boost=(boost[i] if boost else None))
            for i, vec in enumerate(emb)
        ]

    def tag_from_embedding(
        self,
        embedding: np.ndarray,
        top_k: int = TOP_K_TAGS,
        boost: dict[str, float] | None = None,
    ) -> list[Tag]:
        """由已算好的图像向量得到标签，避免重复前向。"""
        bank = self.ensure_tag_bank()
        sims = (bank @ np.asarray(embedding, dtype=np.float32).ravel()).astype(np.float32)
        sims = sims - TAG_PRIOR_ALPHA * 0.02 * self.tag_prior()
        if boost:
            for name, value in boost.items():
                idx = self._tag_index.get(name)
                if idx is not None:
                    sims[idx] += DETECTION_BOOST * float(value)
        return self._scores_to_tags(sims, top_k)
    def _scores_to_tags(self, sims: np.ndarray, top_k: int) -> list[Tag]:
        """把余弦相似度重标定为 0~1 的展示分。

        CLIP 的余弦值高度集中在 0.2~0.45，直接展示会让用户误以为"都不像"。
        这里用逐图 z-score 再过一个温度放大的 sigmoid：既保留排序，
        又让"明显更匹配的标签"落到 0.8 以上、"凑数的标签"落到 0.3 以下。
        """
        mu, sigma = float(sims.mean()), float(sims.std() + 1e-6)
        z = (sims - mu) / (sigma * 1.2)
        prob = 1.0 / (1.0 + np.exp(-z))

        # 分组多样性：同一分组最多取 2 个，避免"高饱和度/暖色调"这类通用
        # 标签挤占场景与主体标签的位置，让六个标签覆盖照片的不同侧面。
        order = np.argsort(-sims)
        picked: list[int] = []
        per_group: dict[str, int] = {}
        for i in order:
            group = self._tag_groups[i]
            if per_group.get(group, 0) >= 2:
                continue
            per_group[group] = per_group.get(group, 0) + 1
            picked.append(int(i))
            if len(picked) >= top_k:
                break
        return [
            Tag(self._tag_names[i], self._tag_groups[i], float(prob[i]))
            for i in picked
        ]

    def similar(self, a: np.ndarray, b: np.ndarray) -> float:
        """两个已归一化向量的余弦相似度。"""
        return float(np.dot(a.ravel(), b.ravel()))


_ENGINE: ClipEngine | None = None


def get_engine() -> ClipEngine:
    """进程级单例：模型体积大，避免界面每次交互重复加载。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ClipEngine()
    return _ENGINE
