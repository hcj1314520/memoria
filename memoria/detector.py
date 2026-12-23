"""目标检测：torchvision Faster R-CNN + 中文标注绘制。

CLIP 给的是"整张图的语义标签"，颗粒度粗、没有位置信息；检测器则能给出
"画面上有哪些独立物体、各在哪"。两者互补，最终拼成一段结构化描述。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import COCO_ZH, DETECTOR, DETECTOR_THRESHOLD, DEVICE
from .utils import resize_for_model

logger = logging.getLogger(__name__)

_FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")

# 每个类别的标注色（RGB），让盒子在浅色照片上也足够醒目
_PALETTE = [
    (255, 86, 86), (255, 158, 66), (255, 214, 68), (150, 214, 96),
    (86, 208, 168), (86, 190, 255), (110, 148, 255), (178, 128, 255),
]


@dataclass(frozen=True)
class Detection:
    label: str          # 中文类名
    label_en: str       # COCO 英文类名
    score: float
    box: tuple[int, int, int, int]

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "label_en": self.label_en,
            "score": round(self.score, 4),
            "box": list(self.box),
        }


class Detector:
    """封装预训练 Faster R-CNN 的加载与推理。"""

    def __init__(self, name: str = DETECTOR, threshold: float = DETECTOR_THRESHOLD) -> None:
        self.name = name
        self.threshold = threshold
        self._model = None
        self._weights = None

    def _load(self) -> None:
        import torch
        from torchvision.models import detection as tvd

        factory = getattr(tvd, self.name)
        weight_enum = {
            "fasterrcnn_resnet50_fpn_v2": "FasterRCNN_ResNet50_FPN_V2_Weights",
            "fasterrcnn_resnet50_fpn": "FasterRCNN_ResNet50_FPN_Weights",
            "fasterrcnn_mobilenet_v3_large_fpn": "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
            "retinanet_resnet50_fpn_v2": "RetinaNet_ResNet50_FPN_V2_Weights",
        }.get(self.name)
        if weight_enum is None:
            raise ValueError(f"不支持的检测模型：{self.name}")
        weights = getattr(tvd, weight_enum).DEFAULT
        logger.info("加载检测模型：%s", self.name)
        model = factory(weights=weights, weights_backbone=None, box_score_thresh=0.05)
        model.eval().to(DEVICE)
        self._model = model
        self._weights = weights

    @property
    def model(self):
        if self._model is None:
            self._load()
        return self._model

    def detect(self, image: Image.Image, max_results: int = 20) -> list[Detection]:
        import torch

        _ = self.model  # 确保权重已加载
        img = resize_for_model(image)
        tensor = self._weights.transforms()(img).to(DEVICE)
        with torch.inference_mode():
            out = self.model([tensor])[0]
        cats = self._weights.meta["categories"]
        results: list[Detection] = []
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
            conf = float(score)
            if conf < self.threshold:
                break  # 输出已按分数降序，可提前结束
            en = str(cats[int(label)])
            x1, y1, x2, y2 = (int(v) for v in box.tolist())
            results.append(Detection(COCO_ZH.get(en, en), en, conf, (x1, y1, x2, y2)))
            if len(results) >= max_results:
                break
        return results

    def annotate(
        self,
        image: Image.Image,
        detections: list[Detection] | None = None,
        max_boxes: int = 12,
    ) -> Image.Image:
        """在图片上画检测框与中文标签，返回新图。"""
        detections = detections if detections is not None else self.detect(image)
        canvas = resize_for_model(image).copy()
        draw = ImageDraw.Draw(canvas)
        font = self._font(size=max(14, int(min(canvas.size) * 0.028)))

        for i, det in enumerate(detections[:max_boxes]):
            color = _PALETTE[i % len(_PALETTE)]
            x1, y1, x2, y2 = det.box
            width = max(2, int(min(canvas.size) * 0.004))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            text = f"{det.label} {det.score:.2f}"
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad = max(3, width)
            ty = max(0, y1 - th - 2 * pad)
            draw.rectangle([x1, ty, x1 + tw + 2 * pad, ty + th + 2 * pad], fill=color)
            draw.text((x1 + pad, ty + pad - 1), text, font=font, fill=(255, 255, 255))
        return canvas

    @staticmethod
    def _font(size: int):
        for cand in (_FONT_PATH, Path(r"C:\Windows\Fonts\simhei.ttf")):
            try:
                return ImageFont.truetype(str(cand), size)
            except Exception:
                continue
        return ImageFont.load_default()

    def summary(self, detections: list[Detection]) -> dict[str, float]:
        """把检测结果按类别聚合：{中文类名: 最高置信度}。"""
        agg: dict[str, float] = {}
        for det in detections:
            agg[det.label] = max(agg.get(det.label, 0.0), det.score)
        return dict(sorted(agg.items(), key=lambda kv: -kv[1]))


_DETECTOR: Detector | None = None


def get_detector() -> Detector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = Detector()
    return _DETECTOR
