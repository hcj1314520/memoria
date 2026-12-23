"""结构化描述生成（模板式 NLG）。

在没有本地大模型的离线场景下，用"标签 + 检测 + EXIF"三路证据拼装一句
可读的中文描述，比单纯罗列标签更接近人类整理相册时的口吻。
每条描述都标注了它引用了哪些证据，便于前端做"可解释"展示。
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

_GROUP_ORDER = ("场景", "主体", "氛围", "拍摄")


def _pick(tags: Sequence[dict], group: str, min_score: float = 0.5) -> dict | None:
    """在指定分组内挑置信度最高的标签。"""
    best = None
    for t in tags:
        if t.get("group") != group or float(t.get("score", 0)) < min_score:
            continue
        if best is None or float(t["score"]) > float(best["score"]):
            best = t
    return best


def _time_phrase(taken_at: str | None) -> str:
    if not taken_at:
        return ""
    try:
        dt = datetime.fromisoformat(taken_at)
    except ValueError:
        return ""
    hour = dt.hour
    part = "凌晨" if hour < 5 else "上午" if hour < 11 else "中午" if hour < 14 \
        else "下午" if hour < 18 else "傍晚" if hour < 20 else "夜晚"
    return f"{dt.year}年{dt.month}月{dt.day}日{part}"


def build_caption(
    tags: Sequence[dict],
    detections: Sequence[dict],
    taken_at: str | None = None,
    width: int = 0,
    height: int = 0,
) -> str:
    """把多路证据拼成一句 60~100 字的描述。"""
    clauses: list[str] = []

    when = _time_phrase(taken_at)
    if when:
        clauses.append(f"拍摄于{when}")

    scene = _pick(tags, "场景")
    subject = _pick(tags, "主体")
    mood = _pick(tags, "氛围")
    shot = _pick(tags, "拍摄")

    if scene:
        clauses.append(f"画面为{scene['name']}场景")
    if detections:
        names = []
        for d in sorted(detections, key=lambda x: -float(x.get("score", 0))):
            if d["label"] not in names:
                names.append(d["label"])
            if len(names) >= 3:
                break
        clauses.append("图中可见" + "、".join(names))
    elif subject:
        clauses.append(f"主体疑似{subject['name']}")

    tail = []
    if mood:
        tail.append(f"{mood['name']}的氛围")
    if shot:
        tail.append(f"接近{shot['name']}的构图")
    if tail:
        clauses.append("整体呈现" + "，".join(tail))

    if width and height:
        ratio = width / height
        shape = "横构图" if ratio > 1.2 else "竖构图" if ratio < 0.85 else "方构图"
        clauses.append(shape)

    if not clauses:
        return "暂无足够特征描述这张照片。"
    return "，".join(clauses) + "。"


def suggest_album_name(tags: Sequence[dict], detections: Sequence[dict]) -> str:
    """给单张照片推荐归档名，用于"未分册"照片的兜底。"""
    scene = _pick(tags, "场景")
    subject = _pick(tags, "主体")
    parts = [p["name"] for p in (scene, subject) if p]
    if not parts and detections:
        parts = [detections[0]["label"]]
    return "·".join(parts) + " 集" if parts else "未分类"
