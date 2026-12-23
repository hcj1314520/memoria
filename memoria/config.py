"""Memoria 全局配置。

本模块集中管理：项目路径、模型选择、推理参数，以及整个系统最重要的
"中文标签体系"（taxonomy）。把标签体系从算法里抽出来，是为了让零样本
分类能力可以像配置一样被修改——用户换一套标签就换了一种用法。
"""

from __future__ import annotations

import os
from pathlib import Path

from . import bootstrap  # noqa: F401  —— 必须先于任何 huggingface_hub 的导入

# ---------------------------------------------------------------- 路径 ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("MEMORIA_DATA", PROJECT_ROOT / "data"))
SAMPLE_DIR = DATA_DIR / "samples"
CACHE_DIR = DATA_DIR / "cache"
WEIGHTS_DIR = DATA_DIR / "weights"
INDEX_DB = Path(os.getenv("MEMORIA_DB", DATA_DIR / "memoria.db"))
REPORT_DIR = PROJECT_ROOT / "reports"
ASSET_DIR = PROJECT_ROOT / "assets"

for _p in (DATA_DIR, SAMPLE_DIR, CACHE_DIR, WEIGHTS_DIR, REPORT_DIR, ASSET_DIR):
    _p.mkdir(parents=True, exist_ok=True)

HF_ENDPOINT = os.environ["HF_ENDPOINT"]

# ---------------------------------------------------------------- 模型 ----
# 中文 CLIP：文本塔与图像塔共享 512 维向量空间，是"零样本打标"和
# "以文搜图"的共同底座。
CLIP_MODEL = os.getenv("MEMORIA_CLIP_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")
CLIP_FALLBACK = "OFA-Sys/chinese-clip-vit-base-patch32"

# 目标检测：torchvision 的 Faster R-CNN（ResNet50-FPN v2），COCO 80 类。
DETECTOR = os.getenv("MEMORIA_DETECTOR", "fasterrcnn_resnet50_fpn_v2")
DETECTOR_THRESHOLD = float(os.getenv("MEMORIA_DET_TH", "0.55"))

DEVICE = os.getenv("MEMORIA_DEVICE", "cpu")
CLIP_BATCH_SIZE = int(os.getenv("MEMORIA_CLIP_BS", "8"))
MAX_IMAGE_SIDE = 1600  # 入库前统一缩放，兼顾质量与 CPU 推理速度

# ------------------------------------------------------------ 检索参数 ----
TOP_K_TAGS = 6            # 每张照片保留的标签数
DUP_PHASH_DISTANCE = 8    # 感知哈希汉明距离阈值（0~64）
DUP_CLIP_SIMILARITY = 0.985  # 语义近重复阈值（0.965 会把两张相似笔记本图误并）

# 标签先验抑制（hubness 校正）强度：通用审美标签在向量空间里"人缘太好"，
# 对任何图片都有较高相似度，减去其先验均值可以把它们压下去。
TAG_PRIOR_ALPHA = 0.5
# 检测结果的证据加成：检测器明确看到"狗"时，给"狗"这个标签加一点分。
DETECTION_BOOST = 0.02

# ------------------------------------------------------------ 标签体系 ----
# 分组的意义在于：不同组描述照片的不同侧面（拍到了什么 / 在哪 / 什么氛围），
# 前端可以分组展示，自动分册时也可以加权使用。
TAG_GROUPS: dict[str, list[str]] = {
    "场景": [
        "海边", "沙滩", "城市街道", "城市夜景", "森林", "雪山", "草原", "沙漠",
        "湖泊", "山谷", "瀑布", "公园", "花园", "田野", "公路", "桥梁", "码头",
        "室内房间", "客厅", "卧室", "厨房", "餐厅", "咖啡馆", "教室", "办公室",
        "图书馆", "商场", "地铁站", "机场", "车站", "健身房", "博物馆", "寺庙",
        "古镇", "高楼建筑", "住宅小区",
    ],
    "主体": [
        "人物", "多人合影", "儿童", "老人", "自拍", "婚礼", "宠物", "猫", "狗",
        "鸟", "鱼", "马", "野生动物", "花", "树", "水果", "蔬菜", "美食",
        "蛋糕甜点", "咖啡", "饮料", "汽车", "自行车", "摩托车", "公交车",
        "火车", "飞机", "轮船", "建筑", "桥梁结构", "手机", "笔记本电脑",
        "书本", "衣服", "鞋子", "玩具", "乐器", "运动器材", "文字招牌",
    ],
    "氛围": [
        "晴天", "阴天", "雨天", "下雪", "大雾", "日落黄昏", "日出清晨",
        "夜晚", "星空", "暖色调", "冷色调", "黑白照片", "高饱和度",
        "柔和光线", "强烈对比", "逆光",
    ],
    "拍摄": [
        "人像特写", "风景大景", "微距摄影", "航拍俯视", "街拍", "美食摄影",
        "建筑摄影", "剪影", "长曝光", "广角", "浅景深",
    ],
}

# 提示词模板集成（prompt ensembling）：同一个标签用多种句式编码后取平均，
# 可以显著降低单一模板带来的偏差，是 CLIP 零样本分类的标准技巧。
PROMPT_TEMPLATES = (
    "一张{}的照片",
    "{}的特写照片",
    "一张关于{}的摄影作品",
    "{}",
)

# 自动分册时不同标签组的权重：场景/主体更能代表"这次拍了什么"。
GROUP_WEIGHTS = {"场景": 1.0, "主体": 1.0, "氛围": 0.45, "拍摄": 0.35}

# -------------------------------------------------- COCO 英文类名→中文 ----
COCO_ZH: dict[str, str] = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "路牌", "parking meter": "停车计时器", "bench": "长椅",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
    "handbag": "手提包", "tie": "领带", "suitcase": "行李箱", "frisbee": "飞盘",
    "skis": "滑雪板", "snowboard": "单板滑雪", "sports ball": "球",
    "kite": "风筝", "baseball bat": "棒球棒", "baseball glove": "棒球手套",
    "skateboard": "滑板", "surfboard": "冲浪板", "tennis racket": "网球拍",
    "bottle": "瓶子", "wine glass": "酒杯", "cup": "杯子", "fork": "叉子",
    "knife": "刀", "spoon": "勺子", "bowl": "碗", "banana": "香蕉",
    "apple": "苹果", "sandwich": "三明治", "orange": "橙子", "broccoli": "西兰花",
    "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "披萨", "donut": "甜甜圈",
    "cake": "蛋糕", "chair": "椅子", "couch": "沙发", "potted plant": "盆栽",
    "bed": "床", "dining table": "餐桌", "toilet": "马桶", "tv": "电视",
    "laptop": "笔记本电脑", "mouse": "鼠标", "remote": "遥控器",
    "keyboard": "键盘", "cell phone": "手机", "microwave": "微波炉",
    "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽", "refrigerator": "冰箱",
    "book": "书", "clock": "时钟", "vase": "花瓶", "scissors": "剪刀",
    "teddy bear": "泰迪熊", "hair drier": "吹风机", "toothbrush": "牙刷",
}
