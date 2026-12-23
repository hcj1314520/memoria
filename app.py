"""Memoria Web 界面（Gradio）。

启动::

    python app.py                # http://127.0.0.1:7860
    python app.py --port 7870    # 指定端口

界面分为五个工作区：单图解析 / 语义检索 / 自动分册 / 重复清理 / 数据看板，
对应报告"概要设计"中的功能模块划分。
"""

from __future__ import annotations

from memoria import bootstrap  # noqa: F401  —— 环境变量须先于 gradio 导入生效
import argparse
import logging
import threading
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from memoria.albums import build_albums, find_duplicates
from memoria.caption import build_caption
from memoria.config import ASSET_DIR, DATA_DIR, PROJECT_ROOT, SAMPLE_DIR
from memoria.index import PhotoIndex
from memoria.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("memoria.app")

_GRADIO6 = int(gr.__version__.split(".")[0]) >= 6  # 6.0 起 theme/css 属于 launch()

UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_PIPE: Pipeline | None = None
_PIPE_LOCK = threading.Lock()
_STARTED_AT = time.time()


def get_pipeline() -> Pipeline:
    """懒加载：界面秒开，模型等第一次点击时再加载。"""
    global _PIPE
    if _PIPE is None:
        with _PIPE_LOCK:
            if _PIPE is None:
                _PIPE = Pipeline()
    return _PIPE


# ---------------------------------------------------------------- 组件 ----
def tag_panel(tags) -> str:
    if not tags:
        return '<div class="hint">暂无标签</div>'
    rows = []
    for t in tags:
        # tags 可能来自数据类的 Tag，也可能是数据库里的 dict，这里统一处理
        if isinstance(t, dict):
            name, group, score = t.get("name", ""), t.get("group", ""), float(t.get("score", 0))
        else:
            name, group, score = t.name, t.group, float(t.score)
        rows.append(
            f'<div class="tag-row"><span class="tag-name">{name}</span>'
            f'<span class="tag-group">{group}</span>'
            f'<div class="bar"><i style="width:{score * 100:.0f}%"></i></div>'
            f'<b>{score * 100:.0f}%</b></div>'
        )
    return '<div class="tagpanel">' + "".join(rows) + "</div>"


def detection_rows(detections) -> list[list]:
    rows = []
    for d in detections:
        if hasattr(d, "as_dict"):
            d = d.as_dict()
        box = d.get("box") or [0, 0, 0, 0]
        rows.append([d["label"], d.get("label_en", ""), f"{float(d['score']):.3f}",
                     f"({box[0]}, {box[1]}, {box[2]}, {box[3]})"])
    return rows


def gallery_items(results) -> list[tuple[str, str]]:
    items = []
    for photo, score in results:
        caption = f"{score:.3f}｜" + "·".join(photo.top_tags(2))
        items.append((photo.path, caption))
    return items


# ------------------------------------------------------------ 回调函数 ----
def ui_analyze(image: Image.Image | None):
    if image is None:
        return None, "请先上传一张照片。", '<div class="hint">等待分析…</div>', []
    pipe = get_pipeline()
    analysis = pipe.analyze(image.convert("RGB"), "<upload>")
    annotated = pipe.detector.annotate(analysis.image, analysis.detections)
    caption = analysis.caption + (
        f"\n\n耗时：CLIP {analysis.timings['clip']}s / 检测 {analysis.timings['detect']}s"
    )
    return annotated, caption, tag_panel(analysis.tags), detection_rows(analysis.detections)


def ui_ingest_upload(image: Image.Image | None):
    if image is None:
        return "请先上传一张照片。"
    pipe = get_pipeline()
    out = UPLOAD_DIR / f"upload_{int(time.time() * 1000)}.png"
    image.convert("RGB").save(out)
    pid = pipe.ingest_file(out)
    if pid is None:
        return "这张照片已经在库中了（SHA-1 去重命中）。"
    return f"已入库，编号 #{pid}，当前共 {pipe.index.count()} 张。"


def ui_scan(root: str, progress=gr.Progress()):
    pipe = get_pipeline()
    root = (root or "").strip() or str(SAMPLE_DIR)
    if not Path(root).exists():
        return f"目录不存在：{root}"

    def report(i: int, total: int, name: str) -> None:
        progress((i, total), desc=f"{i}/{total} {name}")

    stats = pipe.ingest_many(root, progress=report)
    msg = (
        f"扫描 {stats['scanned']} 张，新入库 {stats['added']} 张，"
        f"跳过重复 {stats['skipped']} 张，失败 {len(stats['failed'])} 张；"
        f"总耗时 {stats['seconds']}s（平均 {stats['per_image']}s/张），"
        f"库内共 {pipe.index.count()} 张。"
    )
    if stats["failed"]:
        msg += "\n失败示例：" + "；".join(f"{n}（{e[:40]}）" for n, e in stats["failed"][:3])
    return msg


def ui_search_text(query: str, top_k: int):
    pipe = get_pipeline()
    if not query.strip():
        return [], "请输入检索语句。"
    t0 = time.perf_counter()
    results = pipe.search_text(query, top_k=int(top_k))
    cost = (time.perf_counter() - t0) * 1000
    msg = f"「{query}」命中 {len(results)} 张，检索耗时 {cost:.0f} ms。"
    return gallery_items(results), msg


def ui_search_image(image: Image.Image | None, top_k: int):
    pipe = get_pipeline()
    if image is None:
        return [], "请上传一张查询图。"
    results = pipe.search_image(image, top_k=int(top_k))
    return gallery_items(results), f"以图搜图命中 {len(results)} 张。"


def ui_build_albums(k: float):
    pipe = get_pipeline()
    photos = pipe.index.all_photos()
    if len(photos) < 2:
        return [], '<div class="hint">库内照片不足 2 张，先去"语义检索"页扫描一个目录。</div>'
    t0 = time.perf_counter()
    albums = build_albums(photos, k=int(k) if k else None)
    pipe.index.save_albums([(a.name, a.summary, a.cover, a.photo_ids) for a in albums])
    cost = (time.perf_counter() - t0) * 1000

    by_id = {p.id: p for p in photos}
    items, cards = [], []
    for idx, album in enumerate(albums, 1):
        cards.append(
            f'<div class="album-card"><h4>{idx}. {album.name}</h4>'
            f'<p>{album.summary}</p></div>'
        )
        for pid in album.photo_ids:
            photo = by_id.get(pid)
            if photo:
                items.append((photo.path, f"{album.name}｜" + "·".join(photo.top_tags(2))))
    html = (
        f'<div class="hint">共生成 {len(albums)} 个主题相册，耗时 {cost:.0f} ms</div>'
        + '<div class="album-grid">' + "".join(cards) + "</div>"
    )
    return items, html


def ui_duplicates():
    pipe = get_pipeline()
    photos = pipe.index.all_photos()
    groups = find_duplicates(photos)
    if not groups:
        return [], '<div class="hint">未发现重复照片。</div>'
    items, rows = [], []
    for idx, group in enumerate(groups, 1):
        rows.append(
            f'<tr><td>组 {idx}</td><td>{len(group.photos)}</td>'
            f'<td>{Path(group.keep.path).name}</td><td>{group.reason}</td></tr>'
        )
        for photo in group.photos:
            flag = "保留" if photo.id == group.keep.id else "重复"
            items.append((photo.path, f"组{idx}·{flag}｜{photo.name}"))
    html = (
        f'<div class="hint">发现 {len(groups)} 组疑似重复，'
        f'共 {sum(len(g.photos) for g in groups)} 张</div>'
        '<table class="dup-table"><thead><tr><th>分组</th><th>数量</th>'
        "<th>建议保留</th><th>判定依据</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )
    return items, html


def ui_dashboard() -> str:
    pipe = get_pipeline()
    stats = pipe.index.stats()
    top_tags = stats["top_tags"]
    max_count = max(top_tags.values()) if top_tags else 1
    bars = "".join(
        f'<div class="krow"><span>{name}</span><div class="bar"><i style="width:{cnt / max_count * 100:.0f}%"></i></div><b>{cnt}</b></div>'
        for name, cnt in list(top_tags.items())[:12]
    )
    objects = "".join(
        f'<span class="chip">{name} ×{cnt}</span>' for name, cnt in stats["top_objects"].items()
    ) or '<span class="hint">暂无</span>'
    return f"""
    <div class="dash">
      <div class="kpi"><b>{stats['total']}</b><span>照片总数</span></div>
      <div class="kpi"><b>{stats['avg_tags']}</b><span>平均标签数</span></div>
      <div class="kpi"><b>{stats['albums']}</b><span>主题相册</span></div>
      <div class="kpi"><b>{stats['total_bytes'] / 1024 / 1024:.1f}MB</b><span>占用空间</span></div>
    </div>
    <h4>高频标签 Top12</h4><div class="klist">{bars}</div>
    <h4>检测到的物体</h4><div class="chips">{objects}</div>
    """


# ---------------------------------------------------------------- 样式 ----
CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
#hero {background: linear-gradient(120deg,#1f2937 0%,#2f4f6f 55%,#3f7f8f 100%);
       color:#fff; padding:22px 26px; border-radius:14px; margin-bottom:14px;}
#hero h1 {margin:0 0 6px 0; font-size:26px; letter-spacing:1px;}
#hero p {margin:0; opacity:.85; font-size:13px;}
.tagpanel {display:flex; flex-direction:column; gap:6px;}
.tag-row {display:grid; grid-template-columns: 96px 46px 1fr 44px; align-items:center; gap:8px;
          font-size:13px; color:#1f2937;}
.tag-name {font-weight:600;}
.tag-group {font-size:11px; color:#6b7280; background:#f3f4f6; border-radius:4px; text-align:center;}
.bar {background:#eef2f7; border-radius:6px; height:8px; overflow:hidden;}
.bar i {display:block; height:100%; background:linear-gradient(90deg,#4f8cff,#41c0a8);}
.tag-row b {font-size:12px; color:#374151; text-align:right;}
.hint {font-size:13px; color:#6b7280;}
.dash {display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:16px;}
.kpi {background:#f8fafc; border:1px solid #e5e7eb; border-radius:10px; padding:12px;}
.kpi b {display:block; font-size:22px; color:#2563eb;}
.kpi span {font-size:12px; color:#6b7280;}
.klist .krow {display:grid; grid-template-columns:96px 1fr 40px; gap:8px; align-items:center;
              font-size:12px; margin:4px 0;}
.chips .chip {display:inline-block; background:#eef4ff; color:#1d4ed8; border-radius:999px;
              padding:3px 10px; margin:3px 4px 3px 0; font-size:12px;}
.album-grid {display:grid; grid-template-columns:repeat(2,1fr); gap:10px;}
.album-card {background:#f8fafc; border:1px solid #e5e7eb; border-left:4px solid #4f8cff;
             border-radius:8px; padding:10px 12px;}
.album-card h4 {margin:0 0 4px 0; font-size:14px;}
.album-card p {margin:0; font-size:12px; color:#4b5563;}
.dup-table {width:100%; border-collapse:collapse; font-size:13px;}
.dup-table th,.dup-table td {border-bottom:1px solid #e5e7eb; padding:6px 8px; text-align:left;}
.dup-table th {background:#f3f4f6;}
"""

HERO = """
<div id="hero">
  <h1>Memoria · 智能相册管家</h1>
  <p>Chinese-CLIP 零样本打标 + Faster R-CNN 目标检测 + 语义检索 / 自动分册 / 重复清理
     ｜ 全程离线 CPU 可跑</p>
</div>
"""

THEME = gr.themes.Soft()


# ---------------------------------------------------------------- 布局 ----
def build_demo() -> gr.Blocks:
    # Gradio 6 把 theme / css 从 Blocks 构造器挪到了 launch()，这里做版本兼容
    blocks_kwargs = {} if _GRADIO6 else {"theme": THEME, "css": CSS}
    with gr.Blocks(title="Memoria 智能相册管家", **blocks_kwargs) as demo:
        gr.HTML(HERO)

        with gr.Tab("① 单图解析"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(label="上传照片", type="pil", height=320)
                    with gr.Row():
                        btn_analyze = gr.Button("开始解析", variant="primary")
                        btn_add = gr.Button("加入相册库")
                    add_msg = gr.Markdown("")
                with gr.Column(scale=1):
                    img_out = gr.Image(label="目标检测结果", type="pil", height=320)
                    desc = gr.Textbox(label="结构化描述", lines=3)
            tags_html = gr.HTML(label="零样本标签")
            det_table = gr.Dataframe(
                headers=["物体", "英文类名", "置信度", "位置"],
                datatype=["str", "str", "str", "str"],
                interactive=False, label="检测明细",
            )

            btn_analyze.click(ui_analyze, inputs=img_in, outputs=[img_out, desc, tags_html, det_table])
            btn_add.click(ui_ingest_upload, inputs=img_in, outputs=add_msg)

        with gr.Tab("② 语义检索"):
            with gr.Row():
                root_box = gr.Textbox(
                    value=str(SAMPLE_DIR), label="相册目录（递归扫描）", scale=4,
                    info="默认使用项目自带的 data/samples",
                )
                btn_scan = gr.Button("扫描并入库", variant="secondary", scale=1)
            scan_msg = gr.Markdown("")
            with gr.Row():
                with gr.Column(scale=2):
                    query = gr.Textbox(label="用一句话描述你要找的照片",
                                       placeholder="例如：海边日落、和朋友一起吃饭、雪山脚下的湖")
                    top_k = gr.Slider(1, 24, value=12, step=1, label="返回数量")
                    btn_search = gr.Button("语义检索", variant="primary")
                with gr.Column(scale=2):
                    q_img = gr.Image(label="或以图搜图", type="pil", height=170)
                    btn_sim = gr.Button("查找相似照片")
            search_msg = gr.Markdown("")
            gallery = gr.Gallery(label="检索结果", columns=4, height=420, object_fit="cover")

            btn_scan.click(ui_scan, inputs=root_box, outputs=scan_msg)
            btn_search.click(ui_search_text, inputs=[query, top_k], outputs=[gallery, search_msg])
            btn_sim.click(ui_search_image, inputs=[q_img, top_k], outputs=[gallery, search_msg])

        with gr.Tab("③ 自动分册"):
            with gr.Row():
                k_slider = gr.Slider(2, 8, value=4, step=1, label="相册数量 k")
                btn_album = gr.Button("自动分册", variant="primary", scale=1)
            album_html = gr.HTML("")
            album_gallery = gr.Gallery(label="分册结果", columns=5, height=460, object_fit="cover")
            btn_album.click(ui_build_albums, inputs=k_slider, outputs=[album_gallery, album_html])

        with gr.Tab("④ 重复清理"):
            btn_dup = gr.Button("检测重复照片", variant="primary")
            dup_html = gr.HTML("")
            dup_gallery = gr.Gallery(label="重复组", columns=5, height=380, object_fit="cover")
            btn_dup.click(ui_duplicates, inputs=None, outputs=[dup_gallery, dup_html])

        with gr.Tab("⑤ 数据看板"):
            btn_dash = gr.Button("刷新统计", variant="primary")
            dash_html = gr.HTML("")
            btn_dash.click(ui_dashboard, inputs=None, outputs=dash_html)

        gr.Markdown(
            "<div class='hint'>Memoria 1.0 ｜ 课程作品 · 人工智能应用导论 ｜ "
            "模型权重离线存放于 data/weights</div>"
        )
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Memoria 智能相册管家")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成公网分享链接")
    args = parser.parse_args()

    demo = build_demo()
    launch_kwargs = dict(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        allowed_paths=[str(DATA_DIR), str(PROJECT_ROOT), str(ASSET_DIR)],
    )
    if _GRADIO6:
        launch_kwargs.update(theme=THEME, css=CSS)
    demo.queue().launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
