"""把 reports/metrics.json 注入模板，生成 HTML 并用 Edge 渲染成 PDF。

两遍渲染：第一遍用占位页码生成 PDF，用 pypdf 找到每个 h1 所在页，
把真实页码写回目录后再渲染一次（目录数字不改变行数，分页稳定）。

运行：python scripts/build_report.py
产物：reports/202602024439-黄崇俊-项目报告.pdf
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from playwright.async_api import async_playwright
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "docs" / "report_template.html"
REPORT_DIR = ROOT / "reports"
PNG_NAME = "202602024439-黄崇俊-项目报告.pdf"
HTML_OUT = REPORT_DIR / "report.html"

SECTIONS = {
    "s1": "一、需求分析",
    "s2": "二、概要设计",
    "s3": "三、详细设计",
    "s4": "四、测试报告",
    "s5": "五、安装及使用",
    "s6": "六、项目总结",
    "s7": "参考文献",
}


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def load_tokens() -> dict[str, str]:
    m = json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8"))
    t, tr, ir, d, p, ds = m["tagging"], m["text_retrieval"], m["image_retrieval"], m["duplicate"], m["performance"], m["dataset"]
    tokens = {
        "images": str(ds["images"]),
        "labels": str(ds["labels"]),
        "hit1": fmt_pct(t["hit@1"]),
        "hit3": fmt_pct(t["hit@3"]),
        "hit5": fmt_pct(t["hit@5"]),
        "mean_rank": f"{t['mean_rank_hit']}",
        "recall5": fmt_pct(tr["recall@5"]),
        "mrr": f"{tr['mrr']:.3f}",
        "img_recall1": fmt_pct(ir["recall@1"]),
        "dup_recall": fmt_pct(d["duplicate_recall"]),
        "dup_mixed": str(d["false_merge_groups"]),
        "dup_groups": str(d["groups"]),
        "dup_queries": str(d["degraded_queries"]),
        "clip_mean": str(p["clip_ms_mean"]),
        "clip_p95": str(p["clip_ms_p95"]),
        "det_mean": str(p["detect_ms_mean"]),
        "det_p95": str(p["detect_ms_p95"]),
        "per_image": str(p["pipeline_per_image_s"]),
        "search_p95": str(p["search_ms_p95"]),
        "rss": str(int(round(p["rss_mb"]))),
    }
    return tokens


def render_html(tokens: dict[str, str], toc: dict[str, str] | None = None) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    toc = toc or {k: "–" for k in SECTIONS}
    for key, value in tokens.items():
        html = html.replace("{{" + key + "}}", value)
    for key in SECTIONS:
        html = html.replace("{{toc_" + key + "}}", toc.get(key, "–"))
    leftover = re.findall(r"\{\{[^}]+\}\}", html)
    if leftover:
        raise SystemExit(f"未替换的占位符: {leftover}")
    return html


async def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page()
        await page.goto(html_path.resolve().as_uri(), wait_until="load")
        await page.wait_for_timeout(700)
        await page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            margin={"top": "18mm", "bottom": "16mm", "left": "14mm", "right": "14mm"},
            header_template=(
                '<div style="font-size:8px;color:#94a3b8;width:100%;padding:0 14mm;'
                'font-family:Microsoft YaHei">Memoria 智能相册管家 · 人工智能应用导论作品报告</div>'
            ),
            footer_template=(
                '<div style="font-size:8px;color:#94a3b8;width:100%;text-align:center;'
                'font-family:Microsoft YaHei">第 <span class="pageNumber"></span> 页</div>'
            ),
        )
        await browser.close()


def find_toc(pdf_path: Path) -> dict[str, str]:
    reader = PdfReader(str(pdf_path))
    pages = [p.extract_text() or "" for p in reader.pages]
    toc: dict[str, str] = {}
    for key, title in SECTIONS.items():
        for idx in range(1, len(pages)):  # 跳过封面（第 1 页）与目录（第 2 页）
            # 目录页也包含这些字样，要求页面以标题开头才能真正定位到章节页
            body = pages[idx].strip()
            if title in body and ("目　录" not in body and "目 录" not in body):
                toc[key] = str(idx + 1)
                break
    missing = [k for k in SECTIONS if k not in toc]
    if missing:
        print("找不到章节页：", missing)
    return toc


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tokens = load_tokens()
    pdf_path = REPORT_DIR / PNG_NAME

    # 第一遍：占位页码
    HTML_OUT.write_text(render_html(tokens), encoding="utf-8")
    asyncio.run(html_to_pdf(HTML_OUT, pdf_path))
    toc = find_toc(pdf_path)
    print("TOC:", toc)

    # 第二遍：写入页码并重新渲染
    HTML_OUT.write_text(render_html(tokens, toc), encoding="utf-8")
    asyncio.run(html_to_pdf(HTML_OUT, pdf_path))
    toc2 = find_toc(pdf_path)
    if toc2 != toc:
        print("⚠ 第二遍页码发生漂移:", toc, "->", toc2)

    print("PDF:", pdf_path, pdf_path.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
