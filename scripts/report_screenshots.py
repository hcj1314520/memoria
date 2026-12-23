"""用 Edge + Playwright 抓取界面截图（仅用于生成报告配图）。"""

import asyncio
from pathlib import Path

from playwright.async_api import async_playwright, Page

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
URL = "http://127.0.0.1:7860"
SAMPLE = str(ROOT / "data" / "samples" / "beach_1.jpg")
DUP_DIR = str(ROOT / "data" / "samples_dup")


async def shot(page: Page, name: str, full: bool = False) -> None:
    out = ASSETS / f"{name}.png"
    await page.screenshot(path=str(out), full_page=full)
    print("  saved", out.name)


async def body_has(page: Page, needle: str, timeout: int = 120000) -> bool:
    try:
        await page.wait_for_function(
            "(t) => document.body.innerText.includes(t)", arg=needle, timeout=timeout
        )
        return True
    except Exception:
        return False


async def open_tab(page: Page, label: str) -> None:
    await page.get_by_role("tab", name=label).first.click()
    await page.wait_for_timeout(800)


async def main() -> int:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 950}, device_scale_factor=2)
        await page.goto(URL, wait_until="networkidle", timeout=120000)
        await page.wait_for_timeout(2500)
        print("title:", await page.title())
        await shot(page, "ui_home")

        # ---------- Tab1 单图解析 ----------
        await page.locator("input[type=file]").first.set_input_files(SAMPLE)
        await page.wait_for_timeout(1200)
        await page.get_by_role("button", name="开始解析").click()
        print("  analyze ok:", await body_has(page, "耗时", 180000))
        await page.wait_for_timeout(800)
        await shot(page, "ui_analyze", full=True)

        # ---------- Tab2 语义检索 ----------
        await open_tab(page, "② 语义检索")
        await page.get_by_label("用一句话描述你要找的照片").fill("海边日落 沙滩")
        await page.get_by_role("button", name="语义检索", exact=True).click()
        print("  search ok:", await body_has(page, "命中", 120000))
        await page.wait_for_timeout(1500)
        await shot(page, "ui_search", full=True)

        # 扫描重复样本目录
        await page.get_by_label("相册目录（递归扫描）").fill(DUP_DIR)
        await page.get_by_role("button", name="扫描并入库").click()
        ok = await body_has(page, "新入库", 180000)
        print("  scan ok:", ok)
        if not ok:
            txt = await page.inner_text("body")
            print("  body snippet:", txt[-800:])
        await page.wait_for_timeout(800)

        # ---------- Tab3 自动分册 ----------
        await open_tab(page, "③ 自动分册")
        await page.get_by_role("button", name="自动分册").click()
        await body_has(page, "个主题相册", 60000)
        await page.wait_for_timeout(1200)
        await shot(page, "ui_albums", full=True)

        # ---------- Tab4 重复清理 ----------
        await open_tab(page, "④ 重复清理")
        await page.get_by_role("button", name="检测重复照片").click()
        ok = await body_has(page, "疑似重复", 60000)
        print("  dup ok:", ok)
        await page.wait_for_timeout(1000)
        await shot(page, "ui_duplicates", full=True)

        # ---------- Tab5 数据看板 ----------
        await open_tab(page, "⑤ 数据看板")
        await page.get_by_role("button", name="刷新统计").click()
        await body_has(page, "照片总数", 60000)
        await page.wait_for_timeout(1200)
        txt = await page.inner_text("body")
        (ROOT / "reports" / "_ui_last_text.txt").write_text(txt, encoding="utf-8")
        await shot(page, "ui_dashboard", full=True)

        await browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
