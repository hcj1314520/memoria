"""把 docs/diagrams.html 中的示意图导出为 PNG。"""

import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "docs" / "diagrams.html").as_uri()
OUT = ROOT / "assets"
TARGETS = [("arch", "fig_arch"), ("mod", "fig_modules"), ("er", "fig_er")]


async def main() -> int:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1200, "height": 1000}, device_scale_factor=2)
        await page.goto(HTML, wait_until="load")
        await page.wait_for_timeout(600)
        for sel, name in TARGETS:
            el = page.locator(f"#{sel}")
            await el.screenshot(path=str(OUT / f"{name}.png"))
            box = await el.bounding_box()
            print(name, box)
        await browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
