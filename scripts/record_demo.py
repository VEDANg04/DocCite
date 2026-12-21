"""Record docs/demo.gif by driving the DocCite web UI in a headless browser.

Start DocCite first (with Ollama or OpenAI configured), then run:

    pip install playwright pillow
    playwright install chromium      # or pass --chrome to use an installed Google Chrome
    python scripts/record_demo.py

The script uploads eval/notes.pdf, asks the questions below and saves every
frame into an animated GIF. The answers in the GIF come from the live app;
only the loading waits are shortened (see --max-wait-ms).
"""

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    "When is the project meeting?",
    "Which embedding model is used?",
    "Who presents the demo?",  # not in the PDF: shows the "I don't know" fallback
]
VIEWPORT = {"width": 900, "height": 720}


class Recorder:
    def __init__(self, page):
        self.page = page
        self.frames: list[tuple[Image.Image, int]] = []

    def snap(self, duration_ms: int = 80) -> None:
        png = self.page.screenshot(type="png")
        self.frames.append((Image.open(io.BytesIO(png)).convert("RGB"), duration_ms))

    def hold(self, duration_ms: int) -> None:
        self.snap(duration_ms)

    def type(self, selector: str, text: str) -> None:
        self.page.click(selector)
        for char in text:
            self.page.keyboard.type(char)
            self.snap(55)

    def wait_until(self, condition_js: str, max_shown_ms: int, timeout_s: float = 300) -> None:
        """Wait for a condition, showing at most max_shown_ms of the wait in the GIF."""
        deadline = time.monotonic() + timeout_s
        shown_ms = 0
        while not self.page.evaluate(condition_js):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for: {condition_js}")
            if shown_ms < max_shown_ms:
                self.snap(200)
                shown_ms += 200
            time.sleep(0.2)

    def save(self, path: Path, width: int) -> None:
        images = []
        for image, _ in self.frames:
            height = round(image.height * width / image.width)
            small = image.resize((width, height), Image.LANCZOS)
            images.append(small.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        path.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=[duration for _, duration in self.frames],
            loop=0,
            optimize=False,
        )


def record(url: str, output: Path, pdf: Path, width: int, use_chrome: bool, max_wait_ms: int) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome" if use_chrome else None)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2)
        page.goto(url)
        rec = Recorder(page)
        rec.hold(1200)

        page.set_input_files("#file-input", str(pdf))
        rec.hold(700)
        page.click("#upload-button")
        rec.wait_until(
            "document.querySelector('#upload-status').textContent.startsWith('Indexed')", max_wait_ms
        )
        rec.hold(1500)

        for question in QUESTIONS:
            page.fill("#question", "")
            rec.type("#question", question)
            rec.hold(400)
            page.click("#ask-button")
            # The answer card is updated once the response arrives and the status line is cleared.
            rec.wait_until(
                "!document.querySelector('#ask-button').disabled"
                " && document.querySelector('#ask-status').textContent === ''",
                max_wait_ms,
            )
            rec.hold(3200)

        browser.close()
    rec.save(output, width)
    print(f"Saved {len(rec.frames)} frames to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000/")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "demo.gif")
    parser.add_argument("--pdf", type=Path, default=ROOT / "eval" / "notes.pdf")
    parser.add_argument("--width", type=int, default=800, help="GIF width in pixels")
    parser.add_argument(
        "--max-wait-ms", type=int, default=1600,
        help="longest stretch of each loading wait to keep in the GIF (a slow local model is trimmed)",
    )
    parser.add_argument("--chrome", action="store_true", help="use the installed Google Chrome")
    args = parser.parse_args()
    record(args.url, args.output, args.pdf, args.width, args.chrome, args.max_wait_ms)


if __name__ == "__main__":
    main()
