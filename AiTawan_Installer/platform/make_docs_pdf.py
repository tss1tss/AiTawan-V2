"""Render user documents (Markdown) to PDF for the release package.

    python make_docs_pdf.py                          # docs\\INSTALL_TH.md -> docs\\INSTALL_TH.pdf
    python make_docs_pdf.py docs\\INSTALL_TH.md --out Output

Uses the `markdown` package and a headless Chromium-based browser
(Microsoft Edge on Windows, or Chrome/Chromium) to print the page to PDF.
Thai text uses Leelawadee UI / Tahoma on Windows (Loma / Noto on Linux).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

CSS = """
@page { size: A4; margin: 16mm 14mm 18mm 14mm; }
html { font-size: 10.5pt; }
body { font-family: "Leelawadee UI", "Tahoma", "Loma", "Noto Sans Thai", "Segoe UI", sans-serif;
       color: #1d2327; line-height: 1.55; }
h1 { font-size: 20pt; color: #00838F; border-bottom: 3px solid #00BCD4; padding-bottom: 4px; margin: 0 0 6px; }
h2 { font-size: 13.5pt; color: #00838F; margin: 18px 0 6px; padding-top: 4px;
     border-top: 1px solid #d5e3e6; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12px 0 4px; break-after: avoid; }
p, li { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; break-inside: avoid; font-size: 9.5pt; }
th, td { border: 1px solid #c9d6d9; padding: 4px 7px; vertical-align: top; text-align: left; }
th { background: #e6f6f8; }
code { font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace; font-size: 8.8pt;
       background: #f2f5f6; padding: 0 3px; border-radius: 3px; }
pre { background: #f2f5f6; border: 1px solid #dbe4e6; border-radius: 5px; padding: 7px 9px;
      white-space: pre-wrap; word-break: break-all; break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { margin: 8px 0; padding: 6px 10px; background: #fff8e1; border-left: 4px solid #FFB300; }
hr { border: none; border-top: 1px solid #d5e3e6; margin: 10px 0; }
.header { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
.header img { width: 40px; height: 40px; }
.footer-note { margin-top: 16px; font-size: 8.5pt; color: #6b7b80; }
"""

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "chrome", "google-chrome", "chromium", "chromium-browser",
]


def find_browser() -> str | None:
    env = os.environ.get("AITAWAN_PDF_BROWSER")
    if env:
        return env
    for cand in BROWSER_CANDIDATES:
        if os.path.isabs(cand) and Path(cand).is_file():
            return cand
        found = shutil.which(cand)
        if found:
            return found
    return None


def render(md_file: Path, out_dir: Path) -> Path:
    import markdown

    body = markdown.markdown(
        md_file.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"]
    )
    icon = HERE / "assets" / "app.png"
    header = f'<div class="header"><img src="{icon.as_uri()}"></div>' if icon.is_file() else ""
    html = (
        "<!doctype html><html lang='th'><head><meta charset='utf-8'>"
        f"<title>{md_file.stem}</title><style>{CSS}</style></head><body>"
        f"{header}{body}"
        "</body></html>"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{md_file.stem}.pdf"
    browser = find_browser()
    if browser is None:
        raise SystemExit("No Edge/Chrome/Chromium found (set AITAWAN_PDF_BROWSER=<path to browser>)")

    with tempfile.TemporaryDirectory() as tmp:
        html_file = Path(tmp) / f"{md_file.stem}.html"
        html_file.write_text(html, encoding="utf-8")
        cmd = [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer", "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf}", html_file.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise SystemExit(f"PDF was not created: {pdf}")
    return pdf


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Markdown user docs to PDF")
    parser.add_argument("files", nargs="*", type=Path,
                        default=[HERE / "docs" / "INSTALL_TH.md"])
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: next to the .md)")
    args = parser.parse_args()
    for md in args.files:
        pdf = render(md, args.out or md.parent)
        print(f"PDF: {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
