"""Compile ScopeRF-RAG_项目结题报告.md into an offline, publication-grade LaTeX-styled A4 PDF.

Pipeline (100% offline, zero downloads):
  1. Pandoc (--mathml) converts Markdown + LaTeX math into clean semantic HTML5 + native MathML.
  2. Post-processes bold table captions (**表 X：...**) & figure captions (**图 X：...**)
     into semantic academic caption elements glued to their tables/figures.
  3. Wraps with A4 academic CSS (LXGW WenKai -> STKaiTi, booktabs three-line tables,
     clean running headers/footers, strict break-inside: avoid).
  4. Headless Chrome prints to A4 PDF; pypdfium2 renders preview PNGs for visual inspection.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DELIV_DIR = REPO_ROOT / "deliverables"
MD_PATH = DELIV_DIR / "ScopeRF-RAG_项目结题报告.md"
HTML_PATH = REPO_ROOT / "outputs" / "ScopeRF-RAG_项目结题报告.print.html"
PDF_PATH = DELIV_DIR / "ScopeRF-RAG_项目结题报告.pdf"
PREVIEW_DIR = REPO_ROOT / "outputs" / "report_pdf_preview"

PANDOC_EXE = os.environ.get("PANDOC_EXE") or shutil.which("pandoc") or r"C:\Program Files\Pandoc\pandoc.exe"
CHROME_EXE = (
    os.environ.get("CHROME_EXE")
    or shutil.which("google-chrome")
    or shutil.which("chromium")
    or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)
EDGE_EXE = os.environ.get("EDGE_EXE") or shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

ACADEMIC_CSS = r"""
@page {
  size: A4 portrait;
  margin: 18mm 18mm 18mm 18mm;
  @top-left {
    content: "ScopeRF-RAG 项目结题报告";
    font-family: "LXGW WenKai Screen", "LXGW WenKai", "STKaiti", "KaiTi", serif;
    font-size: 8.2pt;
    color: #64748b;
    white-space: nowrap;
  }
  @top-right {
    content: "2026 年 12 月";
    font-family: "LXGW WenKai Screen", "LXGW WenKai", "STKaiti", "KaiTi", serif;
    font-size: 8.2pt;
    color: #64748b;
    white-space: nowrap;
  }
  @bottom-center {
    content: "— " counter(page) " —";
    font-family: "Cambria", "Times New Roman", serif;
    font-size: 8.8pt;
    color: #475569;
  }
}

@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}

* {
  box-sizing: border-box;
}

body {
  font-family: "LXGW WenKai Screen", "LXGW WenKai", "STKaiti", "KaiTi", "SimSun", serif;
  font-size: 9.8pt;
  line-height: 1.55;
  color: #111827;
  margin: 0;
  padding: 0;
  text-align: justify;
  word-break: break-word;
}

/* Title & Authors Banner */
h1:first-of-type {
  font-family: "LXGW WenKai Screen", "LXGW WenKai", "MiSans", "Microsoft YaHei", sans-serif;
  font-size: 15.6pt;
  font-weight: 700;
  line-height: 1.35;
  text-align: center;
  color: #0f172a;
  margin: 0 0 6pt 0;
  padding: 0 2pt;
}

.authors-line {
  text-align: center;
  font-size: 10.6pt;
  color: #1e293b;
  letter-spacing: 0.4pt;
  margin: 0 0 11pt 0;
}

h2 {
  font-family: "MiSans", "Google Sans", "Microsoft YaHei", sans-serif;
  font-size: 12.8pt;
  font-weight: 700;
  color: #0f172a;
  margin: 14pt 0 6pt 0;
  padding-bottom: 3pt;
  border-bottom: 1.1pt solid #1a56db;
  break-after: avoid;
  page-break-after: avoid;
}

h3 {
  font-family: "MiSans", "Google Sans", "Microsoft YaHei", sans-serif;
  font-size: 10.9pt;
  font-weight: 700;
  color: #1e3a8a;
  margin: 10pt 0 4.5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}

p {
  margin: 0 0 6pt 0;
}

hr {
  border: none;
  border-top: 0.6pt solid #e2e8f0;
  margin: 9pt 0;
}

ul, ol {
  margin: 3pt 0 6.5pt 0;
  padding-left: 17pt;
}

li {
  margin-bottom: 2.5pt;
}

/* Blockquote (Contract Clause Box) */
blockquote {
  margin: 6pt 0 8pt 0;
  padding: 6.5pt 11pt;
  background: #f8fafc;
  border-left: 3pt solid #1a56db;
  border-top: 0.5pt solid #e2e8f0;
  border-right: 0.5pt solid #e2e8f0;
  border-bottom: 0.5pt solid #e2e8f0;
  border-radius: 0 4pt 4pt 0;
  break-inside: avoid;
}

blockquote p:last-child {
  margin-bottom: 0;
}

/* Code & Architecture Diagram */
code {
  font-family: "Ubuntu Mono", "Consolas", "Courier New", monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
}

pre {
  background: #f8fafc;
  border: 0.7pt solid #cbd5e1;
  border-radius: 4pt;
  padding: 6.5pt 9pt;
  margin: 6pt 0 8pt 0;
  overflow-x: hidden;
  white-space: pre-wrap;
  break-inside: avoid;
}

pre code {
  background: none;
  padding: 0;
  font-size: 8.2pt;
  line-height: 1.44;
  color: #1e293b;
}

/* Academic Booktabs Three-Line Tables */
.table-caption {
  text-align: center;
  font-family: "MiSans", "Microsoft YaHei", sans-serif;
  font-size: 9.3pt;
  font-weight: 700;
  color: #0f172a;
  margin: 9pt 0 3.5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 2pt 0 9pt 0;
  font-size: 8.5pt;
  line-height: 1.42;
  border-top: 1.4pt solid #0f172a;
  border-bottom: 1.4pt solid #0f172a;
  break-inside: avoid;
  page-break-inside: avoid;
}

thead th {
  font-family: "MiSans", "Microsoft YaHei", sans-serif;
  font-weight: 700;
  color: #0f172a;
  background: #f8fafc;
  border-bottom: 0.8pt solid #334155;
  padding: 4pt 4.5pt;
  text-align: left;
  white-space: nowrap;
}

tbody td {
  padding: 3.8pt 4.5pt;
  border-bottom: 0.4pt solid #e2e8f0;
  vertical-align: top;
}

tbody td[style*="text-align: center"] {
  white-space: nowrap;
}

tbody tr:last-child td {
  border-bottom: none;
}

tbody tr:nth-child(even) {
  background: #fcfdff;
}

table code {
  font-size: 7.9pt;
  background: transparent;
  padding: 0;
  white-space: nowrap;
}

/* Figures & Captions */
.figure-block {
  text-align: center;
  margin: 8pt 0 10pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

.figure-block img {
  max-width: 94%;
  max-height: 88mm;
  height: auto;
  border: 0.5pt solid #e2e8f0;
  border-radius: 4pt;
  padding: 2.5pt;
  background: #ffffff;
}

.figure-caption {
  text-align: center;
  font-family: "MiSans", "Microsoft YaHei", sans-serif;
  font-size: 9.1pt;
  font-weight: 700;
  color: #1e293b;
  margin-top: 3.5pt;
}

/* Native MathML styling */
math {
  font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif;
  font-size: 10.0pt;
}

math[display="block"] {
  display: block;
  text-align: center;
  margin: 6pt auto;
  font-size: 10.5pt;
}
"""


def _postprocess_html(body_html: str) -> str:
    # 1. Insert authors line right under the first H1
    authors_html = '<p class="authors-line">王朝廷 &nbsp;&nbsp; 钟执法 &nbsp;&nbsp; 郭宇浩 &nbsp;&nbsp; 邱昱杰 &nbsp;&nbsp; 张文皓 &nbsp;&nbsp; 薛圣涛</p>'
    body_html = re.sub(r"(<h1[^>]*>.*?</h1>)", r"\1\n" + authors_html, body_html, count=1, flags=re.S)

    # 2. Style bold table captions: <p><strong>表 X：...</strong></p> -> <p class="table-caption">表 X：...</p>
    body_html = re.sub(
        r"<p><strong>(表\s*\d+[：:].*?)</strong></p>",
        r'<p class="table-caption">\1</p>',
        body_html,
        flags=re.S,
    )

    # 3. Combine <figure><img ...><figcaption>...</figcaption></figure> + following <p><strong>图 X：...</strong></p>
    def _merge_figure(m: re.Match[str]) -> str:
        img_tag = m.group(1)
        cap_txt = m.group(2)
        # Convert relative figures/ path to file URI so Chrome loads cleanly from outputs/
        img_tag = re.sub(
            r'src="figures/([^"]+)"',
            lambda im: f'src="{(DELIV_DIR / "figures" / im.group(1)).resolve().as_uri()}"',
            img_tag,
        )
        return f'<div class="figure-block">{img_tag}<div class="figure-caption">{cap_txt}</div></div>'

    body_html = re.sub(
        r"<figure>\s*(<img[^>]+>)\s*(?:<figcaption[^>]*>.*?</figcaption>)?\s*</figure>\s*<p><strong>(图\s*\d+[：:].*?)</strong></p>",
        _merge_figure,
        body_html,
        flags=re.S,
    )
    # Fallback if Pandoc outputs <p><img ...></p>
    body_html = re.sub(
        r"<p>\s*(<img[^>]+>)\s*</p>\s*<p><strong>(图\s*\d+[：:].*?)</strong></p>",
        _merge_figure,
        body_html,
        flags=re.S,
    )

    # 4. Remove horizontal rules right before h2 (h2 already has crisp blue rule)
    body_html = re.sub(r"<hr\s*/?>\s*(?=<h2)", "", body_html)
    return body_html


def build_pdf() -> None:
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            PANDOC_EXE,
            str(MD_PATH),
            "--from=gfm+tex_math_dollars",
            "--to=html5",
            "--mathml",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    body_html = _postprocess_html(proc.stdout)

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>ScopeRF-RAG 项目结题报告</title>
  <style>{ACADEMIC_CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    HTML_PATH.write_text(full_html, encoding="utf-8")

    browser = CHROME_EXE if Path(CHROME_EXE).exists() else EDGE_EXE
    subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            f"--print-to-pdf={PDF_PATH}",
            "--no-pdf-header-footer",
            HTML_PATH.resolve().as_uri(),
        ],
        check=True,
    )
    print(f"PDF generated: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")

    # Render pages to PNG for visual inspection
    import pypdfium2 as pdfium

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob("*.png"):
        old.unlink()
    pdf = pdfium.PdfDocument(str(PDF_PATH))
    for i, page in enumerate(pdf):
        page.render(scale=1.5).to_pil().save(PREVIEW_DIR / f"page_{i + 1}.png")
    print(f"Rendered {len(pdf)} PDF pages to {PREVIEW_DIR}")


if __name__ == "__main__":
    build_pdf()
