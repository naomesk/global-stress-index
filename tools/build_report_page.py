"""Turn the Word report into docs/report.html (run after you change the report).

    python -m tools.build_report_page path/to/Report.docx

Needs pandoc. Writes docs/report.html, docs/figures/figN.png and copies the
Word file to docs/downloads/. Nothing else in docs/ is touched.
"""
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/style.css">
</head>
<body class="{cls}">
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <a class="brand" href="index.html">Global Stress Index</a>
  <nav aria-label="Site">
    <a href="report.html"{a_report}>Report</a>
    <a href="guide.html"{a_guide}>Reproduce</a>
    <a href="downloads/End_of_the_World_Report.docx">Word file</a>
    <a class="repo" href="#" data-repo>Code</a>
  </nav>
</header>
{body}
<footer class="foot">Woosong University · Introduction to Machine Learning · Fall 2026</footer>
<script src="assets/site.js"></script>
</body>
</html>
"""


def pandoc(docx: Path, media: Path) -> str:
    r = subprocess.run(["pandoc", str(docx), "-t", "html5", "--mathml", f"--extract-media={media}"],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"pandoc failed:\n{r.stderr}")
    return r.stdout


def build(docx: Path):
    DOCS.mkdir(exist_ok=True)
    (DOCS / "figures").mkdir(exist_ok=True)
    (DOCS / "downloads").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        h = pandoc(docx, Path(tmp))
        # ---- title block: everything before the first <h1>
        first = h.index("<h1")
        head, h = h[:first], h[first:]
        paras = [re.sub(r"<[^>]+>|\s+", " ", p).strip() for p in re.findall(r"<p>(.*?)</p>", head, re.S)]
        title, authors, school, course, date = (paras + [""] * 5)[:5]
        # duplicate title paragraph right after the keywords
        h = re.sub(r"(<p><em>Keywords:</em>.*?</p>)\s*<p><strong>[^<]*?</strong></p>", r"\1", h, count=1, flags=re.S)
        # ---- images -> docs/figures
        n = 0

        def img(m):
            nonlocal n
            n += 1
            src = Path(m.group(1))
            shutil.copy(src, DOCS / "figures" / f"fig{n}.png")
            alt = html.escape(html.unescape(m.group(2)), quote=True)
            return f'<img src="figures/fig{n}.png" alt="{alt}" loading="lazy">'
        h = re.sub(r'<img\s+src="([^"]+)"[^>]*?alt="([^"]*)"\s*/>', img, h, flags=re.S)
        # ---- captions
        def fig(m):
            kind, num, cap, body = m.group(1), m.group(2), m.group(3), m.group(4)
            body = body.strip()
            if kind == "Table":
                body = f'<div class="scroll">{body}</div>'
            else:
                body = re.sub(r"^<p>(.*)</p>$", r"\1", body, flags=re.S)
            cls = kind.lower()
            return (f'<figure class="{cls}" id="{cls}-{num}"><figcaption><b>{kind} {num}</b>'
                    f'<span>{cap}</span></figcaption>{body}</figure>')
        h = re.sub(r"<p><strong>(Table|Figure) (\d+)</strong></p>\s*<p><em>([^<]*?)</em></p>\s*"
                   r"(<table[^>]*>.*?</table>|<p><img[^>]*></p>)", fig, h, flags=re.S)
        # appendix tables (Table A1) get the same treatment
        h = re.sub(r"<p><strong>(Table) (A\d+)</strong></p>\s*<p><em>(.*?)</em></p>\s*(<table>.*?</table>)",
                   fig, h, flags=re.S)
        # ---- numbered equations
        def eq(m):
            return (f'<div class="eq"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
                    f'{m.group(1)}</math><span class="eqno">({m.group(2)})</span></div>')
        h = re.sub(r'<p>\s*<math display="inline"[^>]*>(.*?)</math>\s*\((\d+)\)\s*</p>', eq, h, flags=re.S)
        # ---- cross references in running text (not inside captions)
        parts = re.split(r"(<figcaption>.*?</figcaption>|<h[12][^>]*>.*?</h[12]>|<[^>]+>)", h, flags=re.S)
        for i, part in enumerate(parts):
            if part.startswith("<"):
                continue
            parts[i] = re.sub(r"\b(Table|Figure) (\d+)\b",
                              lambda m: f'<a href="#{m.group(1).lower()}-{m.group(2)}">{m.group(0)}</a>', part)
        h = "".join(parts)
        # Appendix table references
        h = re.sub(r"(?<![\w\"#>-])Table (A\d+)\b", lambda m: f'<a href="#table-{m.group(1)}">{m.group(0)}</a>', h)
        # ---- section toc
        toc = []
        for m in re.finditer(r'<h([12]) id="([^"]+)">(.*?)</h\1>', h, re.S):
            toc.append((int(m.group(1)), m.group(2), re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(3)))))
        toc_html = "".join(f'<li class="l{lv}"><a href="#{i}">{t}</a></li>' for lv, i, t in toc)
        h = re.sub(r"<h1 ", '<h1 class="sec" ', h)
    body = f"""<div class="paper">
<aside class="toc" aria-label="Contents"><p>Contents</p><ol>{toc_html}</ol></aside>
<main id="main" class="article">
<div class="titleblock">
<h1 class="title">{title}</h1>
<p class="authors">{authors}</p>
<p class="affil">{school}<br>{course}<br>{date}</p>
<p class="dl"><a href="downloads/End_of_the_World_Report.docx">Download the Word version</a></p>
</div>
{h}
</main></div>"""
    page = SHELL.format(title=f"{title} | Report", desc="Final report: a yearly Global Stress Index for 1959-2024.",
                        cls="reportpage", body=body, a_report=' aria-current="page"', a_guide="")
    (DOCS / "report.html").write_text(page, encoding="utf8")
    target = DOCS / "downloads" / "End_of_the_World_Report.docx"
    if docx.resolve() != target.resolve():
        shutil.copy(docx, target)
    print(f"docs/report.html written: {len(toc)} headings, {n} figures, "
          f"{len(re.findall('<table', h))} tables, {len(re.findall('class=\"eq\"', h))} equations")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(Path(sys.argv[1]))
