"""Render report/ECOVision_4.0_Rapport_Scientifique.md into a styled, print-ready <=10-page A4 HTML/PDF document."""
import base64
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "report" / "ECOVision_4.0_Rapport_Scientifique.md"
OUT_HTML = ROOT / "report" / "ECOVision_4.0_Rapport_Scientifique_PrintPDF.html"


def embed_image_b64(rel_path: str) -> str:
    img_p = (MD_PATH.parent / rel_path).resolve()
    if not img_p.exists():
        return rel_path
    b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def md_to_academic_html(md_text: str) -> str:
    lines = md_text.splitlines()
    html_out = []
    in_table = False
    in_list = False

    def inline_fmt(s: str) -> str:
        # Images
        s = re.sub(
            r"!\[([^\]]*)\]\(([^)]+)\)",
            lambda m: f'<figure><img src="{embed_image_b64(m.group(2))}" alt="{m.group(1)}"/><figcaption>{m.group(1)}</figcaption></figure>',
            s,
        )
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_table:
                html_out.append("</tbody></table>")
                in_table = False
            if in_list:
                html_out.append("</ul>")
                in_list = False
            continue

        if stripped == "---":
            html_out.append("<hr/>")
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set(":- ") for c in cells):
                continue
            if not in_table:
                html_out.append("<table><thead><tr>" + "".join(f"<th>{inline_fmt(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                html_out.append("<tr>" + "".join(f"<td>{inline_fmt(c)}</td>" for c in cells) + "</tr>")
            continue

        if in_table:
            html_out.append("</tbody></table>")
            in_table = False

        if stripped.startswith("### "):
            html_out.append(f"<h3>{inline_fmt(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            html_out.append(f"<h2>{inline_fmt(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            html_out.append(f"<h1>{inline_fmt(stripped[2:])}</h1>")
        elif stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            if not in_list:
                html_out.append("<ul>")
                in_list = True
            item_txt = re.sub(r"^(-\s+|\d+\.\s+)", "", stripped)
            html_out.append(f"<li>{inline_fmt(item_txt)}</li>")
        else:
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(f"<p>{inline_fmt(stripped)}</p>")

    if in_table:
        html_out.append("</tbody></table>")
    if in_list:
        html_out.append("</ul>")
    return "\n".join(html_out)


body = md_to_academic_html(MD_PATH.read_text(encoding="utf-8"))
doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <title>ECOVision 4.0 — Rapport Scientifique Greenathon 1.0 (Coastal-FoundationSeg)</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters: [{{left: '$$', right: '$$', display: true}}, {{left: '$', right: '$', display: false}}]}});"></script>
  <style>
    @page {{ size: A4; margin: 13mm 14mm; }}
    body {{ font-family: 'Georgia', 'Times New Roman', serif; color: #0f172a; line-height: 1.42; font-size: 10pt; max-width: 210mm; margin: 0 auto; padding: 12px 20px; }}
    h1 {{ font-family: 'Segoe UI', sans-serif; font-size: 16pt; color: #0c4a6e; margin-bottom: 2px; }}
    h2 {{ font-family: 'Segoe UI', sans-serif; font-size: 11.8pt; color: #0369a1; border-bottom: 1.5px solid #bae6fd; padding-bottom: 2px; margin-top: 12px; margin-bottom: 6px; }}
    h3 {{ font-family: 'Segoe UI', sans-serif; font-size: 10.3pt; color: #1e293b; margin-top: 8px; margin-bottom: 4px; }}
    p, li {{ margin-bottom: 5px; text-align: justify; }}
    ul {{ margin: 4px 0 8px 18px; padding: 0; }}
    code {{ font-family: Consolas, monospace; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.8pt; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0; font-family: 'Segoe UI', sans-serif; font-size: 8.2pt; page-break-inside: avoid; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 4px 6px; text-align: center; }}
    th {{ background: #e0f2fe; color: #0c4a6e; font-weight: 700; }}
    td:first-child, th:first-child {{ text-align: left; }}
    figure {{ margin: 8px 0; text-align: center; page-break-inside: avoid; }}
    figure img {{ max-width: 96%; max-height: 205px; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }}
    figcaption {{ font-family: 'Segoe UI', sans-serif; font-size: 8pt; color: #475569; margin-top: 2px; }}
    hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 8px 0; }}
    .print-hint {{ background: #ecfdf5; border: 1px solid #10b981; padding: 8px 12px; border-radius: 6px; font-family: 'Segoe UI', sans-serif; font-size: 9pt; margin-bottom: 12px; }}
    @media print {{ .print-hint {{ display: none; }} body {{ padding: 0; }} }}
  </style>
</head>
<body>
  <div class="print-hint">
    <strong>Astuce Export PDF (&le; 10 pages) :</strong> Appuyez sur <code>Ctrl + P</code> &rarr; Destination : <strong>Enregistrer au format PDF</strong> (Marges : Par défaut, Format A4) pour générer le rapport PDF officiel à joindre au dossier compressé !
  </div>
  {body}
</body>
</html>
"""

OUT_HTML.write_text(doc, encoding="utf-8")
print(f"Generated print-ready A4 Report HTML -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
