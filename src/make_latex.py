"""Convert the report (same story/flowables as make_report.py -> same text and numbers) into the OFFICIAL
CVPR author-kit LaTeX format, plus an Overleaf-ready ZIP.

Output: report/latex/main.tex (+ cvpr.sty, preamble.tex, ieeenat_fullname.bst, figures)
        report/P34_report_latex_overleaf.zip   -> upload to Overleaf, Recompile, Download PDF
Style files: https://github.com/cvpr-org/author-kit (cloned into third_party/author-kit).
"""
import os
import re
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(__file__))
import make_report as R  # noqa: E402  (loads results/tables, defines story())
from reportlab.platypus import Image, KeepTogether, Paragraph, Table  # noqa: E402

ROOT = R.ROOT
OUT = os.path.join(ROOT, "report", "latex"); KIT = os.path.join(ROOT, "third_party", "author-kit")

ENT = {"&beta;": r"$\beta$", "&plusmn;": r"$\pm$", "&mdash;": "---", "&ndash;": "--", "&rarr;": r"$\rightarrow$",
       "&le;": r"$\le$", "&ge;": r"$\ge$", "&times;": r"$\times$", "&darr;": r"$\downarrow$", "&minus;": r"$-$",
       "&middot;": r"$\cdot$", "&Sigma;": r"$\Sigma$", "&lambda;": r"$\lambda$", "&amp;": r"\&", "&lt;": r"\textless{}",
       "&gt;": r"\textgreater{}", "&nbsp;": "~", "&Delta;": r"$\Delta$"}
TAG = {"<b>": r"\textbf{", "</b>": "}", "<i>": r"\textit{", "</i>": "}", "<sub>": r"\textsubscript{", "</sub>": "}",
       "<sup>": r"\textsuperscript{", "</sup>": "}", "<br/>": r" \\ "}
CITE = {"6": "fraz2012", "7": "frangi1998", "10": "hoover2000", "11": "hu2019", "12": "kirchhoff2024", "17": "li2020iternet",
        "20": "mosinska2018", "23": "ronneberger2015", "26": "shit2021", "27": "staal2004", "28": "stucki2023"}


def esc(t):
    t = t.replace("\\", r"\textbackslash{}")
    for a, b in [("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("&", r"\&"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\^{}"), ("$", r"\$"), ("≥", r"$\ge$"), ("≤", r"$\le$"), ("−", "-"), ("|", r"$|$")]:
        t = t.replace(a, b)
    return t


def tex(markup):
    out = []
    for tok in re.split(r"(<[^>]+>|&\w+;|https?://[^\s<)]+|\[\d+\])", markup):
        if not tok:
            continue
        if tok in TAG:
            out.append(TAG[tok])
        elif tok in ENT:
            out.append(ENT[tok])
        elif tok.startswith("http"):
            out.append(r"\url{" + tok + "}")
        elif re.fullmatch(r"\[\d+\]", tok) and tok[1:-1] in CITE:
            if out: out[-1] = out[-1].rstrip()
            out.append(r"~\cite{" + CITE[tok[1:-1]] + "}")
        elif tok.startswith("<"):
            out.append("")
        else:
            out.append(esc(tok))
    return "".join(out)


def caption(par, kind):
    t = re.sub(rf"^{kind} \d+\.\s*", "", par.text)
    return tex(t)


def table_tex(tb, cap):
    # a <br/> inside a cell must NOT become "\\" (that would end the table row and shift all columns)
    rows = [[tex(c.text.replace("<br/>", " ")) if isinstance(c, Paragraph) else tex(str(c)) for c in r] for r in tb._cellvalues]
    n = len(rows[0])
    body = [" & ".join(rows[0]) + r" \\ \midrule"] + [" & ".join(r) + r" \\" for r in rows[1:]]
    return ("\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{" + cap + "}\n\\resizebox{\\columnwidth}{!}{%\n"
            "\\begin{tabular}{l" + "c" * (n - 1) + "}\n\\toprule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def figure_tex(img, cap):
    fn = os.path.basename(img.filename)
    wide = "overlays" in img.filename or "fig5_failure_crop" in fn
    if "overlays" in img.filename:
        fn = "overlay_" + fn
    env = "figure*" if wide else "figure"
    w = "\\textwidth" if wide else "\\linewidth"
    return f"\\begin{{{env}}}[t]\n\\centering\n\\includegraphics[width={w}]{{fig/{fn}}}\n\\caption{{{cap}}}\n\\end{{{env}}}\n", img.filename, fn


def main():
    os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
    for f in ["cvpr.sty", "preamble.tex", "ieeenat_fullname.bst"]:
        shutil.copy(os.path.join(KIT, f), os.path.join(OUT, f))
    title = authors = ""; body = []; refs = []; in_abs = False; figs = []

    def flow(items):
        nonlocal title, authors, in_abs
        items = list(items); i = 0
        while i < len(items):
            fl = items[i]
            if isinstance(fl, KeepTogether):
                flow(fl._content); i += 1; continue
            if isinstance(fl, Image):
                cap = caption(items[i + 1], "Figure") if i + 1 < len(items) and isinstance(items[i + 1], Paragraph) else ""
                t, src, fn = figure_tex(fl, cap); body.append(t); figs.append((src, fn)); i += 2; continue
            if isinstance(fl, Paragraph):
                st = fl.style.name; txt = fl.text
                if st == "cap" and i + 1 < len(items) and isinstance(items[i + 1], Table):
                    body.append(table_tex(items[i + 1], caption(fl, "Table"))); i += 2; continue
                if st == "t":
                    title = tex(txt)
                elif st == "a":  # one item per line so the long repo URL never overflows the page
                    authors = (r"Soumya Smita Sahoo (1024240041) \qquad Himasri Chadalavada (1024240038) \\[2pt]" + "\n"
                               r"{\normalsize UCS532 Computer Vision --- Open Challenge P34} \\" + "\n"
                               r"{\small Code: \url{" + R.REPO + "}}")
                elif st == "h1":
                    if in_abs:
                        body.append("\\end{abstract}\n"); in_abs = False
                    if txt == "Abstract":
                        body.append("\\begin{abstract}"); in_abs = True
                    elif txt != "References":
                        body.append("\\section{" + tex(re.sub(r"^\d+\.\s*", "", txt)) + "}")
                elif st == "h2":
                    body.append("\\subsection{" + tex(re.sub(r"^\d+\.\d+\s*", "", txt)) + "}")
                elif st == "ref":
                    m = re.match(r"\[(\d+)\]\s*(.*)", txt); refs.append((CITE[m.group(1)], tex(m.group(2))))
                else:
                    body.append(tex(txt) + "\n")
            i += 1

    flow(R.story())
    if in_abs:
        body.append("\\end{abstract}\n")
    for src, fn in figs:
        shutil.copy(src, os.path.join(OUT, "fig", fn))
    bib = "\n".join(f"\\bibitem{{{k}}} {t}" for k, t in refs)
    doc = rf"""% P34 report -- generated by src/make_latex.py from the same tables as P34_report.pdf (official CVPR author kit)
\documentclass[10pt,twocolumn,letterpaper]{{article}}
\usepackage[pagenumbers]{{cvpr}}  % non-anonymous version with page numbers (course submission)
\input{{preamble}}
\usepackage{{graphicx,booktabs,url}}
\definecolor{{cvprblue}}{{rgb}}{{0.21,0.49,0.74}}
\usepackage[breaklinks,colorlinks,allcolors=cvprblue]{{hyperref}}
\def\confName{{CVPR}}
\def\confYear{{2027}}
\title{{{title}}}
\author{{{authors}}}
\begin{{document}}
\maketitle
{chr(10).join(body)}
{{\small
\begin{{thebibliography}}{{99}}
{bib}
\end{{thebibliography}}
}}
\end{{document}}
"""
    mt = os.path.join(OUT, "main.tex")  # rewrite only if content changed, so its timestamp marks real number changes
    if not os.path.exists(mt) or open(mt, encoding="utf-8").read() != doc:
        open(mt, "w", encoding="utf-8").write(doc)
    zp = os.path.join(ROOT, "report", "P34_report_latex_overleaf.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(OUT):
            for f in fs:
                z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), OUT))
    print("wrote", os.path.join(OUT, "main.tex"), "and", zp, f"({len(figs)} figures, {len(refs)} refs)")


if __name__ == "__main__":
    main()
