"""Example table with image credits for the supplementary PDF (tex/examples.tex) and README (build/CREDITS.md).

    python supplementary/make_credits.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTHOR_FIX = {"This Photo was taken by Timothy A. Gonsalves.": "Timothy A. Gonsalves"}


def author(c):
    a = (c or {}).get("author", "")
    for k, v in AUTHOR_FIX.items():
        if a.startswith(k):
            return v
    return a


def tex(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def main():
    rows = json.load(open(os.path.join(ROOT, "supplementary/build/videos/index.json")))
    t = [r"\begin{tabular}{@{}rlcl@{}}", r"\toprule", r"\# & Video file & Pokes & Input credit (license) \\",
         r"\midrule"]
    md = ["# Credits", "", "Inputs of the comparison videos (`videos/`). Wikimedia Commons photos are used under the "
          "licenses below; the Pexels clips (first frames) come from ZipMo's Pexels benchmark (Pexels License). "
          "All videos are generated.", "", "| # | Video | Input | Pokes | Credit | License | Source |",
          "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        c = r["credit"] or {}
        if r["source"] == "photo":
            src, cred = "Wikimedia photo", f"{author(c)} ({c.get('license', '')})"
        else:
            src, cred = "Pexels clip", "Pexels clip (Pexels License)"
        f = r["file"].replace(".mp4", "")
        t.append(f"{i} & \\texttt{{{tex(f)}}} & {r['n']} & {tex(cred)} \\\\")
        md.append(f"| {i} | `{r['file']}` | {src} | {r['n']} | {author(c) or '-'} | {c.get('license', '')} | "
                  f"{c.get('source') or '-'} |")
    t += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(ROOT, "supplementary/tex/examples.tex"), "w").write("\n".join(t) + "\n")
    open(os.path.join(ROOT, "supplementary/build/CREDITS.md"), "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
