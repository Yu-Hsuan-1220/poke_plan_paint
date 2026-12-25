"""Final analysis of the user study: table + figure for the report.

    python userstudy/analyze.py --log userstudy/data/responses.snapshot_1223_2108.jsonl --keep_failed   # reported numbers
    ... userstudy/analyze.py --log <responses.jsonl> --out <dir> --fig <pdf>   # e.g. on a test log

Reads the private answer log and manifest (the same logic as the admin page: server.py) and writes
  results/userstudy/summary.json   every number below
  results/userstudy/summary.md     readable summary + the sentence for the report
  results/userstudy/table.tex      Table 3 rows: Ours' win rate [95% CI] vs. each baseline, per question
  report/fig/userstudy.pdf (+.png) the same win rates as dots with CIs and the 50% line, one panel per question

Every trial is Ours vs. one baseline (two-alternative forced choice). Unit of analysis = participant: 95% CIs come
from a bootstrap over participants (10k resamples); a participant who fails an attention check (reversed real clip
picked over the forward one on the motion question) is excluded unless --keep_failed. Ours is significantly better
(worse) when the CI lies above (below) 50%.
"""

import argparse
import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import server  # noqa: E402  (stdlib only; reused for replay + rankings so the numbers match the admin page)

QNAMES = {"q1": "Motion (follows the pokes)", "q2": "Realism"}
ORDER = ["vanilla", "b1", "h3"]  # display order of the baselines
INK, MUTED, ACCENT = "#16181d", "#5d6470", "#1b64be"


def figure(E, labels, bases, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0})
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 1.9), sharex=True)
    for ax, q in zip(axes, server.QUESTIONS):
        ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for row, b in enumerate(bases):
            e = E[q][b]
            if not e:
                continue
            ax.plot([e["lo"], e["hi"]], [row, row], color=ACCENT, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(e["v"], row, "o", ms=6, color=ACCENT, mec="white", mew=1.2, zorder=3)
            # value column right of the plot, so it never collides with a dot near 100%
            ax.text(1.03, row, f"{100 * e['v']:.0f}%", va="center", ha="left", fontsize=7, color=INK,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(bases)), [labels[b] for b in bases])
        ax.invert_yaxis()
        ax.set_ylim(len(bases) - 0.4, -0.6)
        ax.set_xlim(0, 1)
        ax.tick_params(axis="both", length=0, pad=3, labelcolor=INK)
        ax.set_title(QNAMES[q], fontsize=8, loc="left", pad=2, color=INK)
    axes[-1].set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"], color=MUTED)
    fig.text(0.985, 0.975, "Ours' win rate vs. each baseline (95% CI)", ha="right", va="top", fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.27, right=0.88, top=0.86, bottom=0.11, hspace=0.45)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(HERE, "data/responses.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/userstudy"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "report/fig/userstudy.pdf"))
    ap.add_argument("--keep_failed", action="store_true", help="keep participants who failed an attention check")
    ap.add_argument("--iters", type=int, default=10000)
    a = ap.parse_args()

    server.CFG["log"] = a.log
    man = server.manifest()
    server.replay()
    s = server.summary(man, exclude_failed=not a.keep_failed, iters=a.iters)
    if not s.get("est"):
        sys.exit("no answers yet")
    bases = [b for b in ORDER if b in s["bases"]] + [b for b in s["bases"] if b not in ORDER]
    labels = {"vanilla": "Vanilla Wan2.2", "b1": "B1", "h3": "MiniMax-H3"}
    labels = {b: labels.get(b, man["labels"].get(b, b)) for b in bases}

    os.makedirs(a.out, exist_ok=True)
    E = s["est"]
    res = {k: s[k] for k in ("n_people", "n_answers", "n_clips", "n_pairs", "n_pairs_total", "catch",
                             "exclude_failed")}
    res.update(est=E, bases=bases, labels=labels)
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    def wr(e, tex=False):
        if not e:
            return "--"
        p = "\\%" if tex else "%"
        return f"{100 * e['v']:.0f}{p} [{100 * e['lo']:.0f}, {100 * e['hi']:.0f}]"

    rows = [f"{labels[b]:<16s} & " + " & ".join(wr(E[q][b], True) for q in server.QUESTIONS) + " \\\\"
            for b in bases]
    open(os.path.join(a.out, "table.tex"), "w").write(
        "% Ours vs. & Motion: Ours' win rate [95% CI] & Realism: Ours' win rate [95% CI]\n" + "\n".join(rows) + "\n")

    md = [f"# User study ({s['n_people']} participants, {s['n_answers']} comparisons, "
          f"{s['n_pairs']}/{s['n_pairs_total']} clip x baseline pairs; attention checks passed: "
          f"{s['catch']['passed']}/{s['catch']['checked']}{', failed excluded' if not a.keep_failed else ''})", "",
          "Ours' win rate (share of comparisons where Ours was picked), 95% CI from a bootstrap over participants.", "",
          "| Ours vs. | " + " | ".join(QNAMES[q] for q in server.QUESTIONS) + " |", "|---|---|---|"]
    for b in bases:
        cells = []
        for q in server.QUESTIONS:
            e = E[q][b]
            cells.append(f"{wr(e)} ({e['wins']}/{e['n']})" + (" *" if e and (e["lo"] > 0.5 or e["hi"] < 0.5) else "")
                         if e else "--")
        md.append(f"| {labels[b]} | " + " | ".join(cells) + " |")
    md += ["", "`*` = 95% CI excludes 50%.", ""]
    for q in server.QUESTIONS:
        md.append(f"Report sentence ({QNAMES[q]}): Ours is preferred over " + ", ".join(
            f"{labels[b]} in {wr(E[q][b], True)}" for b in bases if E[q][b]) + " of the comparisons.")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")

    figure(E, labels, bases, a.fig)
    print("\n".join(md))
    print(f"\nwrote {a.out}/summary.json, summary.md, table.tex and {a.fig}")


if __name__ == "__main__":
    main()
