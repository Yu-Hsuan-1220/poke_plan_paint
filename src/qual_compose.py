"""Side-by-side qualitative comparison for the picked videos (src/qual_select.py).

Per pick, in outputs/qual/<id>/ (on /project2):
    input_arrows.png                 first frame with the numbered poke arrows (the same image every method got)
    vanilla.mp4 b0.mp4 b1.mp4 zfeat.mp4 h3.mp4 ours.mp4
                                     copies of each method's video (65 frames), for building other layouts
    compare.mp4                      2x4 grid with a label above every cell:
                                       input + pokes | Vanilla Wan2.2 | B0 | B1
                                       zfeat | MiniMax-H3 | Ours | prompt used by Ours + image credit
Same render seed per row (the pick's k; for Pexels k0), zfeat uses the same ZipMo plan as Ours. Every method gets
the fixed prompt except Ours (caption model + its caption); MiniMax-H3 gets the fixed prompt plus a description of
the arrow image. A method whose video does not exist yet is drawn as a gray "pending" cell, so this can be rerun.

    python src/qual_compose.py [--ids <id> ...]
"""
import argparse
import json
import os
import shutil
import textwrap

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from common import H, ROOT, W, save_video_checked
from h3_ref import draw_arrows
from qual_select import selected

OUT = "outputs/qual"
LABEL_H = 40
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
METHODS = [("vanilla", "Vanilla Wan2.2"), ("b0", "B0: fine-tune, no motion"), ("b1", "B1: straight-line poke"),
           ("zfeat", "zfeat: ZipMo features"), ("h3", "MiniMax-H3 (arrow image)"), ("ours", "Ours")]


def paths(s):
    """-> {method: video path} for one pick."""
    i = s["id"]
    if s["kind"] == "custom":
        k = s["k"]
        return {"vanilla": f"outputs/custom/vanilla/{i}/k{k}/video.mp4", "b0": f"outputs/custom/b0/{i}/k{k}/video.mp4",
                "b1": f"outputs/custom/b1/{i}/k{k}/video.mp4", "zfeat": f"outputs/custom/zfeat/{i}/k{k}/video.mp4",
                "h3": f"outputs/custom/h3/{i}/k0/video.mp4", "ours": os.path.join("outputs", s["video"])}
    n = s["n"]
    return {"vanilla": f"outputs/bench/vanilla/none/all/{i}/k0/video.mp4",
            "b0": f"outputs/bench/b0/none/all/{i}/k0/video.mp4", "b1": f"outputs/bench/b1/line/p{n}/{i}/k0/video.mp4",
            "zfeat": f"outputs/bench/zfeat/planner/p{n}/{i}/k0/video.mp4",
            "h3": f"outputs/bench/h3_ref/ref/p{n}/{i}/k0/video.mp4", "ours": os.path.join("outputs", s["video"])}


def read(path):
    cap = cv2.VideoCapture(path)
    fps, fr = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f[..., ::-1], (W, H), interpolation=cv2.INTER_AREA) if f.shape[:2] != (H, W) else f[..., ::-1])
    return np.stack(fr), fps


def label(text, w=W, h=LABEL_H, bold=True):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT_B if bold else FONT, 22)
    tw = d.textlength(text, font=f)
    d.text(((w - tw) / 2, (h - 26) / 2), text, fill=(20, 20, 20), font=f)
    return np.asarray(im)


def text_panel(lines):
    """[(text, size, bold)] -> [H,W,3] white panel with wrapped text."""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d, y = ImageDraw.Draw(im), 14
    for text, size, bold in lines:
        f = ImageFont.truetype(FONT_B if bold else FONT, size)
        for ln in textwrap.wrap(text, width=int(W / (size * 0.55))) or [""]:
            if y + size > H - 6:
                break
            d.text((16, y), ln, fill=(20, 20, 20) if bold else (60, 60, 60), font=f)
            y += int(size * 1.3)
        y += 8
    return np.asarray(im)


def info(s):
    """-> first frame [H,W,3], pokes [n,4], prompt of Ours, credit line."""
    if s["kind"] == "custom":
        d = os.path.join("outputs/custom/cap", s["id"])
        m = json.load(open(os.path.join(d, "meta.json")))
        first = cv2.imread(os.path.join(d, "input.png"))[..., ::-1].copy()
        c = m["credit"]
        import re
        author = re.sub(r"<[^>]*>", "", c.get("author") or "").strip()
        credit = f"Image: \"{c.get('title') or 'Wikimedia Commons'}\"" + (f" by {author}" if author else "") + \
                 (f", {c['license']}" if c.get("license") else "") + " (Wikimedia Commons)"
        return first, torch.tensor(m["pokes"]), m["caption"], credit
    c = torch.load(f"data/bench_pexels/{s['id']}.pt", map_location="cpu")
    g = c["gt_crop"][:s["n"]]
    cap = {}
    for line in open("data/captions/pexels_action.jsonl"):
        r = json.loads(line)
        cap[r["id"]] = r["caption"]
    return c["first_frame"].numpy(), torch.cat([g[:, 0], g[:, -1]], -1), cap.get(s["id"], ""), "Video: Pexels (ZipMo benchmark)"


def compose(s):
    od = os.path.join(OUT, s["id"])
    os.makedirs(od, exist_ok=True)
    first, pokes, prompt, credit = info(s)
    arrows = draw_arrows(first, pokes, 1.0)
    cv2.imwrite(os.path.join(od, "input_arrows.png"), arrows[..., ::-1])
    vids, fps, missing = {}, None, []
    for m, p in paths(s).items():
        if os.path.exists(p):
            vids[m], f = read(p)
            shutil.copyfile(p, os.path.join(od, f"{m}.mp4"))
            if m == "ours":
                fps = f
        else:
            missing.append(m)
    T = len(vids["ours"])
    gray = np.full((H, W, 3), 128, np.uint8)
    cv2.putText(gray, "pending", (W // 2 - 70, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 230), 2, cv2.LINE_AA)
    n = len(pokes)
    panel = text_panel([("Prompt given to Ours:", 20, True), (prompt or "", 19, False),
                        ("Other methods: the fixed prompt (MiniMax-H3: + a description of the arrow image).", 16, False),
                        (credit, 15, False)])
    labels = {m: label(t) for m, t in METHODS}
    lab_in, lab_txt = label(f"Input + {n} poke{'s' if n > 1 else ''}"), label("")

    def cell(m, t):
        v = vids.get(m)
        return gray if v is None else v[min(t, len(v) - 1)]
    frames = []
    for t in range(T):
        top = [np.vstack([lab_in, arrows])] + [np.vstack([labels[m], cell(m, t)]) for m in ("vanilla", "b0", "b1")]
        bot = [np.vstack([labels[m], cell(m, t)]) for m in ("zfeat", "h3", "ours")] + [np.vstack([lab_txt, panel])]
        frames.append(np.vstack([np.hstack(top), np.hstack(bot)]))
    save_video_checked(os.path.join(od, "compare.mp4"), np.stack(frames), fps=round(fps))
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+")
    args = ap.parse_args()
    os.chdir(ROOT)
    if not os.path.exists(OUT):
        os.makedirs("/project2/YuHsuanLee/poke_to_video_out/qual", exist_ok=True)
        os.symlink("/project2/YuHsuanLee/poke_to_video_out/qual", OUT)
    for s in selected():
        if args.ids and s["id"] not in args.ids:
            continue
        miss = compose(s)
        print(f"{s['kind']:7s} {s['id']}" + (f"  pending: {' '.join(miss)}" if miss else "  complete"), flush=True)


if __name__ == "__main__":
    main()
