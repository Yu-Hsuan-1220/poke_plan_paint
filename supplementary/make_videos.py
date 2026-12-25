"""Side-by-side comparison videos for the supplementary material.

For each of the 22 project-page examples (the user-study clips) this writes videos/<NN>_<title>.mp4: a 2x2 grid
(Ours | Vanilla Wan2.2 / B1 | MiniMax-H3) with the pokes drawn on every frame in the project-page style
(green ring = start point, red ring = target, white line, numbers when there are several pokes), and a header with
the example's title, number of pokes and action prompt. Inputs: userstudy/data/manifest.json (videos, pokes) and
project_page/data.js (title, prompt, credit).

    python supplementary/make_videos.py [--crf 27]
"""

import argparse
import json
import os
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 576, 320
HEAD, LAB = 56, 30          # header and per-tile label heights (px)
GAP = 4
ORDER = [("ours", "Ours"), ("vanilla", "Vanilla Wan2.2"), ("b1", "B1: straight-line pokes"),
         ("h3", "MiniMax-H3 (zero-shot)")]
RING_R, START, END = 11, (34, 197, 94), (239, 68, 68)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
BG, FG, MUTED, ACCENT = (250, 250, 250), (31, 41, 51), (95, 107, 122), (228, 105, 74)


def font(w, s):
    return ImageFont.truetype(FONT.format(w), s)


def page_examples():
    s = open(os.path.join(ROOT, "project_page/data.js")).read()
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    return {e["id"]: e for e in d["examples"]}


def poke_layer(pokes, scale=2):
    """RGBA overlay (W x H) with the pokes, drawn at 2x and downsampled for anti-aliasing."""
    im = Image.new("RGBA", (W * scale, H * scale), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    r = RING_R * scale
    many = len(pokes) > 1
    f = font("Bold", 15 * scale)
    for k, (y0, x0, y1, x1) in enumerate(pokes):
        sx, sy = (x0 + 1) / 2 * (W - 1) * scale, (y0 + 1) / 2 * (H - 1) * scale
        ex, ey = (x1 + 1) / 2 * (W - 1) * scale, (y1 + 1) / 2 * (H - 1) * scale
        d = np.hypot(ex - sx, ey - sy)
        if d > 2 * r + 2 * scale:
            ux, uy = (ex - sx) / d, (ey - sy) / d
            seg = [(sx + ux * r, sy + uy * r), (ex - ux * r, ey - uy * r)]
            dr.line(seg, fill=(0, 0, 0, 140), width=6 * scale)
            dr.line(seg, fill=(255, 255, 255, 255), width=int(2.5 * scale))
        for x, y, c in ((sx, sy, START), (ex, ey, END)):
            box = [x - r, y - r, x + r, y + r]
            dr.ellipse([box[0] - 1.5 * scale, box[1] - 1.5 * scale, box[2] + 1.5 * scale, box[3] + 1.5 * scale],
                       outline=(0, 0, 0, 140), width=6 * scale)
            dr.ellipse(box, outline=c + (255,), width=3 * scale)
        if many:
            dr.text((sx + r + 3 * scale, sy - r - 1 * scale), str(k + 1), font=f, fill=(255, 255, 255, 255),
                    stroke_width=3 * scale // 2 * 2, stroke_fill=(0, 0, 0, 255), anchor="ls")
    return im.resize((W, H), Image.LANCZOS)


def chrome(title, n, prompt):
    """Static canvas: header + tile labels; tiles left blank (filled per frame)."""
    cw, ch = 2 * W + GAP, HEAD + 2 * (LAB + H) + GAP
    im = Image.new("RGB", (cw, ch), BG)
    dr = ImageDraw.Draw(im)
    dr.text((10, 8), f"{title}  \u00b7  {n} poke{'s' if n > 1 else ''}", font=font("SemiBold", 20), fill=FG)
    p = f"\u201c{prompt}\u201d"
    f = font("Italic", 14)
    while dr.textlength(p, font=f) > cw - 20:
        p = p[:-2].rstrip() + "\u2026\u201d"
    dr.text((10, 34), p, font=f, fill=MUTED)
    boxes = []
    for i, (key, label) in enumerate(ORDER):
        cx, cy = (i % 2) * (W + GAP), HEAD + (i // 2) * (LAB + H + GAP)
        dr.text((cx + 8, cy + 6), label, font=font("Bold" if key == "ours" else "Medium", 16),
                fill=ACCENT if key == "ours" else FG)
        boxes.append((cx, cy + LAB))
    return np.array(im), boxes


def read(path):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return fr


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "supplementary/build/videos"))
    ap.add_argument("--crf", type=int, default=27)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(ROOT, "userstudy/data/manifest.json")))
    pages = page_examples()
    site = os.path.join(ROOT, "userstudy/site")
    rows = []
    clips = sorted(man["full_clips"], key=lambda c: (pages[c]["src"] != "photo", pages[c]["title"]))
    for idx, cid in enumerate(clips, 1):
        c, pg = man["clips"][cid], pages[cid]
        base, boxes = chrome(pg["title"], c["n"], pg["caption"])
        lay = poke_layer(c["pokes"])
        alpha = np.array(lay)[..., 3:4].astype(np.float32) / 255
        rgb = np.array(lay)[..., :3].astype(np.float32)
        vids = [read(os.path.join(site, c["videos"][k])) for k, _ in ORDER]
        T = min(len(v) for v in vids)
        name = f"{idx:02d}_{slug(pg['title'])}.mp4"
        hh, ww = base.shape[:2]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ww}x{hh}",
               "-r", str(c["fps"]), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(args.out, name)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for t in range(T):
            fr = base.copy()
            for (x, y), v in zip(boxes, vids):
                tile = v[t].astype(np.float32)
                fr[y:y + H, x:x + W] = (tile * (1 - alpha) + rgb * alpha).astype(np.uint8)
            p.stdin.write(fr.tobytes())
        p.stdin.close()
        p.wait()
        assert p.returncode == 0, name
        rows.append(dict(file=name, id=cid, title=pg["title"], n=c["n"], prompt=pg["caption"],
                         source=pg["src"], credit=pg.get("credit")))
        print(name, T, "frames", f"{os.path.getsize(os.path.join(args.out, name)) / 1e6:.2f} MB", flush=True)
    json.dump(rows, open(os.path.join(args.out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
