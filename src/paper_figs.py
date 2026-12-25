"""Static multi-frame figures for the final report (report/fig/qual/).

For every example: input.jpg (first frame with the pokes: green start ring, red end ring, white line) and one strip
per method, <method>.jpg = 4 frames at 1/4, 1/2, 3/4 and the end of the video, side by side. The last frame also
gets the red end rings, so one can see whether the poked points arrived. Examples and pokes come from the project
page's data.js (same picks, same K), videos from the original renders (not the page's re-encodes).

    python src/paper_figs.py --out report/fig/qual
"""

import argparse
import json
import os

import cv2
import numpy as np

W, H = 480, 267  # per frame
GAP = 4


def load_page():
    s = open("project_page/data.js").read()
    return json.loads(s[s.index("{"):s.rstrip().rstrip(";").rindex("}") + 1])


def sources(e):
    i, k, n = e["id"], e["k"], e["n"]
    if e["src"] == "photo":
        d = f"outputs/custom/cap/{i}"
        return f"{d}/input.png", {"ours": f"{d}/k{k}/video.mp4", "vanilla": f"outputs/custom/vanilla/{i}/k{k}/video.mp4",
                                  "b1": f"outputs/custom/b1/{i}/k{k}/video.mp4",
                                  "h3": f"outputs/custom/h3_rings/{i}/k0/video.mp4"}
    return None, {"ours": f"outputs/bench/cap_text/planner/p{n}/{i}/k0/video.mp4",
                  "vanilla": f"outputs/bench/vanilla/none/all/{i}/k0/video.mp4",
                  "b1": f"outputs/bench/b1/line/p{n}/{i}/k0/video.mp4",
                  "h3": f"outputs/bench/h3_rings/ref/p{n}/{i}/k0/video.mp4"}


def frames(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def rings(img, pokes, start=True, end=True, line=True, alpha=1.0):
    h, w = img.shape[:2]
    r, t = max(5, w // 55), max(2, w // 220)
    ov = img.copy()
    for x0, y0, x1, y1 in pokes:
        a, b = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
        if line:
            cv2.line(ov, a, b, (255, 255, 255), t + 1, cv2.LINE_AA)
        if start:
            cv2.circle(ov, a, r, (94, 197, 34), t + 1, cv2.LINE_AA)
        if end:
            cv2.circle(ov, b, r, (68, 68, 239), t + 1, cv2.LINE_AA)
    return cv2.addWeighted(ov, alpha, img, 1 - alpha, 0)


def strip(fr, pokes):
    n = len(fr)
    picks = [round(f * (n - 1)) for f in (0.25, 0.5, 0.75, 1.0)]
    tiles = []
    for j, p in enumerate(picks):
        t = cv2.resize(fr[p], (W, H), interpolation=cv2.INTER_AREA)
        if j == 3:
            t = rings(t, pokes, start=False, line=False, alpha=0.85)
        tiles.append(t)
        if j < 3:
            tiles.append(np.full((H, GAP, 3), 255, np.uint8))
    return np.concatenate(tiles, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/fig/qual")
    ap.add_argument("--ids", nargs="+", default=None)
    a = ap.parse_args()
    page = load_page()
    exs = {e["id"]: e for e in page["examples"]}
    ids = a.ids or list(exs)
    for i in ids:
        e = exs[i]
        img_path, src = sources(e)
        d = os.path.join(a.out, i.split("_")[0] if not i.startswith("good_") else i[:9])
        os.makedirs(d, exist_ok=True)
        if img_path:
            first = cv2.imread(img_path)
        else:
            first = frames(src["ours"])[0]
        first = cv2.resize(first, (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{d}/input.jpg", rings(first, e["pokes"]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        made = []
        for m, p in src.items():
            if not os.path.exists(p):
                continue
            fr = frames(p)
            cv2.imwrite(f"{d}/{m}.jpg", strip(fr, e["pokes"]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            made.append(f"{m}({len(fr)})")
        print(i, e["title"], " ".join(made), flush=True)


if __name__ == "__main__":
    main()
