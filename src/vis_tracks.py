"""Side-by-side diagnostic video: the ZipMo plan vs what Wan2.2 actually generated, frame by frame.

    left   "ZipMo plan": the first frame with the dense ZipMo tracks the model was conditioned on, drawn up to
           the current frame (cyan trail + dot, every 4th grid cell; gray dot = static), the poke arrow(s) in
           white (start -> requested end) and the ZipMo track of each poked point in magenta.
    right  "Wan2.2 output": the generated frame with the same tracks overlaid, the planned position of each
           poked point (magenta ring) and, once bench_pexels.py eval has run (tracked.pt), where CoTracker
           finds that point in the generated video (green trail + dot).
A bad left panel = ZipMo planned a bad motion; a good left panel but a right panel that does not follow it
= Wan did not follow the condition.

    python src/vis_tracks.py outputs/bench/main/planner outputs/bench/main/oracle   # -> */k*/video_tracks.mp4
bench_pexels.py render also writes video_tracks.mp4 next to every new video (without the CoTracker dots).
"""

import argparse
import glob
import os

import cv2
import numpy as np
import torch

from common import LAT_H, LAT_W, ROOT, orig_to_crop, save_video

MAGENTA, GREEN, WHITE, GRAY, CYAN = (255, 60, 220), (60, 255, 90), (255, 255, 255), (170, 170, 170), (90, 210, 255)


def to_px(yx, h, w):
    """normalized yx [..., 2] (crop coords) -> pixel xy float [..., 2]."""
    yx = yx.float().cpu().numpy() if isinstance(yx, torch.Tensor) else yx
    return ((yx + 1) / 2 * np.array([h - 1, w - 1]))[..., ::-1]


def static_mask(px, static_px=3.0):
    """px [N,T,2] -> [N] True where the track ends within static_px pixels of its start."""
    return np.linalg.norm(px[:, -1] - px[:, 0], axis=-1) < static_px


def draw_trails(img, px, t, colors, static, thick=1, dot=2):
    for n in range(px.shape[0]):
        p = px[n, :t + 1].round().astype(np.int32)
        c = colors
        if static[n]:
            cv2.circle(img, tuple(p[-1]), 1, GRAY, -1, cv2.LINE_AA)
            continue
        if len(p) > 1:
            cv2.polylines(img, [p], False, c, thick, cv2.LINE_AA)
        cv2.circle(img, tuple(p[-1]), dot, c, -1, cv2.LINE_AA)


def label(img, text):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (4, 4), (12 + tw, 12 + th), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 8 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def track_video(frames, dense, pokes=None, plan_pts=None, actual_pts=None, every=4):
    """frames [F,H,W,3] uint8 (generated, crop); dense [h*w,T,2] ZipMo tracks at the 40x72 cell centers (crop
    coords); pokes [P,5] (y0,x0,y1,x1,1) crop coords; plan_pts [P,T,2] ZipMo tracks of the poked points;
    actual_pts [P,F,2] CoTracker tracks of the poked points in the generated video. -> [F,H,2W,3] uint8."""
    frames = frames.numpy() if isinstance(frames, torch.Tensor) else np.asarray(frames)
    F, H, W, _ = frames.shape
    d = dense.view(LAT_H, LAT_W, -1, 2)[every // 2::every, every // 2::every].reshape(-1, dense.shape[1], 2)
    dpx = to_px(d, H, W)
    T = dpx.shape[1]
    static = static_mask(dpx)
    ppx = to_px(plan_pts, H, W) if plan_pts is not None else None
    apx = to_px(actual_pts, H, W) if actual_pts is not None else None
    base = (frames[0].astype(np.float32) * 0.6).astype(np.uint8)
    out = []
    for f in range(F):
        t = min(f, T - 1)  # video frame j = track step j (65 frames, 64 steps)
        left, right = base.copy(), frames[f].copy()
        draw_trails(left, dpx, t, CYAN, static)
        ov = right.copy()
        draw_trails(ov, dpx, t, CYAN, static)
        right = cv2.addWeighted(ov, 0.55, right, 0.45, 0)
        if pokes is not None:
            for p in to_px(pokes[:, :4].reshape(-1, 2, 2), H, W).round().astype(int):
                cv2.arrowedLine(left, tuple(p[0]), tuple(p[1]), WHITE, 2, cv2.LINE_AA, tipLength=0.15)
        if ppx is not None:
            draw_trails(left, ppx, t, MAGENTA, np.zeros(len(ppx), bool), thick=2, dot=4)
            for p in ppx[:, t].round().astype(int):
                cv2.circle(right, tuple(p), 6, MAGENTA, 2, cv2.LINE_AA)
        if apx is not None:
            draw_trails(right, apx, min(f, apx.shape[1] - 1), GREEN, np.zeros(len(apx), bool), thick=2, dot=4)
        label(left, "ZipMo plan")
        label(right, "Wan2.2 output" + ("  (green = CoTracker)" if apx is not None else ""))
        out.append(np.concatenate([left, right], 1))
    return np.stack(out)


def main():
    import imageio.v3 as iio

    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="render dirs, e.g. outputs/bench/main/planner (searched recursively)")
    ap.add_argument("--every", type=int, default=4, help="draw every n-th track of the 40x72 grid")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    vids = sorted(v for d in args.dirs for v in glob.glob(os.path.join(d, "**", "k*", "video.mp4"), recursive=True))
    for i, v in enumerate(vids):
        kd = os.path.dirname(v)
        dst = os.path.join(kd, "video_tracks.mp4")
        if os.path.exists(dst) and not args.force:
            continue
        cond = torch.load(os.path.join(kd, "cond.pt"), map_location="cpu", weights_only=False)
        if cond.get("tracks") is None:
            continue
        clip_dir, k = os.path.dirname(kd), int(os.path.basename(kd)[1:])
        c = torch.load(cond["args"]["clip"], map_location="cpu")
        tag = os.path.basename(os.path.dirname(clip_dir))  # p1 / p4 / all
        n = int(tag[1:]) if tag.startswith("p") else 0
        plan = actual = None
        ex, tk = os.path.join(clip_dir, "extra.pt"), os.path.join(clip_dir, "tracked.pt")
        if n and os.path.exists(ex):
            plan = orig_to_crop(torch.load(ex, weights_only=True)["zipmo_tracks"][k, :n], c["box"], c["hw"])
        if n and os.path.exists(tk):
            actual = orig_to_crop(torch.load(tk, weights_only=True)[k, :n], c["box"], c["hw"])
        frames = iio.imread(v)
        save_video(dst, track_video(frames, cond["tracks"], cond["pokes"] if n else None, plan, actual,
                                    args.every), fps=round(c["fps"]))
        print(f"[{i + 1}/{len(vids)}] {dst}", flush=True)


if __name__ == "__main__":
    main()
