"""Baselines Vanilla Wan2.2 (no fine-tune), B0 (fine-tune, no motion) and B1 (raw poke as straight-line tracks) on the picked annotated poke sets
(src/qual_select.py), for the side-by-side qualitative figure. Same protocol as the Pexels bench: the fixed prompt
(the fine-tuned ones were trained with it), 30 steps, the same CFG. The render seed is the picked caption-model video's k, so
every method starts from the same noise. Inputs come from the caption-model render dir (input.png + meta.json).

    CUDA_VISIBLE_DEVICES=<gpu> python src/render_baselines_custom.py --method b1
-> outputs/custom/<vanilla|b0|b1>/<image>_<set>/k<k>/video.mp4 (+ cond.pt)
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

from common import LAT_H, LAT_W, ROOT, grid_queries, save_video_checked
from h3_ref import claim, clean_stale_claims
from qual_select import selected

CKPT = {"vanilla": [],
        "b0": ["outputs/train/openvid_b0_high/ckpt_last.pt", "outputs/train/openvid_b0_low/ckpt_last.pt"],
        "b1": ["outputs/train/openvid_b1_high/ckpt_last.pt", "outputs/train/openvid_b1_low/ckpt_last.pt"]}
SRC = "outputs/custom/cap"
FPS = 16  # = render_custom.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["vanilla", "b0", "b1"], required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--motion_cfg", type=float, default=3.0)
    ap.add_argument("--text_cfg", type=float, default=3.5)
    args = ap.parse_args()
    os.chdir(ROOT)
    from motion_cond import line_tracks

    out = os.path.join("outputs/custom", args.method)
    os.makedirs(out, exist_ok=True)
    clean_stale_claims(out)
    G, q = None, grid_queries(LAT_H, LAT_W)
    for s in [x for x in selected() if x["kind"] == "custom"]:
        kd = os.path.join(out, s["id"], f"k{s['k']}")
        if os.path.exists(os.path.join(kd, "video.mp4")):
            continue
        os.makedirs(kd, exist_ok=True)
        if not claim(kd):
            continue
        if G is None:
            from infer import Generator
            G = Generator(CKPT[args.method])
        m = json.load(open(os.path.join(SRC, s["id"], "meta.json")))
        first = cv2.imread(os.path.join(SRC, s["id"], "input.png"))[..., ::-1].copy()
        pokes = torch.tensor([p + [1.0] for p in m["pokes"]])
        tracks = line_tracks(pokes, q) if args.method == "b1" else None
        frames = np.asarray(G.generate(torch.from_numpy(first), tracks, args.steps, args.shift, args.motion_cfg,
                                       args.text_cfg, seed=s["k"]))
        torch.save({"pokes": pokes, "tracks": None if tracks is None else tracks.half(),
                    "args": {**vars(args), "id": s["id"], "k": s["k"]}}, os.path.join(kd, "cond.pt"))
        save_video_checked(os.path.join(kd, "video.mp4"), frames, fps=FPS)
        os.remove(os.path.join(kd, ".claim"))
        print(f"{args.method} {s['id']} k{s['k']} n={len(pokes)}", flush=True)


if __name__ == "__main__":
    main()
