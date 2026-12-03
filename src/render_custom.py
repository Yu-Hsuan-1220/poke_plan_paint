"""Qualitative results: the main method (ZipMo planner -> Wan2.2-I2V-A14B + motion LoRA) on our hand-annotated pokes.

Reads the annotation site's event log (annotate/data/annotations.jsonl: annot / delete / skip / unskip events),
takes every live poke set on a non-skipped image, and renders K videos per set (K ZipMo plans, render seed k; plans
k0-k2 come from one batch of 3 with seed 43 like the benchmark, k3+ from a batch with seed 44, so raising --K later
only adds videos and k0-k2 always match the main method's). No metrics. Per set, in <out>/<image>_<set id>/:
    input.png / input_arrows.png   the 576x320 first frame, without / with the poke arrows (for slides)
    meta.json                      image credit (must be shown with the image), annotator, Chinese motion note
    k*/video.mp4                   the generated video
    k*/video_zipmo.mp4             the same video with the ZipMo plan drawn on it (dense tracks in cyan, the poked
                                   points' planned tracks in magenta, poke arrows in white)
Several workers on different GPUs can share one --out (claim files, see h3_ref.py).

    CUDA_VISIBLE_DEVICES=<gpu> python src/render_custom.py --out outputs/custom/main --K 3
Caption-conditioned model: the annotators' notes as English action captions (src/caption_custom.py, embedded by
src/embed_captions.py), keyed by <image>_<set id>:
    python src/render_custom.py --ckpt <cap high> <cap low> --captions data/captions/custom_action_embeds.pt \
        --out outputs/custom/cap
Only the qualitative picks (src/qual_select.py): --picked renders just each picked set's picked k (e.g. the fixed-
prompt main method or zfeat next to the caption model's pick, same ZipMo plan and render seed):
    python src/render_custom.py --picked --K 5 --out outputs/custom/main
    python src/render_custom.py --picked --K 5 --ckpt <zfeat high> <zfeat low> --out outputs/custom/zfeat
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch

from common import H, LAT_H, LAT_W, ROOT, T_STEPS, W, decode_queries, grid_queries, save_video_checked
from h3_ref import claim, clean_stale_claims, draw_arrows

ANN = "annotate"
MAIN_CKPT = ["outputs/train/openvid_hybrid_high/ckpt_last.pt", "outputs/train/openvid_hybrid_low/ckpt_last.pt"]
SEED = 43
FPS = 16  # 65 frames ~ the 4 s the annotators were asked to imagine


def live_sets():
    """Replay the event log like annotate/server.py -> [annot event] on non-skipped images, oldest first."""
    annots, skips = {}, set()
    for line in open(os.path.join(ANN, "data", "annotations.jsonl")):
        e = json.loads(line)
        if e["type"] == "annot":
            annots[e["id"]] = e
        elif e["type"] == "delete":
            annots.pop(e["id"], None)
        elif e["type"] == "skip":
            skips.add(e["image"])
        elif e["type"] == "unskip":
            skips.discard(e["image"])
    return sorted((a for a in annots.values() if a["image"] not in skips), key=lambda a: a["t"])


def first_frame(im):
    img = cv2.imread(os.path.join(ANN, "site", im["file"]))[..., ::-1]  # stored 1152x640 (2x the model frame)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def save_checked(path, frames):
    save_video_checked(path, frames, fps=FPS)


def zipmo_overlay(frames, dense, plan, pokes, every=4):
    """frames [F,H,W,3] uint8; dense [h*w,T,2] / plan [n,T,2] ZipMo tracks, pokes [n,5] (crop coords)
    -> [F,H,W,3]: tracks drawn up to the current frame over the generated video."""
    from vis_tracks import CYAN, MAGENTA, WHITE, draw_trails, static_mask, to_px

    F, h, w, _ = frames.shape
    d = dense.view(LAT_H, LAT_W, -1, 2)[every // 2::every, every // 2::every].reshape(-1, dense.shape[1], 2)
    dpx, ppx = to_px(d, h, w), to_px(plan, h, w)
    static = static_mask(dpx)
    arrows = to_px(pokes[:, :4].reshape(-1, 2, 2), h, w).round().astype(int)
    out = []
    for f in range(F):
        t = min(f, dpx.shape[1] - 1)
        img = frames[f].copy()
        ov = img.copy()
        draw_trails(ov, dpx, t, CYAN, static)
        for a in arrows:
            cv2.arrowedLine(ov, tuple(a[0]), tuple(a[1]), WHITE, 2, cv2.LINE_AA, tipLength=0.15)
        img = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
        draw_trails(img, ppx, t, MAGENTA, np.zeros(len(ppx), bool), thick=2, dot=4)
        out.append(img)
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=MAIN_CKPT)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--motion_cfg", type=float, default=3.0)
    ap.add_argument("--text_cfg", type=float, default=3.5)
    ap.add_argument("--out", default="outputs/custom/main")
    ap.add_argument("--inputs_only", action="store_true", help="only write input / arrow images + meta")
    ap.add_argument("--captions", default=None, help="caption embeddings keyed by <image>_<set id>")
    ap.add_argument("--picked", action="store_true", help="only the picked sets, only their picked k")
    args = ap.parse_args()
    os.chdir(ROOT)
    images = {im["id"]: im for im in json.load(open(os.path.join(ANN, "data", "images.json")))}
    sets = live_sets()
    want = None  # {<image>_<set>: [k]} or None = every set, k0..K-1
    if args.picked:
        from qual_select import selected
        want = {x["id"]: [x["k"]] for x in selected() if x["kind"] == "custom"}
        sets = [s for s in sets if f"{s['image']}_{s['id']}" in want]
    cap = torch.load(args.captions) if args.captions else None
    print(f"{len(sets)} poke sets on {len({s['image'] for s in sets})} images", flush=True)
    os.makedirs(args.out, exist_ok=True)
    clean_stale_claims(args.out)

    G = planner = None
    for s in sets:
        im = images[s["image"]]
        od = os.path.join(args.out, f"{s['image']}_{s['id']}")
        ks = want[os.path.basename(od)] if want else list(range(args.K))
        last = os.path.join(od, f"k{max(ks)}", "video.mp4")
        if os.path.exists(last):
            continue
        os.makedirs(od, exist_ok=True)
        first = first_frame(im)
        pokes = torch.tensor([p + [1.0] for p in s["pokes"]])  # [n,5] y0,x0,y1,x1,1 (crop coords = this frame)
        arrows = draw_arrows(first, pokes[:, :4], 1.0)
        cv2.imwrite(os.path.join(od, "input.png"), first[..., ::-1])
        cv2.imwrite(os.path.join(od, "input_arrows.png"), arrows[..., ::-1])
        credit = {k: im.get(k) for k in ("title", "author", "license", "license_url", "source")}
        json.dump({"image": s["image"], "set": s["id"], "n": s["n"], "pokes": s["pokes"], "annotator": s["annotator"],
                   "prompt_zh": s.get("prompt", ""), "credit": credit,
                   "caption": cap["captions"][os.path.basename(od)] if cap else None}, open(os.path.join(od, "meta.json"), "w"),
                  ensure_ascii=False, indent=1)
        if args.inputs_only:
            continue
        if not claim(od):
            continue  # another worker has it
        if all(os.path.exists(os.path.join(od, f"k{k}", "video.mp4")) for k in ks):
            os.remove(os.path.join(od, ".claim"))
            continue
        if G is None:
            from infer import Generator
            G = Generator(args.ckpt)
            planner = G.load_planner()
            q = grid_queries(LAT_H, LAT_W)
            print(f"models ready on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
        dev = G.dev
        sf = (torch.from_numpy(first.copy()).float() / 127.5 - 1)[None].to(dev).bfloat16()
        # ZipMo plans: k < 3 from one batch of 3 with seed 43 (bit-identical to the main method's K=3 renders, so
        # k0-k2 compare 1:1 with outputs/custom/main), k >= 3 from a separate batch with seed 44
        chunks = [(0, min(args.K, 3), SEED)] + ([(3, args.K, SEED + 1)] if args.K > 3 else [])
        zs, dense, plan, lats = [], [], [], []
        for a0, a1, seed in chunks:
            n_k = a1 - a0
            sfk = sf.expand(n_k, -1, -1, -1)
            gen = torch.Generator(device=dev).manual_seed(seed)
            z = torch.randn(n_k, 256, 16, device=dev, dtype=torch.bfloat16, generator=gen)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lat = planner.sample(z, points_per_traj=T_STEPS, query_pos=None,
                                     track_conds=pokes.to(dev).bfloat16()[None].expand(n_k, -1, -1),
                                     start_frame=sfk, sample_steps=50, decode_latent=False)
                zs.append(lat.float().cpu())
                lat = planner.denormalize_latents(lat)
                lats.append(lat)
                dense.append(decode_queries(planner.vae, lat, sfk, q.to(dev)).float().cpu())  # n_k,2880,64,2
                plan.append(decode_queries(planner.vae, lat, sfk, pokes[:, :2].to(dev)).float().cpu())  # n_k,n,64,2
        zs, dense, plan, lat = torch.cat(zs), torch.cat(dense), torch.cat(plan), torch.cat(lats)
        if not os.path.exists(os.path.join(od, "extra.pt")):
            torch.save({"zipmo_tracks_crop": plan}, os.path.join(od, "extra.pt"))
        for k in ks:
            if os.path.exists(os.path.join(od, f"k{k}", "video.mp4")):
                continue  # rendered by an earlier run with a smaller --K
            feat = G.zfeat(sf, lat[k:k + 1]) if G.mode == "zfeat" else None
            frames = G.generate(torch.from_numpy(first.copy()), dense[k], args.steps, args.shift, args.motion_cfg,
                                args.text_cfg, seed=k, z=zs[k], feat=feat,
                                text=cap["embeds"][os.path.basename(od)] if cap else None)
            frames = np.asarray(frames)
            kd = os.path.join(od, f"k{k}")
            os.makedirs(kd, exist_ok=True)
            save_checked(os.path.join(kd, "video_zipmo.mp4"), zipmo_overlay(frames, dense[k], plan[k], pokes))
            torch.save({"pokes": pokes, "tracks": dense[k].half(), "z": zs[k], "args": {**vars(args), "k": k}},
                       os.path.join(kd, "cond.pt"))
            save_checked(os.path.join(kd, "video.mp4"), frames)  # last: its existence marks k done
        os.remove(os.path.join(od, ".claim"))
        print(f"{s['image']}_{s['id']} n={s['n']} K={args.K} | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
              flush=True)


if __name__ == "__main__":
    main()
