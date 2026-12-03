"""Probe: how to give MiniMax-H3 Ref2VA the pokes without the annotations showing up in the video.

One annotated poke set (or bench clip), several variants of (guide image, prompt), weights loaded once:
    arrows        the H3 baseline as run so far: red numbered arrows on the frame + the simple prompt
    rings         hollow rings instead of arrows: green = start, red = end of the same-numbered point
    rings_struct  rings + H3's structured prompt (subject_definitions / retention_analysis ...)
    map           the rings on a black canvas (no scene in the guide image, so nothing to copy but marks)
    map_struct    map + structured prompt
    text          no guide image at all: <Picture 1> only; the motion in words (where each poked point is and
                  where it goes) + the caption Ours gets
    text_struct   text in the structured format
    warpvid_struct  no marks anywhere: <Video 1> is a motion reference made by warping <Picture 1> itself, each poke
                  dragging the scene around its start smoothly to its end over the clip (Gaussian falloff, straight
                  line, constant speed: the same information as B1, no ZipMo) + the structured prompt
-> outputs/h3_probe/<id>/<variant>/{video.mp4 (576x320, 65 frames), video_raw.mp4, guide.png, prompt.txt,
   strip.jpg (6 frames)}

    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 /project2/YuHsuanLee/envs/h3/bin/python src/h3_probe.py \
        --id 05585f3474_e368362130bc --variants rings map text
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, save_video_checked  # noqa: E402
from h3_ref import BASE_PROMPT, build_prompt_simple, draw_arrows, load_pipe, place  # noqa: E402

GREEN, RED, BLACK, WHITE = (40, 210, 70), (235, 40, 40), (0, 0, 0), (255, 255, 255)


def px(y, x, H, W):
    return round((x + 1) / 2 * (W - 1)), round((y + 1) / 2 * (H - 1))


def draw_rings(img, pokes, scale):
    """hollow start (green) / end (red) rings, numbered when n > 1; no arrow, no line."""
    out = img.copy()
    H, W = out.shape[:2]
    r, th = round(13 * scale), max(2, round(2.5 * scale))
    for i, (y0, x0, y1, x1) in enumerate(pokes.tolist()):
        for (y, x), col in (((y0, x0), GREEN), ((y1, x1), RED)):
            c = px(y, x, H, W)
            cv2.circle(out, c, r, BLACK, th + 3, cv2.LINE_AA)
            cv2.circle(out, c, r, col, th, cv2.LINE_AA)
            if len(pokes) > 1:
                cv2.putText(out, str(i + 1), (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, BLACK,
                            max(1, round(2 * scale)) + 2, cv2.LINE_AA)
                cv2.putText(out, str(i + 1), (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, WHITE,
                            max(1, round(2 * scale)), cv2.LINE_AA)
    return out


def warp_video(img, pokes, n_frames=124, sigma_frac=0.07):
    """img [H,W,3] uint8, pokes [n,4] -> [n_frames,H,W,3]: the image dragged along the pokes (backward warp of a
    smooth displacement field d(x) = sum_i exp(-|x - s_i|^2 / 2 sigma^2) (e_i - s_i), scaled by t in [0, 1])."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sig = sigma_frac * W
    dx, dy = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for y0, x0, y1, x1 in pokes.tolist():
        (sx, sy), (ex, ey) = px(y0, x0, H, W), px(y1, x1, H, W)
        w = np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sig ** 2))
        dx += w * (ex - sx)
        dy += w * (ey - sy)
    out = []
    for t in np.linspace(0, 1, n_frames, dtype=np.float32):
        mx, my = xx - t * dx, yy - t * dy  # fixed point of src = x - t d(src), two iterations
        for _ in range(2):
            ddx = cv2.remap(dx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ddy = cv2.remap(dy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mx, my = xx - t * ddx, yy - t * ddy
        out.append(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return np.stack(out)


def where(y, x):
    v = "top" if y < -0.33 else "bottom" if y > 0.33 else "middle"
    h = "left" if x < -0.33 else "right" if x > 0.33 else "center"
    return {"middle center": "center"}.get(f"{v} {h}", f"{v}-{h}" if v != "middle" else f"middle-{h}")


def direction(dy, dx):
    a = np.degrees(np.arctan2(-dy, dx)) % 360  # 0 = right, 90 = up
    names = ["right", "up and to the right", "up", "up and to the left", "left", "down and to the left", "down",
             "down and to the right"]
    return names[int(((a + 22.5) % 360) // 45)]


def motion_words(pokes):
    """[n,4] y0,x0,y1,x1 (normalized, -1..1) -> one sentence per poke, in frame-relative words."""
    out = []
    for i, (y0, x0, y1, x1) in enumerate(pokes.tolist()):
        d = np.hypot((x1 - x0) / 2, (y1 - y0) / 2)  # in frame fractions
        amt = "slightly" if d < 0.08 else "a short distance" if d < 0.18 else "a long way" if d > 0.35 else \
            "a moderate distance"
        out.append(f"the part of the scene at the {where(y0, x0)} of the frame moves {direction(y1 - y0, x1 - x0)} "
                   f"{amt}, ending near the {where(y1, x1)}")
    return out


def prompt_for(variant, n, caption, words):
    marks = ("the red arrow" if n == 1 else f"the {n} numbered red arrows") if variant == "arrows" else \
        ("one green ring and one red ring" if n == 1 else f"{n} numbered pairs of green and red rings")
    guide_on = "a plain black canvas with the same size and layout as <Picture 1>" if variant.startswith("map") else \
        "the same image as <Picture 1>"
    motion = " ".join(w[0].upper() + w[1:] + "." for w in words)
    if variant == "arrows":
        return build_prompt_simple(n)
    if variant in ("rings", "map"):
        return (f"{BASE_PROMPT} {caption} The video starts exactly from <Picture 1>. <Picture 2> is {guide_on} with "
                f"{marks} drawn on it as a motion guide: the point of the scene inside a green ring moves to the "
                "position of the red ring with the same number by the end of the video. The rings and numbers"
                f"{', and the black canvas' if variant == 'map' else ''} are only instructions; they are never drawn in the video, which shows only the real "
                "scene of <Picture 1> in motion.")
    if variant == "text":
        return f"{BASE_PROMPT} The video starts exactly from <Picture 1>. {caption} {motion}"
    if variant == "warpvid_struct":
        return ("subject_definitions:\n"
                "<Picture 1> is the first frame of [Shot 1]; the video starts exactly from this image.\n"
                "<Video 1> is a rough motion reference made by stretching <Picture 1>: it shows which parts of the "
                "scene move, in which direction and how far, but its distorted, smeared look is not real motion.\n"
                "summary:\n"
                "[keyframe completion + motion reference] The target video begins from <Picture 1> and animates the "
                f"scene with the motion indicated by <Video 1>: {caption}\n"
                "retention_analysis:\n"
                "<Picture 1> ([Shot 1] first frame): fully_preserved - composition, objects, colors and lighting are "
                "identical to <Picture 1> at the start of the video.\n"
                "<Video 1> (motion reference): transferred - only the direction, extent and timing of the motion "
                "are followed, realised as natural, physically plausible movement of the objects without any "
                "stretching or smearing; the camera stays static.\n"
                "detailed_description:\n"
                "The target video is a realistic, natural live-action clip with a completely static camera.\n"
                f"[Shot 1] The shot begins from <Picture 1>. {caption} {motion} The moving parts follow the motion "
                "of <Video 1> as real objects would, keeping their shape. Everything else keeps its natural "
                "behaviour; the camera does not move, zoom or cut.\n"
                "overall_soundscape: Quiet natural ambience matching the scene.\n"
                "non_diegetic_music: None.")
    guide_def = "" if variant == "text_struct" else (
        f"<Picture 2> is a motion guide, not an image of the scene: {guide_on} with {marks}. The point of the "
        "scene inside each green ring moves to the red ring with the same number by the end of the video.\n")
    retain = "" if variant == "text_struct" else (
        "<Picture 2> (motion guide): weak_reference - only the ring positions are used as start and end points of "
        "the motion; the rings, numbers and canvas never appear in the video.\n")
    return ("subject_definitions:\n"
            "<Picture 1> is the first frame of [Shot 1]; the video starts exactly from this image.\n"
            f"{guide_def}"
            "summary:\n"
            "[keyframe completion] The target video begins from <Picture 1> and animates the scene: "
            f"{caption}\n"
            "retention_analysis:\n"
            "<Picture 1> ([Shot 1] first frame): fully_preserved - composition, objects, colors and lighting are "
            "identical to <Picture 1> at the start of the video.\n"
            f"{retain}"
            "detailed_description:\n"
            "The target video is a realistic, natural live-action clip with a completely static camera.\n"
            f"[Shot 1] The shot begins from <Picture 1>. {caption} {motion} Everything else keeps its natural "
            "behaviour; the camera does not move, zoom or cut. The video contains only the real scene: no arrows, "
            "rings, circles, lines, numbers, text, overlays or other graphics are visible at any time.\n"
            "overall_soundscape: Quiet natural ambience matching the scene.\n"
            "non_diegetic_music: None.")


def load_case(cid):
    d = os.path.join("outputs/custom/cap", cid)
    if os.path.isdir(d):
        m = json.load(open(os.path.join(d, "meta.json")))
        first = np.ascontiguousarray(cv2.imread(os.path.join(d, "input.png"))[..., ::-1])
        return first, torch.tensor(m["pokes"]), m["caption"], 16
    from qual_select import selected
    n = next(s["n"] for s in selected() if s["id"] == cid)
    c = torch.load(f"data/bench_pexels/{cid}.pt", map_location="cpu")
    g = c["gt_crop"][:n]
    cap = {json.loads(l)["id"]: json.loads(l)["caption"] for l in open("data/captions/pexels_action.jsonl")}
    return c["first_frame"].numpy(), torch.cat([g[:, 0], g[:, -1]], -1), cap[cid], round(c["fps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--ref_edge", type=int, default=768)
    ap.add_argument("--out", default="outputs/h3_probe")
    ap.add_argument("--inputs_only", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    first, pokes, caption, fps = load_case(args.id)
    Hh, Ww, n = 544, 960, len(pokes)
    big = cv2.resize(first, (Ww, Hh), interpolation=cv2.INTER_CUBIC)
    scale = Hh / first.shape[0]
    words = motion_words(pokes)
    pipe = None
    if not args.inputs_only:
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
        pipe = load_pipe()
        pipe.update_components(reference_image_short_edge=args.ref_edge)
        place(pipe, "stream")
    for v in args.variants:
        od = os.path.join(args.out, args.id, v + ("" if args.steps == 50 else f"_s{args.steps}")
                          + ("" if args.seed == 43 else f"_seed{args.seed}"))
        if os.path.exists(os.path.join(od, "video.mp4")):
            continue
        os.makedirs(od, exist_ok=True)
        if v == "arrows":
            guide = draw_arrows(big, pokes, scale)
        elif v.startswith("rings"):
            guide = draw_rings(big, pokes, scale)
        elif v.startswith("map"):
            guide = draw_rings(np.zeros_like(big), pokes, scale)
        else:
            guide = None
        mvid = warp_video(big, pokes) if v.startswith("warpvid") else None
        prompt = prompt_for(v, n, caption, words)
        open(os.path.join(od, "prompt.txt"), "w").write(prompt)
        if guide is not None:
            Image.fromarray(guide).save(os.path.join(od, "guide.png"))
        if mvid is not None:
            save_video_checked(os.path.join(od, "motion_ref.mp4"), mvid, fps=24)
        if pipe is None:
            continue
        refs = [MiniMaxH3ImageReference(image=Image.fromarray(big))]
        if guide is not None:
            refs.append(MiniMaxH3ImageReference(image=Image.fromarray(guide)))
        if mvid is not None:
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3VideoReference
            refs.append(MiniMaxH3VideoReference(frames=mvid, fps=24.0))
        t0 = time.time()
        res = pipe(prompt=prompt, references=refs, num_frames=124, height=Hh, width=Ww,
                   generator=torch.Generator().manual_seed(args.seed), output=["videos"], output_type="np",
                   num_inference_steps=args.steps)
        vid = res["videos"][0] if isinstance(res, dict) else res
        vid = np.stack([np.asarray(f) for f in vid]) if not isinstance(vid, np.ndarray) else vid
        if vid.dtype != np.uint8:
            vid = (np.clip(vid, 0, 1) * 255).round().astype(np.uint8)
        save_video_checked(os.path.join(od, "video_raw.mp4"), vid, fps=24)
        idx = np.linspace(0, len(vid) - 1, 65).round().astype(int)
        small = np.stack([cv2.resize(vid[i], (576, 320), interpolation=cv2.INTER_AREA) for i in idx])
        save_video_checked(os.path.join(od, "video.mp4"), small, fps=fps)
        strip = np.hstack([cv2.resize(small[i], (288, 160)) for i in np.linspace(0, 64, 6).round().astype(int)])
        cv2.imwrite(os.path.join(od, "strip.jpg"), strip[..., ::-1])
        mse = np.mean((small[0].astype(np.float32) - first.astype(np.float32)) ** 2)
        print(f"{args.id} {v}: {time.time() - t0:.0f}s, frame0 PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-6)):.1f}",
              flush=True)


if __name__ == "__main__":
    main()
