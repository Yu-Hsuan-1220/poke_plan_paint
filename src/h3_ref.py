"""Zero-shot visual-prompt baseline: MiniMax-H3 Ref2VA with a clean first frame + the same frame with poke arrows.

    <Picture 1>  the clean bench first frame, declared as the first frame of [Shot 1] (keyframe completion)
    <Picture 2>  the same frame with the poke arrows drawn on it (motion guide only, must not appear in the video)

Ref2VA references do not bind the generated geometry (unlike FL2VA keyframes), so the first frame is re-generated;
`frame0_psnr` measures how far it drifts from the input. The output (24 fps, >= 124 frames) is resized to the bench
576x320 and resampled to 65 frames (time-normalized; EPE only reads the last frame) so `bench_pexels.py eval`
can score it like every other method.

    # run in the h3 venv (diffusers with MiniMax-H3) on ONE idle GPU; --mem picks the memory recipe.
    # Warm the page cache first (cat the safetensors > /dev/null): placing 124 GB straight from the NAS takes ~30 min.
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 /project2/YuHsuanLee/envs/h3/bin/python src/h3_ref.py --n 2 --n_pokes 1 --mem stream --out outputs/bench/h3_ref
"""

import argparse
import glob
import json
import os
import socket
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, save_video_checked  # noqa: E402

BENCH = "data/bench_pexels"
WEIGHTS = "/project2/YuHsuanLee/hf/MiniMax-H3"
RED, BLACK, WHITE = (235, 30, 30), (0, 0, 0), (255, 255, 255)


def make_pokes(c, n):
    g = c["gt_crop"]
    return torch.cat([g[:n, 0], g[:n, -1]], -1)  # [n,4] y0,x0,y1,x1 normalized crop coords (= bench_pexels)


def draw_arrows(img, pokes, scale):
    """img [H,W,3] uint8 (already upscaled by `scale`), pokes [n,4] -> new image with numbered red arrows."""
    out = img.copy()
    H, W = out.shape[:2]
    th = max(3, round(3 * scale))
    for i, (y0, x0, y1, x1) in enumerate(pokes.tolist()):
        p0 = (round((x0 + 1) / 2 * (W - 1)), round((y0 + 1) / 2 * (H - 1)))
        p1 = (round((x1 + 1) / 2 * (W - 1)), round((y1 + 1) / 2 * (H - 1)))
        L = max(np.hypot(p1[0] - p0[0], p1[1] - p0[1]), 1)
        tip = min(0.35, 18 * scale / L)
        for col, t in ((BLACK, th + 4), (RED, th)):  # black outline under the red arrow
            cv2.circle(out, p0, round(6 * scale) + (2 if col == BLACK else 0), col, -1 if col == RED else 2,
                       cv2.LINE_AA)
            if L > 2:
                cv2.arrowedLine(out, p0, p1, col, t, cv2.LINE_AA, tipLength=tip)
        if len(pokes) > 1:
            cv2.putText(out, str(i + 1), (p0[0] + round(8 * scale), p0[1] - round(8 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, WHITE, max(1, round(2 * scale)), cv2.LINE_AA)
    return out


BASE_PROMPT = "A realistic video shot with a static camera. The objects in the scene move naturally."  # = encode_prompt.py


def build_prompt_simple(n):
    """The fixed prompt every other method gets + what the two references are and what the arrows mean."""
    arrows = "the red arrow" if n == 1 else f"the {n} red arrows"
    return (
        f"{BASE_PROMPT} The video starts exactly from <Picture 1>. <Picture 2> is the same image with {arrows} drawn "
        "on top as a motion guide: the object under each circled arrow tail moves along the arrow and ends at the "
        "arrow head by the end of the video; a circle without an arrow means that point stays still. The arrows "
        "and circles are annotations only and never appear in the video."
    )


def build_prompt(n):
    arrows ="the red arrow" if n == 1 else f"each of the {n} numbered red arrows"
    obj = "The object or body part under the circled tail of the arrow" if n == 1 else \
        "For every arrow, the object or body part under its circled tail"
    return (
        "subject_definitions:\n"
        "<Picture 1> is the first frame of [Shot 1]; the video starts exactly from this image.\n"
        f"<Picture 2> is the same image as <Picture 1> with {arrows} drawn on top. It is only a motion guide: "
        "each arrow starts at a circled point on an object and its head marks where that point should end up; "
        "a circle with no visible arrow means that point stays where it is. "
        "The arrows are annotations, not part of the scene.\n"
        "summary:\n"
        "[keyframe completion + reference generation] The target video begins from <Picture 1> and animates the "
        f"scene so that the content moves as indicated by {arrows} in <Picture 2>.\n"
        "retention_analysis:\n"
        "<Picture 1> ([Shot 1] first frame): fully_preserved - composition, objects, colors and lighting are "
        "identical to <Picture 1> at the start of the video.\n"
        "<Picture 2> (motion guide): weak_reference - only the arrow directions and lengths are used; the arrows, "
        "circles and numbers never appear in the video.\n"
        "detailed_description:\n"
        "The target video is a realistic, natural live-action clip with a completely static camera.\n"
        "[Shot 1] The shot begins from <Picture 1>. "
        f"{obj} in <Picture 2> moves smoothly along the arrow's direction and comes to rest at the arrow's head "
        "by the end of the video, travelling the full length of the arrow. Points without an arrow keep their "
        "natural behaviour; the camera does not move, zoom or cut. No arrows, lines, circles, numbers, text or "
        "other annotations are visible at any time.\n"
        "overall_soundscape: Quiet natural ambience matching the scene.\n"
        "non_diegetic_music: None."
    )


def claim(kd):
    """Atomically claim a render dir for this process (several workers on different GPUs share one --out)."""
    try:
        fd = os.open(os.path.join(kd, ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
    os.close(fd)
    return True


def clean_stale_claims(out):
    """Drop claims left by workers on this host that died (e.g. OOM) so their clips get rendered again."""
    for c in glob.glob(os.path.join(out, "**", ".claim"), recursive=True):
        try:
            host, pid = open(c).read().split()
        except (OSError, ValueError):
            try:  # empty: the "host pid" write failed (ENOSPC); a live claim is written within ms of creation
                if os.path.getsize(c) == 0 and time.time() - os.path.getmtime(c) > 600:
                    os.remove(c)
            except OSError:
                pass
            continue
        if host == socket.gethostname() and not os.path.exists(f"/proc/{pid}"):
            os.remove(c)


def load_pipe():
    """All components in host RAM (bf16, lazily memory-mapped from the NAS until `place`)."""
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(WEIGHTS, workflow="ref2va")
    pipe.load_components(dtype=torch.bfloat16)
    assert pipe.transformer_ref is not None and pipe.text_encoder is not None, "components failed to load"
    pipe.transformer_ref.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    return pipe


def place(pipe, mem, device="cuda"):
    if mem == "stream":  # bf16 weights stay in host RAM, transformer blocks streamed to the GPU one at a time
        from diffusers.hooks import apply_group_offloading

        off = dict(onload_device=torch.device(device), offload_device=torch.device("cpu"), use_stream=True)
        pipe.transformer_ref.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **off)
        apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **off)
        pipe.vae.to(device)
        pipe.audio_vae.to(device)
    else:
        raise ValueError(mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=999, help="number of bench clips")
    ap.add_argument("--n_pokes", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--mem", default="stream")
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--num_frames", type=int, default=124)
    ap.add_argument("--steps", type=int, default=50, help="sigma grid points incl. the terminal 0 (diffusers default 50)")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--out", default="outputs/bench/h3_ref")
    ap.add_argument("--ref_edge", type=int, default=2048,
                    help="short edge the references are encoded at (H3 config reference_image_short_edge, released 2048)")
    ap.add_argument("--ids", nargs="+", help="only these clip ids")
    ap.add_argument("--prompt_style", default="simple", choices=["simple", "h3", "rings_struct", "text_struct"],
                    help="simple = the shared fixed prompt + arrow description; h3 = H3's structured prompt format; "
                         "rings_struct = hollow start (green) / end (red) rings instead of arrows + the structured "
                         "prompt with the clip's caption and the pokes in words (src/h3_probe.py: no marks leak into "
                         "the video); text_struct = no guide image at all, only <Picture 1> + the "
                         "structured prompt with the caption and the pokes in words")
    ap.add_argument("--picks_first", action="store_true", help="render the qualitative picks' clips first")
    ap.add_argument("--inputs_only", action="store_true", help="only write the arrow images + prompts")
    ap.add_argument("--custom", action="store_true",
                    help="the picked annotated poke sets (src/qual_select.py, all pokes of a set) instead of the bench;"
                         " out dirs <out>/<image>_<set>/k0")
    args = ap.parse_args()
    os.chdir(ROOT)
    files = sorted(glob.glob(os.path.join(BENCH, "*.pt")))[:args.n]
    if args.ids:
        files = [f for f in files if os.path.basename(f)[:-3] in args.ids]
    if args.picks_first:
        from qual_select import selected
        picked = {x["id"] for x in selected() if x["kind"] == "pexels"}
        files = sorted(files, key=lambda f: os.path.basename(f)[:-3] not in picked)
    caps = {}  # caption per clip / set (rings_struct only)
    if args.prompt_style in ("rings_struct", "text_struct") and not args.custom:
        for line in open("data/captions/pexels_action.jsonl"):
            r = json.loads(line)
            caps[r["id"]] = r["caption"]
    clean_stale_claims(args.out)

    pipe = None
    os.makedirs(args.out, exist_ok=True)
    if not args.inputs_only:
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

        import subprocess

        # touch the GPU right away and hold ~20 GB, so the card looks taken to others while the weights load
        # (H3 itself peaks at ~24 GB reserved at --ref_edge 768). A live reference, not just a cached block:
        # diffusers calls empty_cache() while loading, which dropped the cached version after a minute
        hold = torch.empty(20 * 2**30, dtype=torch.uint8, device="cuda")
        t0 = time.time()
        pipe = load_pipe()
        pipe.update_components(reference_image_short_edge=args.ref_edge)
        print(f"weights in host RAM after {time.time() - t0:.0f}s", flush=True)
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        assert gpu.isdigit(), "launch with CUDA_VISIBLE_DEVICES=<one idle GPU> (set before python starts)"
        memlog = subprocess.Popen(["bash", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do echo $(date +%T),$(nvidia-smi -i {gpu} "
                                   "--query-gpu=memory.used --format=csv,noheader,nounits); sleep 2; done"],
                                  stdout=open(os.path.join(args.out, f"gpu{gpu}_mem.csv"), "w"))
        import atexit
        atexit.register(memlog.terminate)
        place(pipe, args.mem)  # ~10 GB resident + the 20 GB hold fits a 48 GB card
        del hold  # back to the caching allocator, reused by the denoising steps
        print(f"GPU {gpu} at {time.strftime('%H:%M:%S')}, resident {torch.cuda.memory_allocated() / 2**30:.1f} GB",
              flush=True)
    if args.custom:  # (first frame, pokes [n,4], fps, out dir, source) per picked annotated set
        from qual_select import selected
        items = []
        for sel in selected():
            if sel["kind"] != "custom":
                continue
            d = os.path.join("outputs/custom/cap", sel["id"])
            m = json.load(open(os.path.join(d, "meta.json")))
            first = np.ascontiguousarray(cv2.imread(os.path.join(d, "input.png"))[..., ::-1])
            items.append((first, torch.tensor(m["pokes"]), 16, os.path.join(args.out, sel["id"]), sel["id"],
                          m["caption"]))
    else:
        items = []
        for f in files:
            c = torch.load(f, map_location="cpu")
            for n in args.n_pokes:
                items.append((c["first_frame"].numpy(), make_pokes(c, n), round(c["fps"]),
                              os.path.join(args.out, "ref", f"p{n}", c["id"]), f, caps.get(c["id"])))
    for first, pokes, fps, od, src, caption in items:  # first 320,576,3
        n = len(pokes)
        if True:
            if os.path.exists(os.path.join(od, "k0", "video.mp4")):
                continue
            os.makedirs(os.path.join(od, "k0"), exist_ok=True)
            if pipe is not None:
                if not claim(os.path.join(od, "k0")):
                    continue  # another worker (other GPU) is rendering this one
                if os.path.exists(os.path.join(od, "k0", "video.mp4")):  # finished while we were checking
                    os.remove(os.path.join(od, "k0", ".claim"))
                    continue
            scale = args.height / first.shape[0]
            big = cv2.resize(first, (args.width, args.height), interpolation=cv2.INTER_CUBIC)
            if args.prompt_style in ("rings_struct", "text_struct"):
                from h3_probe import draw_rings, motion_words, prompt_for
                assert caption, f"no caption for {od}"
                arrow = draw_rings(big, pokes, scale) if args.prompt_style == "rings_struct" else None
                prompt = prompt_for(args.prompt_style, n, caption, motion_words(pokes))
            else:
                arrow = draw_arrows(big, pokes, scale)
                prompt = build_prompt_simple(n) if args.prompt_style == "simple" else build_prompt(n)
            Image.fromarray(big).save(os.path.join(od, "picture1.png"))
            if arrow is not None:
                Image.fromarray(arrow).save(os.path.join(od, "picture2_rings.png" if args.prompt_style == "rings_struct"
                                                         else "picture2_arrows.png"))
            open(os.path.join(od, "prompt.txt"), "w").write(prompt)
            if pipe is None:
                continue
            refs = [MiniMaxH3ImageReference(image=Image.fromarray(big))]
            if arrow is not None:
                refs.append(MiniMaxH3ImageReference(image=Image.fromarray(arrow)))
            kw = dict(prompt=prompt, references=refs, num_frames=args.num_frames, height=args.height,
                      width=args.width, generator=torch.Generator().manual_seed(args.seed), output=["videos"],
                      output_type="np")
            kw["num_inference_steps"] = args.steps
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            res = pipe(**kw)
            dt = time.time() - t0
            vid = res["videos"][0] if isinstance(res, dict) else res
            vid = np.stack([np.asarray(v) for v in vid]) if not isinstance(vid, np.ndarray) else vid
            if vid.dtype != np.uint8:
                vid = (np.clip(vid, 0, 1) * 255).round().astype(np.uint8)
            save_video_checked(os.path.join(od, "k0", "video_raw.mp4"), vid, fps=24)
            idx = np.linspace(0, len(vid) - 1, 65).round().astype(int)
            small = np.stack([cv2.resize(vid[i], (576, 320), interpolation=cv2.INTER_AREA) for i in idx])
            save_video_checked(os.path.join(od, "k0", "video.mp4"), small, fps=fps)
            mse = np.mean((small[0].astype(np.float32) - first.astype(np.float32)) ** 2)
            stats = {"seconds": dt, "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                     "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "frames": len(vid),
                     "hw": list(vid.shape[1:3]), "frame0_psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-6)))}
            torch.save({"tracks": None, "pokes": torch.cat([pokes, torch.ones(n, 1)], -1),
                        "args": {"clip": src, **vars(args)}}, os.path.join(od, "k0", "cond.pt"))
            json.dump(stats, open(os.path.join(od, "k0", "stats.json"), "w"), indent=1)
            os.remove(os.path.join(od, "k0", ".claim"))
            print(os.path.basename(od), f"p{n}", json.dumps({k: round(v, 2) if isinstance(v, float) else v
                                                 for k, v in stats.items()}), flush=True)
    if pipe is not None:
        memlog.terminate()


if __name__ == "__main__":
    main()
