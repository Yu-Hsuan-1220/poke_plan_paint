"""Build the media + private manifest for the user study from the team's picked examples.

    /home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python userstudy/build.py           # ours, vanilla, b1, h3
    ... userstudy/build.py --prune      # also delete media/ files the new manifest no longer uses

Clips = the picks of the selection gallery (src/qual_select.py; status y = the 22 examples on the project page),
each with its own variant:
  custom/<image>_<set>   our hand-poked Wikimedia photos, caption-model render k<k>; baselines rendered with the same
                         seed (src/render_baselines_custom.py, src/h3_ref.py --custom)
  planner/<clip id>      Pexels bench clips with 1 or 4 pokes (p1 / p4), the bench renders (k0)
Only clips rendered by every method are used (nothing of the others is copied to site/).

Writes
  userstudy/site/media/<hash>.jpg|.mp4   public; names are salted hashes so the URL never reveals the method
  userstudy/data/manifest.json           private (method <-> file mapping), read by server.py
Rerunning keeps existing files and the salt and adds what is new; the running server picks the new manifest up by
itself. Every trial shows all methods of one clip side by side (4-way ranking, see server.py).

Only Pexels clips, our Wikimedia photos (credit shown with each trial) and videos generated from them go into
site/ -- never OpenVid / Koala.
"""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from qual_select import selected  # noqa: E402

BENCH = os.path.join(ROOT, "data/bench_pexels")
CUSTOM = "outputs/custom"
SITE = os.path.join(ROOT, "userstudy/site")
MEDIA = os.path.join(SITE, "media")
MANIFEST = os.path.join(ROOT, "userstudy/data/manifest.json")
FPS_CUSTOM = 16  # = render_custom.py

# method key -> (label, Pexels bench render dir ({n} = number of pokes), custom render path ({i} id, {k} seed))
METHODS = {
    "ours": ("Ours", "outputs/bench/cap_text/planner/p{n}", CUSTOM + "/cap/{i}/k{k}"),  # caption model + ZipMo planner
    "vanilla": ("Vanilla Wan2.2", "outputs/bench/vanilla/none/all", CUSTOM + "/vanilla/{i}/k{k}"),
    "b1": ("B1: straight-line pokes", "outputs/bench/b1/line/p{n}", CUSTOM + "/b1/{i}/k{k}"),
    "h3": ("MiniMax-H3 (zero-shot)", "outputs/bench/h3_ref/ref/p{n}", CUSTOM + "/h3/{i}/k0"),
}


def h(salt, *parts):
    return hashlib.sha256("|".join((salt,) + parts).encode()).hexdigest()[:20]


def faststart_copy(src, dst):
    """Remux (no re-encode) with the moov atom up front and metadata stripped."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-map", "0:v:0", "-c", "copy",
                    "-map_metadata", "-1", "-movflags", "+faststart", dst + ".tmp.mp4"], check=True)
    os.replace(dst + ".tmp.mp4", dst)


def write_video(frames, fps, dst):
    import imageio

    imageio.mimwrite(dst + ".tmp.mp4", list(frames), fps=fps, quality=8, macro_block_size=1,
                     ffmpeg_params=["-movflags", "+faststart"])
    os.replace(dst + ".tmp.mp4", dst)


# intro example (index.html): a Pexels bench clip outside the study and the attention checks, one poke (GT track)
EXAMPLE = ("good_0331_ec8910b7ab6d2237766f636d2e0f663d", 27)  # a man picks up a book from the table
EXAMPLE_DIR = os.path.join(SITE, "example")


def build_example():
    """example/input.jpg, good.mp4 (the real clip: the point ends inside the red ring) and short.mp4 (the same clip
    stretched so the point only gets halfway: right direction, wrong end position), example/poke.json."""
    cid, k = EXAMPLE
    c = torch.load(os.path.join(BENCH, cid + ".pt"), map_location="cpu", weights_only=False)
    g, fr, fps = c["gt_crop"].float()[k], c["frames"].numpy(), round(c["fps"])
    os.makedirs(EXAMPLE_DIR, exist_ok=True)
    from PIL import Image
    Image.fromarray(fr[0]).save(os.path.join(EXAMPLE_DIR, "input.jpg"), quality=92)
    write_video(fr, fps, os.path.join(EXAMPLE_DIR, "good.mp4"))
    # first frame where the point has covered half the distance, then frames 0..t stretched over the whole clip
    d = (g - g[0]).norm(dim=-1)
    t = int((d >= d[-1] / 2).nonzero()[0])
    idx = [round(i * t / (len(fr) - 1)) for i in range(len(fr))]
    write_video(fr[idx], fps, os.path.join(EXAMPLE_DIR, "short.mp4"))
    poke = [round(v, 5) for v in torch.cat([g[0], g[-1]]).tolist()]
    json.dump({"pokes": [poke]}, open(os.path.join(EXAMPLE_DIR, "poke.json"), "w"))
    print(f"example: {cid} track {k}, halfway at frame {t}/{len(fr) - 1}")
    return cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--status", default="y", help="pick statuses to use (y = picked = the project page, m = maybe)")
    ap.add_argument("--prune", action="store_true", help="delete media/ files the new manifest does not reference")
    ap.add_argument("--n_catch", type=int, default=6,
                    help="attention checks: GT forward vs. reversed, on bench clips that are not study clips")
    args = ap.parse_args()

    os.makedirs(MEDIA, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    old = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    salt = old.get("salt") or secrets.token_hex(16)

    def add_video(src, m, cid):
        # the hash covers the source path, so a clip whose variant changes never reuses a stale copy
        dst = os.path.join(MEDIA, h(salt, "vid", m, cid, os.path.relpath(src, ROOT)) + ".mp4")
        if not os.path.exists(dst):
            faststart_copy(src, dst)
        return os.path.relpath(dst, SITE)

    clips, lacking = {}, {}
    for s in selected(status=tuple(args.status)):
        cid = s["id"]
        if s["kind"] == "pexels":
            srcs = {m: os.path.join(ROOT, METHODS[m][1].format(n=s["n"]), cid, "k0", "video.mp4") for m in args.methods}
        else:
            srcs = {m: os.path.join(ROOT, METHODS[m][2].format(i=cid, k=s["k"]), "video.mp4") for m in args.methods}
        miss = [m for m, p in srcs.items() if not os.path.exists(p)]
        if miss:  # only clips rendered by every method become 4-way trials; nothing of the others is published
            lacking[cid] = miss
            continue
        if s["kind"] == "pexels":
            n = s["n"]
            c = torch.load(os.path.join(BENCH, cid + ".pt"), map_location="cpu", weights_only=False)
            g = c["gt_crop"].float()  # 40,64,2 normalized yx in the 320x576 crop
            pokes = torch.cat([g[:n, 0], g[:n, -1]], -1).tolist()  # n,4 (y0,x0,y1,x1) = bench_pexels
            fps, credit = round(c["fps"]), None
            img = os.path.join(MEDIA, h(salt, "img", cid) + ".jpg")
            if not os.path.exists(img):
                from PIL import Image
                Image.fromarray(c["first_frame"].numpy()).save(img, quality=92)
        else:
            k = s["k"]
            d = os.path.join(ROOT, CUSTOM, "cap", cid)
            meta = json.load(open(os.path.join(d, "meta.json")))
            pokes, n, fps, credit = meta["pokes"], meta["n"], FPS_CUSTOM, meta["credit"]
            img = os.path.join(MEDIA, h(salt, "img", cid) + ".jpg")
            if not os.path.exists(img):
                from PIL import Image
                Image.open(os.path.join(d, "input.png")).convert("RGB").save(img, quality=92)
        videos = {m: add_video(p, m, cid) for m, p in srcs.items()}
        clips[cid] = {"src": s["kind"], "variant": f"p{n}" if s["kind"] == "pexels" else f"k{s['k']}", "n": n,
                      "image": os.path.relpath(img, SITE), "pokes": [[round(v, 5) for v in p] for p in pokes],
                      "fps": fps, "videos": videos}
        if credit:
            clips[cid]["credit"] = {x: credit[x] for x in ("title", "author", "license", "license_url", "source")}

    present = list(args.methods)
    full = list(clips)

    # attention checks: GT played forward (follows the arrows) vs. reversed, on the Pexels bench clips with the most
    # motion among those NOT in the study (every participant sees every study clip, so the real video must not be one
    # of them); 4 pokes = the first 4 GT tracks
    example = build_example()
    motion = {}
    for f in sorted(os.listdir(BENCH)):
        cid = f[:-3]
        if f.endswith(".pt") and cid not in clips and cid not in lacking and cid != example:
            g = torch.load(os.path.join(BENCH, f), map_location="cpu", weights_only=False)["gt_crop"].float()
            motion[cid] = float((g[:4, -1] - g[:4, 0]).norm(dim=-1).mean())
    for cid in sorted(motion, key=motion.get, reverse=True)[:args.n_catch]:
        c = torch.load(os.path.join(BENCH, cid + ".pt"), map_location="cpu", weights_only=False)
        g = c["gt_crop"].float()
        img = os.path.join(MEDIA, h(salt, "img", cid) + ".jpg")
        if not os.path.exists(img):
            from PIL import Image
            Image.fromarray(c["first_frame"].numpy()).save(img, quality=92)
        fr, fps = c["frames"].numpy(), round(c["fps"])
        fwd, rev = (os.path.join(MEDIA, h(salt, "catch", s, cid) + ".mp4") for s in ("fwd", "rev"))
        if not os.path.exists(fwd):
            write_video(fr, fps, fwd)
        if not os.path.exists(rev):
            write_video(fr[::-1], fps, rev)
        clips[cid] = {"src": "pexels", "variant": "p4", "n": 4, "image": os.path.relpath(img, SITE),
                      "pokes": [[round(v, 5) for v in p] for p in torch.cat([g[:4, 0], g[:4, -1]], -1).tolist()],
                      "fps": fps, "videos": {},
                      "catch": {"fwd": os.path.relpath(fwd, SITE), "rev": os.path.relpath(rev, SITE)}}

    man = {"salt": salt, "methods": present, "labels": {m: METHODS[m][0] for m in present}, "clips": clips,
           "full_clips": full}
    json.dump(man, open(MANIFEST + ".tmp", "w"), indent=1)
    os.replace(MANIFEST + ".tmp", MANIFEST)
    nf = {k: sum(clips[c]["src"] == k for c in full) for k in ("custom", "pexels")}
    print(f"{len(full) + len(lacking)} picked clips, {len(full)} with all methods ({nf['custom']} photos, "
          f"{nf['pexels']} Pexels); catch clips: {sum('catch' in c for c in clips.values())}")
    if lacking:
        print(f"not shown (missing renders): {lacking}", file=sys.stderr)
    if args.prune:
        keep = {os.path.basename(c["image"]) for c in clips.values()}
        for c in clips.values():
            keep |= {os.path.basename(u) for u in c["videos"].values()}
            keep |= {os.path.basename(u) for u in c.get("catch", {}).values()}
        gone = [f for f in os.listdir(MEDIA) if f not in keep]
        for f in gone:
            os.remove(os.path.join(MEDIA, f))
        print(f"pruned {len(gone)} unused media files")


if __name__ == "__main__":
    main()
