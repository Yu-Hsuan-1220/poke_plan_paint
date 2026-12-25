"""Figures for the supplementary PDF (supplementary/tex/fig/):
    example_{input,good,short}.jpg   the user-study instruction example (input with pokes, last frame of the real
                                     clip, last frame of the clip that stops halfway), rings drawn
    last_<slug>_<method>.jpg         last frame of each method with the pokes drawn, for a few examples

    python supplementary/make_figs.py
"""

import json
import os

import cv2
import numpy as np
from PIL import Image

from make_videos import ORDER, ROOT, page_examples, poke_layer, read, slug

OUT = os.path.join(ROOT, "supplementary/tex/fig")
EXAMPLES = ["Cat", "Cows", "Walking man"]


def overlay(rgb, lay):
    a = np.array(lay)[..., 3:4].astype(np.float32) / 255
    return (rgb.astype(np.float32) * (1 - a) + np.array(lay)[..., :3] * a).astype(np.uint8)


def save(rgb, name):
    Image.fromarray(rgb).save(os.path.join(OUT, name), quality=92)


def main():
    os.makedirs(OUT, exist_ok=True)
    site = os.path.join(ROOT, "userstudy/site")
    ex = json.load(open(os.path.join(site, "example/poke.json")))
    lay = poke_layer(ex["pokes"])
    inp = np.array(Image.open(os.path.join(site, "example/input.jpg")).convert("RGB").resize((576, 320)))
    save(overlay(inp, lay), "example_input.jpg")
    for k in ("good", "short"):
        save(overlay(read(os.path.join(site, f"example/{k}.mp4"))[-1], lay), f"example_{k}.jpg")

    man = json.load(open(os.path.join(ROOT, "userstudy/data/manifest.json")))
    pages = page_examples()
    for cid in man["full_clips"]:
        title = pages[cid]["title"]
        if title not in EXAMPLES:
            continue
        c = man["clips"][cid]
        lay = poke_layer(c["pokes"])
        img = np.array(Image.open(os.path.join(site, c["image"])).convert("RGB").resize((576, 320)))
        save(overlay(img, lay), f"last_{slug(title)}_input.jpg")
        for key, _ in ORDER:
            save(overlay(read(os.path.join(site, c["videos"][key]))[-1], lay), f"last_{slug(title)}_{key}.jpg")
        print(title, cid)


if __name__ == "__main__":
    main()
