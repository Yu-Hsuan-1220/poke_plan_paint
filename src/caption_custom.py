"""English action captions for our hand-annotated poke sets, in the style of the training captions.

The annotators wrote a short Chinese note of the motion they want (meta.json "prompt_zh"). Gemini turns it into a
caption like the ones the caption-conditioned model was trained on (src/caption_gemini.py). It sees the first frame
with the numbered poke arrows (input_arrows.png), the note, and 10 random training captions as style examples. The note
decides what happens; the image and arrows decide the subject names and directions. Nothing is added beyond them.

    GEMINI_API_KEY=... python src/caption_custom.py --sets outputs/custom/main --out data/captions/custom_action.jsonl
"""

import argparse
import base64
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caption_gemini import COLORS, DECOLOR, ask  # noqa: E402
from common import ROOT  # noqa: E402

PROMPT = """You write the text prompt for an image-to-video model. The model gets this image as the first frame, so the prompt must say only WHAT HAPPENS next: who or what moves, and how.

A user marked the motion they want with numbered red arrows (start -> end of a point) and wrote this note in Chinese:
「{note}」

Write the prompt in exactly the style of these examples from the model's training data:
{examples}

Rules:
- The note decides what happens. Do not add motions, events or subjects that the note does not ask for.
- Name each moving subject with a short generic noun phrase for what you see in the image ("the squirrel", "the boat", "the clouds", "the man"). If the note leaves out the subject, take it from the arrows.
- Use the arrows for directions (left / right / up / down / toward / away from the camera, clockwise / counterclockwise), but do not mention the arrows.
- Never use color words. Do not describe appearance, the background, the setting, the lighting or the style.
- Do not describe the starting or ending state or frame (no "at the beginning", "finally", "ends with").
- One or two sentences, at most 30 words, present tense, plain English.

Reply with the prompt only."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="outputs/custom/main", help="render_custom output: <image>_<set>/meta.json + input_arrows.png")
    ap.add_argument("--train_captions", default="data/captions/openvid_action.jsonl")
    ap.add_argument("--out", default="data/captions/custom_action.jsonl")
    ap.add_argument("--model", default="gemini-3.6-flash")
    args = ap.parse_args()
    os.chdir(ROOT)
    key = os.environ["GEMINI_API_KEY"]
    pool = [json.loads(l)["caption"] for l in open(args.train_captions)]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    with open(args.out, "a") as f:
        for d in sorted(glob.glob(os.path.join(args.sets, "*", "meta.json"))):
            sid = os.path.basename(os.path.dirname(d))
            if sid in done:
                continue
            m = json.load(open(d))
            ex = "\n".join(f"- {c}" for c in random.Random(sid).sample(pool, 10))
            png = open(os.path.join(os.path.dirname(d), "input_arrows.png"), "rb").read()
            cap, _ = ask(args.model, key, [
                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png).decode()}},
                {"text": PROMPT.format(note=m["prompt_zh"].strip(), examples=ex)}])
            row = {"id": sid, "prompt_zh": m["prompt_zh"], "caption": cap, "model": args.model}
            if COLORS.search(cap):
                row.update(caption=ask(args.model, key, [{"text": DECOLOR.format(cap)}])[0], raw_caption=cap)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{sid} | {m['prompt_zh'].strip()} -> {row['caption']}", flush=True)


if __name__ == "__main__":
    main()
