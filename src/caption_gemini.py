"""Action-only captions for the training / test clips, written by Gemini (for the caption-conditioned main variant).

Per clip, Gemini sees exactly what the model trains on: the 65 cropped 576x320 frames (the clip's center crop of the
window, sent as a video at the clip's fps), plus the first frame with the clip's poke drawn as a red arrow. The poke
uses the same rule as the evaluation / Baseline 1 (infer.most_moving_poke: the most-moving valid CoTracker track).
Pexels bench clips (data/bench_pexels, cropped frames stored) use their first GT track as the poke (the p1 setting). The
caption names the subject and says what it does. It does not describe appearance, the background, the first frame or
the last frame.

Output: one JSON line per clip {"id", "caption", "model", "cost", ...} appended to --out. Resumable (ids already in
--out are skipped), and several threads run in parallel. Spending is capped: each request's cost is estimated from its
usageMetadata at --price_in / --price_out (USD per 1M tokens; the defaults are gemini-3.6-flash's list prices x1.25 as
a safety margin). The estimates of all lines in --out are summed, and no new request starts once --budget_usd is
reached. A caption that still contains a color word is rewritten by one cheap text-only request.

    GEMINI_API_KEY=... python src/caption_gemini.py --clips data/clips_a14b_openvid data/clips_a14b_openvid_test \
        --out data/captions/openvid_action.jsonl
"""

import argparse
import base64
import re
import glob
import io
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import requests
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_FRAMES, ROOT, crop_resize, read_video, save_video  # noqa: E402
from h3_ref import draw_arrows  # noqa: E402
from infer import most_moving_poke  # noqa: E402

WINDOWS = "data/openvid_clean_set/windows"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = """You write captions for training an image-to-video model. The model already receives the first frame, so the caption must say only WHAT HAPPENS in the video: who or what moves, and how.

You get (1) the first frame with a red arrow from the start to the end position of the single most-moving point, and (2) the video itself.

Rules:
- Name each moving subject with a short generic noun phrase ("the man", "the dog", "the woman's hand", "the car", "the waves"). The subject under the red arrow must be mentioned.
- Describe the action: verbs, direction (left / right / up / down / toward / away from the camera), manner and speed when clear. Mention secondary motions only if they are clearly visible.
- Never use color words. Do NOT describe appearance (colors, clothing, hair, materials, age), the background, the setting, the lighting, the style, or any text on screen.
- Do NOT describe the starting or ending state or frame (no "at the beginning", "finally", "ends with", "is standing in front of ...").
- Do NOT mention the arrow, the frames or the video itself. Mention the camera only if it clearly moves.
- If almost nothing moves, describe the subtle motion that is there (e.g. "The woman blinks and tilts her head slightly.").
- One or two sentences, at most 30 words, present tense, plain English.

Reply with the caption only."""

COLORS = re.compile(r"\b(red|reddish|pink|orange|yellow|green|blue|purple|violet|brown|black|white|gr[ae]y|silver|golden|"
                    r"gold|beige|tan|teal|turquoise|maroon|navy|cyan|magenta|blonde?|colou?rful|dark|light-colored)\b", re.I)
DECOLOR = """Rewrite this video caption without any color words or other appearance details. Keep the subjects, actions
and directions exactly the same. Reply with the caption only.

Caption: {}"""


def clip_inputs(path):
    """-> (id, mp4 bytes of the 65 cropped frames, png bytes of frame 0 with the poke arrow, fps)."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    if "frames" in c:  # Pexels bench clip: cropped frames stored, poke = the first GT track (= the p1 setting)
        frc = c["frames"].numpy()
        g = c["gt_crop"].float()
        poke = torch.cat([g[0, 0], g[0, -1], torch.ones(1)])[None]
    else:
        fr = read_video(os.path.join(WINDOWS, c["id"], "frames.mp4"))[:N_FRAMES]
        frc = crop_resize(fr, tuple(c["box"])).numpy()
        poke = most_moving_poke(c)
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        save_video(f.name, frc, fps=round(c["fps"]))
        mp4 = open(f.name, "rb").read()
    arrow = draw_arrows(c["first_frame"].numpy() if torch.is_tensor(c["first_frame"]) else c["first_frame"],
                        poke[:, :4], 1.0)
    png = cv2.imencode(".png", arrow[..., ::-1])[1].tobytes()
    return c["id"], mp4, png, c["fps"]


def ask(model, key, parts, tries=8):
    """-> (reply text, usageMetadata)."""
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024, "mediaResolution": "MEDIA_RESOLUTION_LOW",
                             "thinkingConfig": {"thinkingLevel": "low"}},
    }
    for i in range(tries):
        try:
            r = requests.post(URL.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=180)
        except requests.RequestException as e:
            err = str(e)
        else:
            if r.status_code == 200:
                parts = r.json()["candidates"][0].get("content", {}).get("parts", [])
                text = " ".join(p["text"] for p in parts if "text" in p and not p.get("thought")).strip()
                if text:
                    return " ".join(text.split()), r.json().get("usageMetadata", {})
                err = f"empty reply: {r.text[:300]}"
            else:
                err = f"{r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 403, 404):
                    raise RuntimeError(err)
        print(f"retry {i + 1}/{tries}: {err[:200]}", flush=True)
        time.sleep(min(60, 4 * 2 ** i))
    raise RuntimeError(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["data/clips_a14b_openvid", "data/clips_a14b_openvid_test"])
    ap.add_argument("--out", default="data/captions/openvid_action.jsonl")
    ap.add_argument("--model", default="gemini-3.6-flash")
    ap.add_argument("--fps", type=float, default=4, help="video frames per second Gemini samples")
    ap.add_argument("--price_in", type=float, default=0.75 * 1.25, help="USD / 1M input tokens (estimate)")
    ap.add_argument("--price_out", type=float, default=3.75 * 1.25, help="USD / 1M output + thinking tokens")
    ap.add_argument("--budget_usd", type=float, default=6.0, help="stop starting requests past this estimate")
    ap.add_argument("--n", type=int, default=None, help="only the first n clips")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    os.chdir(ROOT)
    key = os.environ["GEMINI_API_KEY"]
    paths = sorted(p for d in args.clips for p in glob.glob(os.path.join(d, "*.pt")))[:args.n]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = [json.loads(l) for l in open(args.out)] if os.path.exists(args.out) else []
    done = {r["id"] for r in rows}
    spent = [sum(r.get("cost", 0.0) for r in rows)]
    todo = [p for p in paths if os.path.basename(p)[:-3] not in done]
    print(f"{len(paths)} clips, {len(done)} done, {len(todo)} to caption with {args.model}; "
          f"est. spent ${spent[0]:.3f} of ${args.budget_usd:.2f}", flush=True)
    lock, t0, n = threading.Lock(), time.time(), 0
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731

    def cost(u):
        return (u.get("promptTokenCount", 0) * args.price_in
                + (u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)) * args.price_out) / 1e6

    def charge(c):
        with lock:
            spent[0] += c

    def one(p):
        with lock:
            if spent[0] >= args.budget_usd:
                raise RuntimeError("budget reached, not sent")
        cid, mp4, png, fps = clip_inputs(p)
        cap, u = ask(args.model, key, [
            {"inlineData": {"mimeType": "image/png", "data": b64(png)}},
            {"inlineData": {"mimeType": "video/mp4", "data": b64(mp4)}, "videoMetadata": {"fps": min(fps, args.fps)}},
            {"text": PROMPT}])
        c = cost(u)
        charge(c)
        row = {"id": cid, "caption": cap, "model": args.model}
        if COLORS.search(cap):
            new, u2 = ask(args.model, key, [{"text": DECOLOR.format(cap)}])
            charge(cost(u2))
            c += cost(u2)
            row.update(caption=new, raw_caption=cap)
        row["cost"] = round(c, 6)
        return row

    with ThreadPoolExecutor(args.threads) as ex, open(args.out, "a") as f:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"FAILED: {e}", flush=True)
                continue
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
                n += 1
                if n % 25 == 0 or n <= 10:
                    print(f"[{n}/{len(todo)} {time.time() - t0:.0f}s est. ${spent[0]:.3f}] {row['id']}: "
                          f"{row['caption']}", flush=True)
    print(f"done: {n} new captions, est. total ${spent[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
