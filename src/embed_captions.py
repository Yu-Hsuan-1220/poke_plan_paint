"""UMT5 embeddings of the per-clip captions (src/caption_gemini.py) for caption-conditioned training / inference.

Same encoder and padding as common.encode_prompt (= WanImageToVideoPipeline): only the real tokens are stored, and
the training / inference code zero-pads to 512. Output (torch.save): {"embeds": {clip id: [n,4096] bf16},
"captions": {clip id: str}, "field": caption field used, "max_len": 512}.

    CUDA_VISIBLE_DEVICES=<gpu> python src/embed_captions.py data/captions/openvid_action.jsonl
        -> data/captions/openvid_action_embeds.pt
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, wan_path  # noqa: E402

MAX_LEN = 512


def pad_embeds(e, device=None):
    """[n,4096] -> [1,512,4096] zero-padded (what the Wan transformer gets)."""
    out = torch.zeros(1, MAX_LEN, e.shape[-1], dtype=torch.bfloat16, device=device)
    out[0, :e.shape[0]] = e.to(device=device, dtype=torch.bfloat16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--field", default="caption", help="caption (color-free) or raw_caption (falls back to caption)")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    os.chdir(ROOT)
    from transformers import AutoTokenizer, UMT5EncoderModel

    p = wan_path()
    tok = AutoTokenizer.from_pretrained(p, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(p, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    for path in args.jsonl:
        rows = [json.loads(l) for l in open(path)]
        caps = {r["id"]: r.get(args.field, r["caption"]) for r in rows}
        ids = sorted(caps)
        embeds = {}
        for i in range(0, len(ids), args.batch):
            b = ids[i:i + args.batch]
            t = tok([caps[k] for k in b], padding="max_length", max_length=MAX_LEN, truncation=True,
                    add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            with torch.no_grad():
                emb = te(t.input_ids.cuda(), t.attention_mask.cuda()).last_hidden_state
            for j, k in enumerate(b):
                embeds[k] = emb[j, :int(t.attention_mask[j].sum())].cpu().clone()
        out = path[:-len(".jsonl")] + ("_embeds.pt" if args.field == "caption" else f"_{args.field}_embeds.pt")
        torch.save({"embeds": embeds, "captions": caps, "field": args.field, "max_len": MAX_LEN}, out + ".tmp")
        os.replace(out + ".tmp", out)
        n = [e.shape[0] for e in embeds.values()]
        print(f"{out}: {len(embeds)} captions, tokens min/mean/max {min(n)}/{sum(n) / len(n):.1f}/{max(n)}",
              flush=True)


if __name__ == "__main__":
    main()
