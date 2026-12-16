"""TruFor (Guillaro et al., CVPR 2023) on FantasyID under this project's protocol (docs/decisions.md, 2026-12-16).

TruFor is the strongest baseline of the FantasyID paper (Korshunov et al., IJCB 2025), used there as
released, without training on FantasyID, on images as distributed. Here it is run the same way (released
weights, no tuning, full resolution, its own image-level integrity score), on the same images and folds as
the other models, in two conditions:
- equal: data/fantasyid_eq, the equalized JPEG history all models of this project are evaluated on;
- raw: the images as distributed, as in the FantasyID paper.
The difference between the two shows how much of TruFor's score comes from the compression difference
between genuine and manipulated files.

Memory: TruFor's SegFormer attention builds the full query-key matrix, about 10 GB for one 3200x1970
image. The attention is computed here in chunks of queries instead (chunked_attention), which gives the same
result (each query's softmax is independent of the others) with a fraction of the memory; the weights and every
other step are TruFor's own.

Setup (once): bash scripts/setup_trufor.sh (clones the code into external/TruFor, downloads the weights).
Output: results/fantasyid/trufor/<jpeg>/scores.csv (one row per image; restartable, done images are skipped).
--limit N scores only the first N images (timing check; the rows are kept and reused).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.datasets import FANTASY_JPEG_DIRS
from src.data.fantasyid_protocol import fantasyid_eval_index

ROOT = Path(__file__).resolve().parents[2]
TRUFOR_DIR = ROOT / "external" / "TruFor" / "TruFor_train_test"
WEIGHTS = TRUFOR_DIR / "pretrained_models" / "trufor.pth.tar"
COLUMNS = ["image_path", "card_id", "template", "attack", "device", "label", "fold", "eval_fold"]


QUERY_CHUNK = 8192


def chunked_attention(self, x, H, W):
    """TruFor's Attention.forward with the softmax(QK^T)V product computed over chunks of queries."""
    B, N, C = x.shape
    q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
    if self.sr_ratio > 1:
        x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
        x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
        x_ = self.norm(x_)
        kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    else:
        kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]
    out = torch.empty_like(q)
    for i in range(0, N, QUERY_CHUNK):
        attn = (q[:, :, i:i + QUERY_CHUNK] @ k.transpose(-2, -1)) * self.scale
        out[:, :, i:i + QUERY_CHUNK] = attn.softmax(dim=-1) @ v
    x = out.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


def load_trufor(device: torch.device, weights: Path = WEIGHTS) -> torch.nn.Module:
    sys.path.insert(0, str(TRUFOR_DIR))
    from lib.config import config
    from lib.models.cmx.encoders import dual_segformer
    from lib.utils import get_model
    dual_segformer.Attention.forward = chunked_attention
    config.defrost()
    config.merge_from_file(str(TRUFOR_DIR / "lib" / "config" / "trufor_ph3.yaml"))
    config.merge_from_list(["TEST.MODEL_FILE", str(weights)])
    config.freeze()
    model = get_model(config)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def integrity_score(model: torch.nn.Module, path: Path, device: torch.device) -> float:
    """TruFor's image-level score in [0, 1], with the input scaling of its test code (uint8 / 256)."""
    rgb = np.array(Image.open(path).convert("RGB"))
    x = torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float)[None] / 256.0
    _, _, det, _ = model(x.to(device), save_np=False)
    return float(torch.sigmoid(det).item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jpeg", choices=["equal", "raw"], default="equal")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: mps if available)")
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    out = ROOT / "results" / "fantasyid" / "trufor" / args.jpeg
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scores.csv"
    done = set(pd.read_csv(path)["image_path"]) if path.exists() else set()

    index = fantasyid_eval_index()
    todo = index[~index["image_path"].isin(done)]
    if args.limit is not None:
        todo = todo.head(max(args.limit - len(done), 0))
    print(f"{len(done)} images done, {len(todo)} to score on {device}", flush=True)
    if todo.empty:
        return
    model = load_trufor(device)
    root = FANTASY_JPEG_DIRS[args.jpeg]
    start = time.time()
    with path.open("a") as f:
        if not done:
            f.write(",".join(COLUMNS + ["score"]) + "\n")
        for i, row in enumerate(todo.itertuples(index=False), 1):
            score = integrity_score(model, root / row.image_path, device)
            f.write(",".join(str(getattr(row, c)) for c in COLUMNS) + f",{score:.6f}\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                rate = (time.time() - start) / i
                print(f"{i}/{len(todo)}  {rate:.1f} s/image, about {rate * (len(todo) - i) / 3600:.1f} h left",
                      flush=True)


if __name__ == "__main__":
    main()
