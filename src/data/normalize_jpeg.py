"""Give genuine and forged SIDTD templates the same JPEG compression history.

Original files: genuine templates are stored at JPEG quality 92 (4:4:4), forged ones at
quality 75 (4:2:0, the Pillow default). A classifier can separate them from the compression
alone.

Step 1, data/sidtd_q75: every image re-encoded once at quality 75, 4:2:0. Genuine images are
then compressed at 75 once, forged images twice (saved at 75 when forged, re-encoded again).
The control experiment (src/experiments/jpeg_control.py) showed that single and double
compression can still be told apart (test AUROC 0.65), so this copy is kept only for that
control and for reproducing earlier results.

Step 2, data/sidtd_q75x2 (used by all experiments): genuine images from step 1 re-encoded
once more, forged images copied unchanged from step 1. Both classes are now compressed at
quality 75 exactly twice; the only difference between them is the forgery.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "sidtd"
Q75 = ROOT / "data" / "sidtd_q75"
Q75X2 = ROOT / "data" / "sidtd_q75x2"


def save_q75(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").save(dst, "JPEG", quality=75, subsampling=2)


def main() -> None:
    files = sorted((SRC / "templates" / "Images").rglob("*.jpg"))
    for src in files:
        dst = Q75 / src.relative_to(SRC)
        if not dst.exists():
            save_q75(src, dst)
    print(f"Step 1: {len(files)} images in {Q75.relative_to(ROOT)}")

    n_reencoded = n_copied = 0
    for src in sorted((Q75 / "templates" / "Images").rglob("*.jpg")):
        dst = Q75X2 / src.relative_to(Q75)
        if dst.exists():
            continue
        if src.parent.name == "reals":
            save_q75(src, dst)
            n_reencoded += 1
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            n_copied += 1
    print(f"Step 2: {n_reencoded} genuine images re-encoded, {n_copied} forged images copied "
          f"into {Q75X2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
