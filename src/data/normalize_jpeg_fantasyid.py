"""Give genuine and manipulated FantasyID images the same JPEG compression history.

Original files: genuine captures and digital_3 attacks are stored at high JPEG quality
(luminance table sums 369 or 463), while digital_1, digital_2, facedancer and textdiffuser
attacks were re-saved at quality 75, 4:2:0 (the Pillow default). A classifier, or an anomaly
model fitted on genuine images, could separate most attacks from genuine images by their
compression alone (the same shortcut as in SIDTD, see docs/decisions.md).

data/fantasyid_eq: every image ends with exactly three quality-75 compressions. Images that are
already at quality 75 are re-encoded twice, all others three times. Remaining difference:
digital_3 attacks have one extra high-quality save before the quality-75 steps.
"""
from __future__ import annotations

import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "fantasyid" / "FantasyID"
DST = ROOT / "data" / "fantasyid_eq"
TARGET_Q75_STEPS = 3


def _encode_q75(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=75, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _buffer_q75() -> io.BytesIO:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (128, 128, 128)).save(buffer, "JPEG", quality=75, subsampling=2)
    buffer.seek(0)
    return buffer


Q75_TABLES = {k: list(v) for k, v in Image.open(_buffer_q75()).quantization.items()}


def is_q75(image: Image.Image) -> bool:
    tables = getattr(image, "quantization", None) or {}
    return {k: list(v) for k, v in tables.items()} == Q75_TABLES


def process(rel: str) -> int:
    """Write the equalized copy of one image; return the number of quality-75 encodes applied."""
    src, dst = SRC / rel, DST / rel
    if dst.exists():
        return 0
    image = Image.open(src)
    steps = TARGET_Q75_STEPS - 1 if is_q75(image) else TARGET_Q75_STEPS
    image = image.convert("RGB")
    for _ in range(steps - 1):
        image = _encode_q75(image)
    dst.parent.mkdir(parents=True, exist_ok=True)
    image.save(dst, "JPEG", quality=75, subsampling=2)
    return steps


def main() -> None:
    files = sorted(str(p.relative_to(SRC)) for split in ("train", "test") for p in (SRC / split).rglob("*.jpg"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        steps = list(pool.map(process, files, chunksize=8))
    print(f"{len(files)} images in {DST.relative_to(ROOT)}: "
          f"{steps.count(3)} re-encoded three times, {steps.count(2)} twice (already quality 75), "
          f"{steps.count(0)} already present")


if __name__ == "__main__":
    main()
