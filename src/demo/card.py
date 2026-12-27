"""Specimen identity card of an invented country, for the web demo only.

"Ardenya" does not exist. The layout, emblem, colours and number formats are our own and follow no real
document, and every card carries the words ORNEK / SPECIMEN. The cards are used to show how the method
behaves in a presentation. They are never used for a reported result (docs/decisions.md, 2026-12-27).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
W, H = 1500, 946          # ID-1 proportions
S = 2                     # the background is drawn at twice the size and reduced once
INK = (28, 34, 44)
LABEL = (52, 92, 104)
TEAL = (18, 96, 112)
CORNER = 48

PHOTO = (70, 236, 440, 712)
GHOST = (1236, 560, 1410, 784)
SIGNATURE = (70, 752)
# field: (label, x, baseline of the label, font size of the value)
TEXT_FIELDS = {
    "surname": ("Soyadı / Surname", 500, 236, 50),
    "given_name": ("Adı / Given name", 500, 346, 50),
    "birth_date": ("Doğum tarihi / Date of birth", 500, 456, 44),
    "sex": ("Cinsiyet / Sex", 900, 456, 44),
    "document_no": ("Belge no / Document no", 500, 566, 44),
    "nationality": ("Uyruğu / Nationality", 900, 566, 44),
    "expiry_date": ("Son geçerlilik / Valid until", 500, 676, 44),
    "identity_no": ("Kimlik no / Identity no", 900, 236, 50),
}
# widest box a value may fill, used as the field region of the model: x0, y0, x1, y1
FIELD_BOXES = {
    "photo": PHOTO,
    "surname": (490, 244, 880, 304),
    "given_name": (490, 354, 880, 414),
    "birth_date": (490, 463, 800, 519),
    "sex": (890, 463, 1010, 519),
    "document_no": (490, 573, 830, 629),
    "nationality": (890, 573, 1210, 629),
    "expiry_date": (490, 683, 800, 739),
    "identity_no": (890, 244, 1290, 304),
    "ghost_photo": GHOST,
}


@lru_cache(maxsize=None)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Inter-{name}.otf"), size)


def value_position(field: str) -> tuple[int, int]:
    """Left end and vertical middle of the printed value."""
    box = FIELD_BOXES[field]
    return TEXT_FIELDS[field][1], (box[1] + box[3]) // 2


def _curve(draw, xs, ys, color):
    draw.line([(x * S, y * S) for x, y in zip(xs, ys)], fill=color, width=2, joint="curve")


@lru_cache(maxsize=1)
def background() -> Image.Image:
    """Everything that is printed identically on every card."""
    x = np.linspace(0, 1, W * S)[None, :, None]
    y = np.linspace(0, 1, H * S)[:, None, None]
    left, right, low = np.array([222, 238, 236.0]), np.array([246, 236, 216.0]), np.array([208, 226, 236.0])
    t = np.clip(0.75 * x + 0.35 * y, 0, 1)
    base = left * (1 - t) + right * t
    base = base * (1 - 0.45 * y ** 2) + low * 0.45 * y ** 2
    image = Image.fromarray(base.astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")

    # wave bands across the card and a rosette on the right
    xs = np.linspace(0, W, 400)
    for i in range(46):
        p = i * 0.09
        _curve(draw, xs, 315 + i * 9 + 62 * np.sin(xs / 210 + p) + 26 * np.sin(xs / 83 - 2 * p), (30, 120, 134, 58))
    for i in range(30):
        p = i * 0.12
        _curve(draw, xs, 300 + i * 15 + 90 * np.sin(xs / 330 - p) + 18 * np.sin(xs / 61 + p), (190, 132, 62, 44))
    a = np.linspace(0, 2 * math.pi, 1400)
    for k in range(9):
        r = 118 + 9 * k + (26 + 3 * k) * np.sin(12 * a + k * 0.35)
        _curve(draw, 1210 + r * np.cos(a), 470 + r * np.sin(a), (20, 104, 120, 60))
    for k in range(6):
        r = 62 + 7 * k + 12 * np.sin(18 * a - k * 0.5)
        _curve(draw, 1210 + r * np.cos(a), 470 + r * np.sin(a), (188, 120, 48, 66))

    # header
    draw.rectangle([0, 0, W * S, 132 * S], fill=(*TEAL, 255))
    for i in range(16):
        _curve(draw, xs, 66 + 34 * np.sin(xs / 170 + i * 0.16) + (i - 8) * 3, (255, 255, 255, 26))
    draw.rectangle([0, 132 * S, W * S, 140 * S], fill=(204, 146, 66, 255))

    # emblem: a sun behind three peaks, an invented sign
    cx, cy = 118, 66
    draw.ellipse([(cx - 46) * S, (cy - 46) * S, (cx + 46) * S, (cy + 46) * S], outline=(255, 255, 255, 255), width=5)
    draw.ellipse([(cx - 17) * S, (cy - 29) * S, (cx + 17) * S, (cy + 5) * S], fill=(238, 184, 96, 255))
    for dx, top, half in [(-19, 2, 19), (19, 2, 19), (0, -9, 24)]:
        draw.polygon([((cx + dx - half) * S, (cy + 25) * S), ((cx + dx) * S, (cy + top) * S),
                      ((cx + dx + half) * S, (cy + 25) * S)], fill=(255, 255, 255, 255), outline=(*TEAL, 255))

    def text(x, y, value, name, size, color, anchor="la"):
        draw.text((x * S, y * S), value, font=font(name, size * S), fill=color, anchor=anchor)

    white, pale = (255, 255, 255, 255), (214, 234, 236, 255)
    text(196, 30, "ARDENYA CUMHURİYETİ", "Bold", 41, white)
    text(197, 83, "REPUBLIC OF ARDENYA", "Medium", 23, pale)
    text(W - 60, 34, "KİMLİK KARTI", "Bold", 35, white, "ra")
    text(W - 60, 84, "IDENTITY CARD", "Medium", 22, pale, "ra")
    for label, x0, y0, _ in TEXT_FIELDS.values():
        text(x0, y0, label, "Medium", 20, (*LABEL, 255), "ls")
    text(70, 746, "İmza / Signature", "Medium", 18, (*LABEL, 255), "ls")
    draw.line([(500 * S, 812 * S), (1180 * S, 812 * S)], fill=(*TEAL, 120), width=2)
    text(500, 822, "ÖRNEK  ·  SPECIMEN", "Bold", 30, (178, 60, 48, 255))
    text(500, 864, "Kurgusal belge, resmî geçerliliği yoktur / Fictional document, not valid", "Medium", 17, (*LABEL, 255))
    text(0, 918, "ARDENYA · ÖRNEK · SPECIMEN · " * 12, "Medium", 12, (*TEAL, 150))
    draw.rectangle([(PHOTO[0] - 4) * S, (PHOTO[1] - 4) * S, (PHOTO[2] + 4) * S, (PHOTO[3] + 4) * S],
                   fill=(255, 255, 255, 235), outline=(*TEAL, 170), width=3)
    return image.resize((W, H), Image.LANCZOS)


def fit_photo(face: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Crop to the proportions of the box and resize."""
    w, h = box[2] - box[0], box[3] - box[1]
    scale = max(w / face.width, h / face.height)
    face = face.convert("RGB").resize((math.ceil(face.width * scale), math.ceil(face.height * scale)), Image.LANCZOS)
    x = (face.width - w) // 2
    return face.crop((x, 0, x + w, h))


def _signature(rng: np.random.Generator) -> np.ndarray:
    """A random pen stroke."""
    n = rng.integers(6, 10)
    px = np.linspace(20, 300, n) + rng.normal(0, 16, n)
    py = 50 + rng.normal(0, 24, n) * np.linspace(1.2, 0.5, n)
    t = np.linspace(0, n - 1, 300)
    loop = rng.uniform(8, 15)
    x = np.interp(t, range(n), px) + loop * np.sin(t * rng.uniform(4.5, 6.5))
    y = np.interp(t, range(n), py) + loop * np.cos(t * rng.uniform(4.5, 6.5))
    kernel = np.ones(9) / 9
    return np.stack([np.convolve(x, kernel, "valid"), np.convolve(y, kernel, "valid")], axis=1)


def render(person: dict, face: Image.Image, seed: int) -> Image.Image:
    """The card as it would leave the printer."""
    card = background().copy()
    card.paste(fit_photo(face, PHOTO), PHOTO[:2])
    ghost = fit_photo(face, GHOST).convert("L")
    tinted = Image.merge("RGB", [ghost.point(lambda v, c=c: int(c + (255 - c) * v / 255)) for c in (40, 84, 98)])
    mask = Image.new("L", ghost.size, 0)
    ImageDraw.Draw(mask).ellipse([4, 4, ghost.width - 5, ghost.height - 5], fill=140)
    card.paste(tinted, GHOST[:2], mask.filter(ImageFilter.GaussianBlur(7)))
    draw = ImageDraw.Draw(card)
    for field, (_, _, _, size) in TEXT_FIELDS.items():
        draw.text(value_position(field), person[field], font=font("Bold", size), fill=INK, anchor="lm")
    stroke = _signature(np.random.default_rng(seed)) + np.array(SIGNATURE) + [20, 0]
    pen = Image.new("L", (W * S, 160 * S), 0)  # drawn large and reduced, for smooth edges
    ImageDraw.Draw(pen).line([(x * S, (y - 730) * S) for x, y in stroke], fill=235, width=7, joint="curve")
    pen = pen.resize((W, 160), Image.LANCZOS)
    card.paste(Image.new("RGB", pen.size, (30, 40, 96)), (0, 730), pen)
    return card
