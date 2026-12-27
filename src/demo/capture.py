"""Simulated smartphone capture of a demo card, and digital edits of the captured image.

The capture is a simulation: light, white balance, blur, noise and a small error of the rectification.
It is not a substitute for real photographs, so nothing measured on these images is reported as a result.
The edits imitate the two common digital attacks: erase and retype a value, and replace the photo.
Both are applied to the captured image, as an attacker with a photo of a card would do.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.demo.card import CORNER, FIELD_BOXES, FONTS, H, TEXT_FIELDS, W, fit_photo, value_position

EDIT_COLOR = (24, 24, 28)


def capture(card: Image.Image, seed: int) -> Image.Image:
    """The card as photographed and rectified; same size and geometry as the card."""
    rng = np.random.default_rng(seed)
    image = np.asarray(card, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx, yy = xx / W, yy / H

    # surface under the card, visible at the rounded corners
    mask = Image.new("L", (W * 2, H * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W * 2 - 1, H * 2 - 1], CORNER * 2, fill=255)
    mask = np.asarray(mask.resize((W, H), Image.LANCZOS), dtype=np.float32)[..., None] / 255
    table = np.array([0.30, 0.25, 0.21]) * rng.uniform(0.7, 1.3) + rng.normal(0, 0.012, (H, W, 1))
    image = image * mask + table.astype(np.float32) * (1 - mask)

    # uneven light, a soft reflection, exposure and white balance
    angle = rng.uniform(0, 2 * np.pi)
    slope = np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5)
    light = 1 + rng.uniform(0.08, 0.24) * slope
    cx, cy, r = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.25, 0.5)
    glare = rng.uniform(0.02, 0.09) * np.exp(-((xx - cx) ** 2 + ((yy - cy) * H / W) ** 2) / (2 * (r / 2) ** 2))
    gains = np.array([1 + rng.uniform(-0.05, 0.07), 1.0, 1 + rng.uniform(-0.09, 0.05)], dtype=np.float32)
    image = (image * light[..., None] + glare[..., None]) * gains * rng.uniform(0.84, 0.99)

    # rectification error of a few pixels, lens blur, sensor noise
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    matrix = cv2.getPerspectiveTransform(corners, corners + rng.uniform(-3, 3, (4, 2)).astype(np.float32))
    image = cv2.warpPerspective(image.astype(np.float32), matrix, (W, H), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.9, 1.5))
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), 0.8)
    image = image + grain * rng.uniform(0.012, 0.022)
    return Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))


def retype(image: Image.Image, field: str, value: str) -> Image.Image:
    """Erase the value of a field by inpainting and type another one in its place.

    The forger does not have the typeface of the card and uses a common one that looks similar (Liberation
    Sans, the metric twin of Arial). The new text is as sharp as an image editor writes it.
    """
    size = TEXT_FIELDS[field][3]
    x0, y0, x1, y1 = FIELD_BOXES[field]
    array = np.asarray(image).copy()
    window = (slice(y0 - 4, y1 - 2), slice(x0, x1))  # reaches the dot of a capital I with dot
    gray = cv2.cvtColor(array[window], cv2.COLOR_RGB2GRAY)
    ink = (gray < np.percentile(gray, 85) * 0.72).astype(np.uint8) * 255
    erase = np.zeros(array.shape[:2], np.uint8)
    erase[window] = cv2.dilate(ink, np.ones((11, 11), np.uint8))
    edited = Image.fromarray(cv2.inpaint(array, erase, 7, cv2.INPAINT_TELEA))
    typeface = ImageFont.truetype(str(FONTS / "LiberationSans-Bold.ttf"), size)
    ImageDraw.Draw(edited).text(value_position(field), value, font=typeface, fill=EDIT_COLOR, anchor="lm")
    return edited


def replace_photo(image: Image.Image, face: Image.Image) -> Image.Image:
    """Paste another person's portrait over the photo, matched to the brightness of the original."""
    x0, y0, x1, y1 = FIELD_BOXES["photo"]
    old = np.asarray(image.crop((x0, y0, x1, y1)), dtype=np.float32)
    new = np.asarray(fit_photo(face, (x0, y0, x1, y1)), dtype=np.float32)
    new = np.clip(new * (np.percentile(old, 90) / np.percentile(new, 90)), 0, 255).astype(np.uint8)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rectangle([x0 + 2, y0 + 2, x1 - 3, y1 - 3], fill=255)
    layer = image.copy()
    layer.paste(Image.fromarray(new), (x0, y0))
    return Image.composite(layer, image, mask.filter(ImageFilter.GaussianBlur(1.0)))
