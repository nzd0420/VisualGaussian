#!/usr/bin/env python3
"""Draws Darkroom Backend's icon and writes it beside this file as darkroom.ico.

    python launcher/make_icon.py [a PNG to look at]

A dark tile with a few Gaussians on it, in the colours of the backend's own page
(viewer/dashboard.html): the thing the program makes, on the dark it is named for. The
sizes Windows asks for are each drawn on their own, the small ones with fewer and broader
Gaussians, not one picture shrunk: at 16 pixels there is room for a glow and little else.

The workflow gives the exe this icon, and the program's windows wear it
(darkroom_backend.py: window). Needs numpy and Pillow.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

MINT, AQUA, BLUE, PALE = (0.42, 0.95, 0.74), (0.16, 0.74, 0.96), (0.36, 0.45, 1.0), (0.95, 1.0, 0.98)

# Each: centre x, y, breadth along and across, turn in degrees, colour, strength, and
# how flat it is on top (1: the bell itself; more: a shape with a soft edge). The tile
# reaches from -1 to 1 either way; y is down.
FULL = [
    (0.00, 0.04, 0.60, 0.60, 0, MINT, 0.12, 1.0),        # the glow they sit in
    (-0.13, 0.08, 0.60, 0.250, 34, MINT, 0.88, 2.6),
    (0.17, -0.12, 0.54, 0.215, 112, AQUA, 0.84, 2.6),
    (0.07, 0.27, 0.45, 0.165, -12, BLUE, 0.84, 2.6),
    (0.03, 0.03, 0.12, 0.12, 0, PALE, 0.90, 1.3),        # where they lie over each other
    (0.57, -0.55, 0.085, 0.056, 30, MINT, 0.90, 2.0),    # and a few on their own
    (-0.60, 0.52, 0.070, 0.046, 110, AQUA, 0.85, 2.0),
    (0.60, 0.55, 0.045, 0.045, 0, PALE, 0.70, 2.0),
    (-0.55, -0.55, 0.040, 0.040, 0, MINT, 0.60, 2.0),
]
SMALL = [
    (0.00, 0.04, 0.60, 0.60, 0, MINT, 0.14, 1.0),
    (-0.12, 0.08, 0.64, 0.30, 34, MINT, 0.92, 2.6),
    (0.18, -0.10, 0.58, 0.27, 112, AQUA, 0.88, 2.6),
    (0.05, 0.03, 0.17, 0.17, 0, PALE, 0.90, 1.3),
]


def draw(size: int, over: int = 4) -> Image.Image:
    """The icon at `size` pixels, drawn `over` times larger and brought down."""
    n = size * over
    axis = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    x, y = np.meshgrid(axis, axis)

    # The tile: a square with rounded corners, a little in from the edge of the picture.
    half, corner = (0.94, 0.42) if size >= 48 else (0.98, 0.40)
    qx, qy = np.abs(x) - (half - corner), np.abs(y) - (half - corner)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - corner
    pixel = 2.0 / n
    alpha = np.clip(0.5 - outside / pixel, 0.0, 1.0)

    # Dark, a little lighter towards the top and the middle.
    shade = 0.062 + 0.050 * np.exp(-((x * x) + (y + 0.35) ** 2) / 1.1)
    colour = np.stack([shade * 0.92, shade * 1.0, shade * 1.10], axis=-1)

    for cx, cy, along, across, turn, tint, strength, flat in (FULL if size >= 48 else SMALL):
        a = np.radians(turn)
        u = (x - cx) * np.cos(a) + (y - cy) * np.sin(a)
        v = -(x - cx) * np.sin(a) + (y - cy) * np.cos(a)
        bell = strength * np.exp(-0.5 * ((u / along) ** 2 + (v / across) ** 2) ** flat)
        # Light on light: each adds what the ones under it leave room for.
        colour = 1.0 - (1.0 - colour) * (1.0 - bell[..., None] * np.array(tint))

    if size >= 48:  # a hairline round the edge, which a dark tile on a dark desktop needs
        rim = np.clip(1.0 - np.abs(outside + 0.012) / 0.012, 0.0, 1.0) * 0.16
        colour = colour + rim[..., None] * (1.0 - colour)
    else:
        rim = np.clip(1.0 - np.abs(outside + 0.03) / 0.03, 0.0, 1.0) * 0.20
        colour = colour + rim[..., None] * (1.0 - colour)

    picture = np.concatenate([np.clip(colour, 0.0, 1.0), alpha[..., None]], axis=-1)
    image = Image.fromarray((picture * 255.0 + 0.5).astype(np.uint8), "RGBA")
    return image.resize((size, size), Image.LANCZOS)


def sheet(icons: dict) -> Image.Image:
    """Every size side by side on a dark and on a light ground, to look at."""
    width = sum(size + 24 for size in icons) + 24
    height = max(icons) + 48
    page = Image.new("RGBA", (width, height * 2), (32, 32, 32, 255))
    page.paste((243, 243, 243, 255), (0, height, width, height * 2))
    for row in range(2):
        left = 24
        for size in sorted(icons, reverse=True):
            page.alpha_composite(icons[size], (left, row * height + (height - size) // 2))
            left += size + 24
    return page


def main():
    icons = {size: draw(size) for size in SIZES}
    largest = icons[max(SIZES)]
    largest.save(HERE / "darkroom.ico", format="ICO", sizes=[(size, size) for size in SIZES],
                 append_images=[icons[size] for size in SIZES if size != max(SIZES)])
    print(f"wrote {HERE / 'darkroom.ico'}: {', '.join(str(size) for size in SIZES)} pixels")
    if len(sys.argv) > 1:
        sheet(icons).save(sys.argv[1])
        print(f"and {sys.argv[1]}, to look at")


if __name__ == "__main__":
    main()
