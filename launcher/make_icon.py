#!/usr/bin/env python3
"""Draws Darkroom's icon: for Darkroom Backend, beside this file as darkroom.ico, and for
the headset app, as the pictures in app/Assets/Darkroom/Icon.

    python launcher/make_icon.py [a PNG to look at]

A dark tile with a few Gaussians on it, in the colours of the backend's own page
(viewer/dashboard.html): the thing the program makes, on the dark it is named for.

For the exe, the sizes Windows asks for are each drawn on their own, the small ones with
fewer and broader Gaussians, not one picture shrunk: at 16 pixels there is room for a
glow and little else. The workflow gives the exe this icon, and the program's windows
wear it (darkroom_backend.py: window).

For the app, Android wants the icon whole (icon.png) and in layers that it cuts to a
shape of its own: icon-back.png, the dark, to the edge; icon-front.png, the Gaussians
alone, within the middle that is never cut away; and icon-mono.png, their outline in
one colour, for a launcher that tints its icons. ProjectSetup.cs gives them to the
build. Needs numpy and Pillow.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "app" / "Assets" / "Darkroom" / "Icon"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

MINT, AQUA, BLUE, PALE = (0.42, 0.95, 0.74), (0.16, 0.74, 0.96), (0.36, 0.45, 1.0), (0.95, 1.0, 0.98)

# Each: centre x, y, breadth along and across, turn in degrees, colour, strength, and
# how flat it is on top (1: the bell itself; more: a shape with a soft edge). The
# picture reaches from -1 to 1 either way; y is down.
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


def grid(size: int, over: int):
    n = size * over
    axis = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    return np.meshgrid(axis, axis)


def ground(x, y):
    """The dark, a little lighter towards the top and the middle."""
    shade = 0.062 + 0.050 * np.exp(-((x * x) + (y + 0.35) ** 2) / 1.1)
    return np.stack([shade * 0.92, shade * 1.0, shade * 1.10], axis=-1)


def lit(colour, x, y, blobs, scale: float = 1.0):
    """`colour` with the Gaussians on it, light on light: each adds what those under it
    leave room for. `scale` draws them that much smaller, about the middle."""
    for cx, cy, along, across, turn, tint, strength, flat in blobs:
        a = np.radians(turn)
        dx, dy = x / scale - cx, y / scale - cy
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        bell = strength * np.exp(-0.5 * ((u / along) ** 2 + (v / across) ** 2) ** flat)
        colour = 1.0 - (1.0 - colour) * (1.0 - bell[..., None] * np.array(tint))
    return colour


def picture(colour, alpha, size: int) -> Image.Image:
    rgba = np.concatenate([np.clip(colour, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)[..., None]], axis=-1)
    return Image.fromarray((rgba * 255.0 + 0.5).astype(np.uint8), "RGBA").resize((size, size), Image.LANCZOS)


def draw(size: int, over: int = 4) -> Image.Image:
    """The icon whole, at `size` pixels, drawn `over` times larger and brought down."""
    x, y = grid(size, over)
    # The tile: a square with rounded corners, a little in from the edge of the picture.
    half, corner = (0.94, 0.42) if size >= 48 else (0.98, 0.40)
    qx, qy = np.abs(x) - (half - corner), np.abs(y) - (half - corner)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - corner
    alpha = 0.5 - outside / (2.0 / (size * over))
    colour = lit(ground(x, y), x, y, FULL if size >= 48 else SMALL)
    # A hairline round the edge, which a dark tile on a dark desktop needs.
    width, strength = (0.012, 0.16) if size >= 48 else (0.03, 0.20)
    rim = np.clip(1.0 - np.abs(outside + width) / width, 0.0, 1.0) * strength
    return picture(colour + rim[..., None] * (1.0 - colour), alpha, size)


def back(size: int, over: int = 2) -> Image.Image:
    """The app's icon, the layer behind: the dark alone, to the edge."""
    x, y = grid(size, over)
    return picture(ground(x * 0.6, y * 0.6), np.ones_like(x), size)


def front(size: int, over: int = 4, within: float = 0.60) -> Image.Image:
    """The app's icon, the layer in front: the Gaussians alone, as light with nothing
    behind it, in the middle `within` of the picture, which no launcher's shape cuts."""
    x, y = grid(size, over)
    light = lit(np.zeros(x.shape + (3,)), x, y, FULL[1:], within)
    alpha = light.max(axis=-1)
    return picture(light / np.maximum(alpha, 1e-6)[..., None], alpha, size)


def sheet(icons: dict, extra: list) -> Image.Image:
    """Every size side by side on a dark and on a light ground, to look at; then the
    app's layers, and those laid on each other and cut round as a launcher would."""
    width = sum(size + 24 for size in icons) + 24
    height = max(icons) + 48
    page = Image.new("RGBA", (max(width, 24 + sum(image.width + 24 for image in extra)), height * 3), (32, 32, 32, 255))
    page.paste((243, 243, 243, 255), (0, height, page.width, height * 2))
    for row in range(2):
        left = 24
        for size in sorted(icons, reverse=True):
            page.alpha_composite(icons[size], (left, row * height + (height - size) // 2))
            left += size + 24
    left = 24
    for image in extra:
        page.alpha_composite(image, (left, 2 * height + (height - image.height) // 2))
        left += image.width + 24
    return page


def main():
    icons = {size: draw(size) for size in SIZES}
    largest = icons[max(SIZES)]
    largest.save(HERE / "darkroom.ico", format="ICO", sizes=[(size, size) for size in SIZES],
                 append_images=[icons[size] for size in SIZES if size != max(SIZES)])
    print(f"wrote {HERE / 'darkroom.ico'}: {', '.join(str(size) for size in SIZES)} pixels")

    APP.mkdir(parents=True, exist_ok=True)
    whole, behind, before = draw(512), back(432), front(432)
    whole.save(APP / "icon.png")
    behind.save(APP / "icon-back.png")
    before.save(APP / "icon-front.png")
    # The same shape in white, as strong as the layer in front is anywhere bright.
    outline = Image.new("RGBA", before.size, (255, 255, 255, 255))
    outline.putalpha(before.getchannel("A").point(lambda value: min(255, int(value * 1.6))))
    outline.save(APP / "icon-mono.png")
    print(f"wrote {APP}: icon.png, icon-back.png, icon-front.png, icon-mono.png")

    if len(sys.argv) > 1:
        # The two layers as Android shows them: laid on each other, the middle two thirds, cut round.
        laid = Image.alpha_composite(behind, before).crop((72, 72, 360, 360)).resize((256, 256), Image.LANCZOS)
        axis = (np.arange(256) + 0.5) / 128.0 - 1.0
        round_ = (np.hypot(*np.meshgrid(axis, axis)) < 1.0).astype(np.uint8) * 255
        cut = laid.copy()
        cut.putalpha(Image.fromarray(round_, "L"))
        sheet(icons, [whole.resize((256, 256), Image.LANCZOS), behind.resize((256, 256), Image.LANCZOS),
                      before.resize((256, 256), Image.LANCZOS), cut]).save(sys.argv[1])
        print(f"and {sys.argv[1]}, to look at")


if __name__ == "__main__":
    main()
