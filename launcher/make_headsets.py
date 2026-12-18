#!/usr/bin/env python3
"""Puts together the picture of the two headsets on the home page of Darkroom Backend's
window: headsets.png, beside this file.

    python launcher/make_headsets.py <Meta's picture of Quest 3> <PICO's picture of Space Pro>

It is made from the two makers' own product pictures, which are theirs and are not in the
repository (THIRD_PARTY_NOTICES.md says where each is from):

  Quest 3          "Right quarter view of Meta Quest 3 512GB" on meta.com's page for it,
                   which has no background of its own.
  PICO Space Pro   the headset in the picture of its split design (split.*.webp) on
                   picoxr.com/cn/products/pico-space-pro. It stands on a dark floor before a
                   dark backdrop there, and is cut out here: the backdrop is fitted as a
                   smooth surface and whatever differs from it, or is woven where the
                   backdrop is plain, is the headset; round its lower half, where the
                   colours do not tell the two apart, its outline is given (OUTLINE).

Quest 3 is set upper left and Space Pro lower right and nearer, each turned a little,
with a shadow under each. The picture has no background: the window lays it on its card.
The file holds it several times side by side, once at each width in WIDTHS, brought down
here with a good filter, and the window takes the one that suits the screen's scale
(ui.py: one_of), which costs it nothing when it opens. Needs numpy, scipy and Pillow.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

HERE = Path(__file__).resolve().parent
WIDE, HIGH = 1120, 700
WIDTHS = (300, 375, 450, 600)  # for a screen at 100%, 125%, 150% and 200%; darkroom_backend.py has the same
ACROSS, DOWN = 25, 16          # the picture's shape, at every width

# Space Pro's outline from where its strap ends down, in the part of PICO's picture that is
# worked on (1700 by 880 of a picture 2920 across), read off that picture enlarged and
# brightened. Above it the colours tell headset from backdrop well; down here the backdrop
# is lit by the headset and the floor is as dark as the glass, so the shape is given:
# down the right strap and arm, round the two lobes of the goggles, up the left arm and strap.
OUTLINE = [(0, 0), (1700, 0), (1700, 430), (1372, 430), (1362, 470), (1360, 505), (1353, 532), (1341, 556), (1321, 573),
           (1300, 584), (1266, 597), (1239, 607), (1234, 610), (1233, 628), (1227, 652), (1216, 677), (1201, 702),
           (1183, 724), (1150, 739), (1095, 757), (1020, 768), (949, 757), (899, 732), (862, 706), (825, 693),
           (788, 706), (750, 732), (701, 757), (630, 768), (555, 757), (493, 730), (455, 697), (442, 673),
           (432, 649), (426, 626), (423, 602), (395, 594), (365, 586), (345, 578), (330, 562), (321, 522),
           (318, 480), (320, 430), (0, 430)]


def trimmed(picture: Image.Image) -> Image.Image:
    return picture.crop(picture.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox())


def space_pro(path) -> Image.Image:
    """The headset alone, out of PICO's picture of it on a floor before a backdrop."""
    whole = Image.open(path).convert("RGB")
    scale = whole.width / 2920
    part = whole.crop(tuple(round(v * scale) for v in (0, 120, 1700, 1000)))
    seen = np.asarray(part).astype(np.float32)
    high, wide, _ = seen.shape
    yy, xx = np.mgrid[0:high, 0:wide].astype(np.float32)
    backdrop = np.zeros((high, wide), bool)  # where there is certainly nothing else
    backdrop[:, :round(150 * scale)] = True
    backdrop[:round(70 * scale), :] = True
    backdrop[:round(330 * scale), wide - round(120 * scale):] = True
    u, v = xx / wide - 0.5, yy / high - 0.5
    terms = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, v ** 3, u * u * v, v ** 4], -1)
    fitted = np.stack([terms @ np.linalg.lstsq(terms[backdrop], seen[..., c][backdrop], rcond=None)[0]
                       for c in range(3)], -1)
    grey = seen.mean(-1)
    woven = np.sqrt(np.maximum(ndimage.uniform_filter(grey ** 2, 7) - ndimage.uniform_filter(grey, 7) ** 2, 0))
    solid = (np.abs(seen - fitted).max(-1) > 14) | (woven > 3.2)
    solid[int(high * 0.872):, :] = False   # the floor
    solid[:, int(wide * 0.807):] = False   # the wire, which runs off the picture
    solid = ndimage.binary_opening(ndimage.binary_fill_holes(ndimage.binary_closing(solid, iterations=6)), iterations=3)
    pieces, count = ndimage.label(solid)
    solid = pieces == 1 + int(np.argmax(ndimage.sum(solid, pieces, range(1, count + 1))))
    solid = ndimage.binary_erosion(ndimage.binary_fill_holes(solid), iterations=2)
    within = Image.new("L", (wide, high), 0)
    ImageDraw.Draw(within).polygon([(x * scale, y * scale) for x, y in OUTLINE], fill=255)
    solid &= np.asarray(within) > 0
    alpha = ndimage.gaussian_filter(solid.astype(np.float32), 1.2)
    return trimmed(Image.fromarray(np.dstack([seen, alpha * 255]).astype(np.uint8), "RGBA"))


def turned(picture: Image.Image, wide: int, nearer: str, by: float, degrees: float) -> Image.Image:
    """The picture `wide` pixels across, seen a little from one side (the side `nearer` the
    eye stays as tall; the other is shorter by the share `by`), and turned by `degrees`."""
    picture = picture.resize((wide, round(picture.height * wide / picture.width)), Image.LANCZOS)
    w, h = picture.size
    far = h * by / 2
    # where each corner goes: upper left, upper right, lower right, lower left
    to = [(0, 0), (w * (1 - by / 2), far), (w * (1 - by / 2), h - far), (0, h)] if nearer == "left" else \
         [(w * by / 2, far), (w, 0), (w, h), (w * by / 2, h - far)]
    rows, wanted = [], []
    for (x, y), (X, Y) in zip(to, [(0, 0), (w, 0), (w, h), (0, h)]):
        rows += [[x, y, 1, 0, 0, 0, -X * x, -X * y], [0, 0, 0, x, y, 1, -Y * x, -Y * y]]
        wanted += [X, Y]
    picture = picture.transform((w, h), Image.PERSPECTIVE, np.linalg.solve(np.array(rows, float), np.array(wanted, float)),
                                Image.BICUBIC)
    return trimmed(picture.rotate(degrees, Image.BICUBIC, expand=True))


def laid(sheet: Image.Image, picture: Image.Image, x: int, y: int, shadow: float = 0.55):
    """The picture on the sheet at x, y, with a soft shadow under it."""
    dark = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
    shade = picture.getchannel("A").point(lambda a: round(a * shadow))
    dark.paste(Image.new("RGBA", picture.size, (0, 0, 0, 255)), (x + 6, y + 26), shade)
    sheet.alpha_composite(dark.filter(ImageFilter.GaussianBlur(20)))
    sheet.alpha_composite(picture, (x, y))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    quest = trimmed(Image.open(sys.argv[1]).convert("RGBA"))
    pico = space_pro(sys.argv[2])
    sheet = Image.new("RGBA", (WIDE, HIGH), (0, 0, 0, 0))
    laid(sheet, turned(quest, 690, "right", 0.0, 9), 8, 6)        # behind, upper left
    laid(sheet, turned(pico, 600, "left", 0.16, -9), 500, 318)    # nearer, lower right
    sheet = trimmed(sheet)
    wide = max(sheet.width, -(-sheet.height * ACROSS // DOWN))
    wide += -wide % ACROSS
    whole = Image.new("RGBA", (wide, wide * DOWN // ACROSS), (0, 0, 0, 0))  # the same, in the shape agreed
    whole.alpha_composite(sheet, ((whole.width - sheet.width) // 2, (whole.height - sheet.height) // 2))
    strip = Image.new("RGBA", (sum(WIDTHS), max(WIDTHS) * DOWN // ACROSS), (0, 0, 0, 0))
    x = 0
    for width in WIDTHS:
        strip.alpha_composite(whole.resize((width, width * DOWN // ACROSS), Image.LANCZOS), (x, 0))
        x += width
    strip.save(HERE / "headsets.png", optimize=True)
    print(f"wrote {HERE / 'headsets.png'}: {strip.size[0]}x{strip.size[1]}, the picture at {WIDTHS} pixels across")


if __name__ == "__main__":
    main()
