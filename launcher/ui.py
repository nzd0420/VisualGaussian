"""How Darkroom Backend's window looks: dark, with a sidebar to move between its pages,
cards, and rounded buttons, in the manner of a game launcher.

Drawn with tkinter alone, so the exe carries nothing more for it. A Tk canvas draws its
shapes with jagged edges, so a round corner here is a small picture worked out pixel by
pixel, its edge blended into what is behind it; a card or a button is four of those and
two rectangles. Sizes are given as they are at 100% and scaled to the screen's own
setting (px), which the program tells Windows it follows (crisp), so text stays sharp.
Tk breaks a line only at a space, of which Chinese has none, so text that is to wrap has
its lines broken here (Words, lines).

darkroom_backend.py's window() builds the window out of these.
"""
import base64
import collections
import ctypes
import os
import struct
import time
import tkinter as tk
from tkinter import font as tkfont

BG, SIDE, CARD, RAISED, LINE = "#101014", "#18181c", "#202024", "#2e2e33", "#2c2c31"
OVER = "#3a3a40"  # a raised thing with the pointer on it
TEXT, SOFT, FAINT = "#f5f5f5", "#a9a9af", "#74747c"
ACCENT, ACCENT_OVER, ACCENT_DOWN, ON_ACCENT = "#26bbff", "#61cdff", "#1c9fdb", "#0b0b0f"
GOOD, WAIT, BAD, IDLE = "#4ade80", "#fbbf24", "#f87171", "#5c5c64"
LATIN, MONO, ICONS = "Segoe UI", "Consolas", "Segoe MDL2 Assets"
# The face for a language whose writing Segoe UI does not have; what Tk puts in its place is a
# different face in every size.
FACES = {"zh": "Microsoft YaHei UI", "zh-TW": "Microsoft JhengHei UI", "ja": "Yu Gothic UI", "ko": "Malgun Gothic"}

# Signs from Windows' own icon font.
HOME, CODE, GLOBE, LINES, PLAY, FOLDER, COPY, TICK, GEAR, DOWN = (
    "\uE80F", "\uED14", "\uE774", "\uE8FD", "\uE768", "\uED25", "\uE8C8", "\uE73E", "\uE713", "\uE70D")

SCALE = 1.0


def crisp():
    """Before the first window: the program lays itself out at the screen's own scale."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def start(root):
    """With the first window there: how much larger than 100% everything is to be."""
    global SCALE
    SCALE = max(1.0, root.winfo_fpixels("1i") / 96.0)


def px(size: float) -> int:
    return int(round(size * SCALE))


def dark_title(window, colour: str = BG):
    """The window's own title bar in the window's colour (Windows 11), or dark at least
    (Windows 10)."""
    try:
        window.update_idletasks()
        user, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
        user.GetParent.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(user.GetParent(window.winfo_id()))

        def give(attribute: int, value: int) -> bool:
            number = ctypes.c_int(value)
            return dwm.DwmSetWindowAttribute(handle, attribute, ctypes.byref(number), ctypes.sizeof(number)) == 0

        if not give(20, 1):  # the dark title bar; 19 is what it was called before Windows 10 2004
            give(19, 1)
        red, green, blue = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        give(35, red | green << 8 | blue << 16)  # the title bar's colour
        give(34, red | green << 8 | blue << 16)  # and the border's
    except (AttributeError, OSError, tk.TclError):
        pass


# ------------------------------------------------------------------ type

_fonts = {}
_family = LATIN


def font(size: int, bold: bool = False, kind: str = "text"):
    """One font for each size and weight, shared by all that use it, so that changing the
    family (write_in) changes every piece of text at once."""
    key = (size, bold, kind)
    if key not in _fonts:
        family = {"text": _family, "mono": MONO, "signs": ICONS}[kind]
        _fonts[key] = tkfont.Font(family=family, size=size, weight="bold" if bold else "normal")
    return _fonts[key]


def family_of(language: str) -> str:
    return FACES.get(language, LATIN)


def write_in(language: str):
    """Set all the text in the face for a language."""
    global _family
    _family = family_of(language)
    _widths.clear()
    for (size, bold, kind), made in _fonts.items():
        if kind == "text":
            made.configure(family=_family)


NO_START = set(",。、:;!?)】》」』”’…,.:;!?)]}%")  # what a line never begins with
NO_END = set("(【《「『“‘([{")                       # and what it never ends with
_widths = {}


def _wide(made, piece: str) -> int:
    key = (id(made), piece)
    if key not in _widths:
        _widths[key] = made.measure(piece)
    return _widths[key]


def _pieces(text: str) -> list:
    """Text cut wherever a line may be broken: after a space, and before or after any
    Chinese character, but for the marks that stay with their neighbour."""
    pieces, now, was_wide = [], "", False
    for mark in text:
        wide = "\u2e80" <= mark <= "\u9fff" or "\u3000" <= mark <= "\u303f" or "\uff00" <= mark <= "\uffef"
        if now and mark != " " and (wide or was_wide or now.endswith(" ")) \
                and mark not in NO_START and now[-1] not in NO_END:
            pieces.append(now)
            now = ""
        now += mark
        was_wide = wide
    return pieces + [now] if now else pieces


def lines(text: str, made, room: int) -> str:
    """`text` with its lines broken to fit `room` pixels in the font `made`."""
    out = []
    for paragraph in text.split("\n"):
        line, used = "", 0
        for piece in _pieces(paragraph):
            if line and used + _wide(made, piece.rstrip(" ")) > room:
                out.append(line.rstrip(" "))
                line, used = "", 0
            while not line and len(piece) > 1 and _wide(made, piece.rstrip(" ")) > room:  # one word longer than a line
                fits = next((n for n in range(len(piece) - 1, 0, -1) if _wide(made, piece[:n]) <= room), 1)
                out.append(piece[:fits])
                piece = piece[fits:]
            line += piece
            used += _wide(made, piece)
        out.append(line.rstrip(" "))
    return "\n".join(out)


class Words(tk.Label):
    """A piece of text on its parent's own colour, set to the left. Given room to fit
    (wrap), it breaks its lines to it."""

    def __init__(self, parent, size: int = 10, colour: str = TEXT, bold: bool = False, mono: bool = False,
                 text: str = "", **more):
        self.made = font(size, bold, "mono" if mono else "text")
        super().__init__(parent, background=parent.cget("background"), foreground=colour, justify="left", anchor="w",
                         font=self.made, borderwidth=0, **more)
        self.whole, self.room = "", 0
        self.say(text)

    def say(self, text: str):
        self.whole = text
        self._lay()

    def fit(self, room: int):
        if room != self.room:
            self.room = room
            self._lay()

    def _lay(self):
        text = lines(self.whole, self.made, self.room) if self.room > 0 else self.whole
        if text != self.cget("text"):
            self.configure(text=text)


def wrap(label: Words, within, less: float = 0):
    """Break the label's lines at the width of `within`, however that changes."""
    within.bind("<Configure>", lambda event: label.fit(max(px(120), event.width - px(less))), add="+")


# ------------------------------------------------------------------ small pictures

def mix(under: str, over: str, share: float) -> str:
    """`over` laid on `under`, as much of it as `share` says."""
    a = [int(under[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(over[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * share):02x}" for x, y in zip(a, b))


_pictures = {}  # kept here: Tk forgets a picture nothing holds


def _round(size: int, covered, fill: str, behind: str):
    """A picture `size` pixels square: `fill` where covered(x, y) says a point is inside,
    `behind` elsewhere, and along the edge as much of each as the pixel holds."""
    picture = tk.PhotoImage(width=size, height=size)
    shades = {}
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            inside = sum(covered(x + (i + 0.5) / 4, y + (j + 0.5) / 4) for i in range(4) for j in range(4))
            if inside not in shades:
                shades[inside] = mix(behind, fill, inside / 16)
            row.append(shades[inside])
        rows.append("{" + " ".join(row) + "}")
    picture.put(" ".join(rows))
    return picture


def corner(radius: int, fill: str, behind: str, which: str):
    """One corner of a rounded shape: "nw", "ne", "sw" or "se"."""
    key = ("corner", radius, fill, behind, which)
    if key not in _pictures:
        cx = radius if "w" in which else 0
        cy = radius if "n" in which else 0
        _pictures[key] = _round(radius, lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius, fill, behind)
    return _pictures[key]


def disc(size: int, fill: str, behind: str):
    key = ("disc", size, fill, behind)
    if key not in _pictures:
        half = size / 2
        _pictures[key] = _round(size, lambda x, y: (x - half) ** 2 + (y - half) ** 2 <= half * half, fill, behind)
    return _pictures[key]


def rounded(canvas, x0: int, y0: int, x1: int, y1: int, radius: int, fill: str, behind: str, tag: str = "shape"):
    """A filled shape with round corners on a canvas, under whatever else is drawn there."""
    radius = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    canvas.delete(tag)
    if x1 <= x0 or y1 <= y0:
        return
    canvas.create_rectangle(x0 + radius, y0, x1 - radius, y1, fill=fill, outline="", tags=tag)
    canvas.create_rectangle(x0, y0 + radius, x1, y1 - radius, fill=fill, outline="", tags=tag)
    if radius:
        for which, x, y in (("nw", x0, y0), ("ne", x1 - radius, y0), ("sw", x0, y1 - radius), ("se", x1 - radius, y1 - radius)):
            canvas.create_image(x, y, image=corner(radius, fill, behind, which), anchor="nw", tags=tag)
    canvas.tag_lower(tag)


def picture(path, wide: int, behind: str):
    """A picture from a file, `wide` pixels across, on `behind`: a PNG, or the largest
    picture of an .ico file (a PNG too, as make_icon.py writes them), brought down to
    size by averaging, which Tk's own shrinking does not do. Nothing when the file
    cannot be read that way."""
    key = ("file", str(path), wide, behind)
    if key in _pictures:
        return _pictures[key]
    try:
        data = open(path, "rb").read()
        if not data.startswith(b"\x89PNG"):
            count = struct.unpack_from("<HHH", data, 0)[2]
            entries = [struct.unpack_from("<BBBBHHII", data, 6 + 16 * index) for index in range(count)]
            length, offset = max(entries, key=lambda entry: entry[0] or 256)[6:8]
            data = data[offset:offset + length]
            if not data.startswith(b"\x89PNG"):
                return None
        whole = tk.PhotoImage(data=base64.b64encode(data))
        split = whole.tk.splitlist
        rows = [[(int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)) for c in split(row)]
                for row in split(whole.tk.call(whole, "data", "-background", behind))]
        across, down = len(rows[0]), len(rows)
        high = max(1, round(wide * down / across))
        small = tk.PhotoImage(width=wide, height=high)
        out = []
        for y in range(high):
            top, bottom = y * down // high, max((y + 1) * down // high, y * down // high + 1)
            line = []
            for x in range(wide):
                left, right = x * across // wide, max((x + 1) * across // wide, x * across // wide + 1)
                block = [rows[j][i] for j in range(top, bottom) for i in range(left, right)]
                line.append("#" + "".join(f"{sum(p[k] for p in block) // len(block):02x}" for k in range(3)))
            out.append("{" + " ".join(line) + "}")
        small.put(" ".join(out))
    except (OSError, ValueError, IndexError, struct.error, tk.TclError):
        return None
    _pictures[key] = small
    return small


def one_of(path, wide: int, widths: tuple, across: int, down: int):
    """One of the pictures laid side by side in a file, each `across` by `down` in shape
    and as wide as `widths` says: the widest that is no wider than `wide`. They were
    brought to their sizes when the file was made (make_headsets.py), so nothing is
    worked out here. Nothing when the file cannot be read."""
    key = ("one of", str(path), wide)
    if key not in _pictures:
        try:
            whole = tk.PhotoImage(file=str(path))
            chosen = max((width for width in widths if width <= wide), default=min(widths))
            left = sum(widths[:widths.index(chosen)])
            part = tk.PhotoImage()
            part.tk.call(part, "copy", whole, "-from", left, 0, left + chosen, chosen * down // across)
        except (OSError, tk.TclError):
            return None
        _pictures[key] = part
    return _pictures[key]


# ------------------------------------------------------------------ what the window is made of

class Card(tk.Canvas):
    """A panel with round corners. What goes on it is packed into `body`; the card is as
    tall as that needs, or, with `stretch`, as tall as it is given."""

    def __init__(self, parent, pad: float = 20, radius: float = 12, fill: str = CARD, behind: str = BG,
                 stretch: bool = False):
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=1, height=1)
        self.fill, self.behind, self.radius, self.pad, self.stretch = fill, behind, px(radius), px(pad), stretch
        self.body = tk.Frame(self, background=fill)
        self.item = self.create_window(self.pad, self.pad, window=self.body, anchor="nw")
        self.bind("<Configure>", self._sized)
        if not stretch:
            # Tall enough from the start for the body to be in sight: a canvas does not lay out
            # a window it has no room to show, and the body would never say how tall it is.
            self.configure(height=2 * self.pad + px(8))
            self.body.bind("<Configure>", lambda event: self.configure(height=self.body.winfo_reqheight() + 2 * self.pad))

    def _sized(self, event):
        inner = {"width": max(1, event.width - 2 * self.pad)}
        if self.stretch:
            inner["height"] = max(1, event.height - 2 * self.pad)
        self.itemconfigure(self.item, **inner)
        rounded(self, 0, 0, event.width, event.height, self.radius, self.fill, self.behind)


class Button(tk.Canvas):
    """A rounded button: "main" (the one thing to do, in the accent colour), "plain"
    (anything else) or "quiet" (words alone until the pointer is on them)."""

    COLOURS = {  # kind: (at rest, pointer on it, pressed, its words), then the same when it cannot be pressed
        "main": ((ACCENT, ACCENT_OVER, ACCENT_DOWN, ON_ACCENT), (RAISED, FAINT)),
        "plain": ((RAISED, OVER, LINE, TEXT), (LINE, FAINT)),
        "quiet": ((None, RAISED, LINE, SOFT), (None, FAINT)),
        "danger": (("#4a2328", "#5f2b31", "#3a1b1f", "#ffb0b0"), (LINE, FAINT)),  # what cannot be undone
    }

    def __init__(self, parent, kind: str = "plain", sign: str = "", behind: str = BG, command=None, small: bool = False,
                 family: str = ""):
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0)
        self.kind, self.sign, self.behind, self.command, self.small = kind, sign, behind, command, small
        self.words, self.enabled, self.over, self.down = "", True, False, False
        # In a face of its own when it is to stay as it is whatever language the rest is in.
        self.made = tkfont.Font(family=family, size=9 if small else 10, weight="bold") if family else \
            font(9 if small else 10, True)
        self.signs = font(9 if small else 10, False, "signs")
        self.bind("<Enter>", lambda event: self._pointer(over=True))
        self.bind("<Leave>", lambda event: self._pointer(over=False, down=False))
        self.bind("<ButtonPress-1>", lambda event: self._pointer(down=True))
        self.bind("<ButtonRelease-1>", self._released)
        self.say("")

    def say(self, words: str, sign=None):
        if sign is not None:
            self.sign = sign
        self.words = words
        self.high = px(30 if self.small else 38)
        side = px(12 if self.small else 18)
        self.gap = px(8) if self.sign and words else 0
        self.sign_wide = self.signs.measure(self.sign) if self.sign else 0
        self.wide = side * 2 + self.sign_wide + self.gap + self.made.measure(words)
        self.configure(width=self.wide, height=self.high)
        self._draw()

    def enable(self, yes: bool = True):
        if bool(yes) != self.enabled:
            self.enabled = bool(yes)
            self._draw()

    def be(self, kind: str):
        if kind != self.kind:
            self.kind = kind
            self._draw()

    def invoke(self):
        if self.enabled and self.command is not None:
            self.command()

    def _pointer(self, over=None, down=None):
        self.over = self.over if over is None else over
        self.down = self.down if down is None else down
        self._draw()

    def _released(self, event):
        pressed, self.down = self.down, False
        self._draw()
        if pressed and 0 <= event.x < self.wide and 0 <= event.y < self.high:
            self.invoke()

    def _draw(self):
        normal, off = self.COLOURS[self.kind]
        if not self.enabled:
            fill, ink = off
        else:
            fill, ink = (normal[2] if self.down else normal[1] if self.over else normal[0]), normal[3]
            if self.kind == "quiet" and (self.over or self.down):
                ink = TEXT
        self.configure(cursor="hand2" if self.enabled else "arrow")
        self.delete("all")
        if fill:
            rounded(self, 0, 0, self.wide, self.high, px(8), fill, self.behind)
        x = (self.wide - self.sign_wide - self.gap - self.made.measure(self.words)) // 2
        if self.sign:
            self.create_text(x, self.high // 2 + px(1), text=self.sign, font=self.signs, fill=ink, anchor="w")
        self.create_text(x + self.sign_wide + self.gap, self.high // 2 - px(1), text=self.words, font=self.made,
                         fill=ink, anchor="w")


class Nav(tk.Canvas):
    """An entry of the sidebar: a sign and a name, lit when its page is the one showing,
    with a small dot when its page has something to say."""

    def __init__(self, parent, sign: str, command=None):
        super().__init__(parent, background=SIDE, highlightthickness=0, borderwidth=0, height=px(42), cursor="hand2")
        self.sign, self.command, self.words, self.chosen, self.over, self.dot = sign, command, "", False, False, ""
        self.enabled = True
        self.made, self.signs = font(10, True), font(11, False, "signs")
        self.bind("<Configure>", lambda event: self._draw())
        self.bind("<Enter>", lambda event: self._set(over=True))
        self.bind("<Leave>", lambda event: self._set(over=False))
        self.bind("<ButtonRelease-1>", lambda event: self.invoke())

    def invoke(self):
        if self.enabled and self.command is not None:
            self.command()

    def enable(self, yes: bool = True):
        """Whether its page can be gone to now."""
        if bool(yes) != self.enabled:
            self.enabled = bool(yes)
            self.configure(cursor="hand2" if self.enabled else "arrow")
            self._draw()

    def show(self, words=None, chosen=None, dot=None):
        before = (self.words, self.chosen, self.dot)
        self.words = self.words if words is None else words
        self.chosen = self.chosen if chosen is None else chosen
        self.dot = self.dot if dot is None else dot
        if before != (self.words, self.chosen, self.dot):
            self._draw()

    def _set(self, over: bool):
        self.over = over
        self._draw()

    def _draw(self):
        wide, high = self.winfo_width(), self.winfo_height()
        self.delete("all")
        fill = RAISED if self.chosen else CARD if self.over and self.enabled else SIDE
        if fill != SIDE:
            rounded(self, 0, 0, wide, high, px(8), fill, SIDE)
        ink = IDLE if not self.enabled else TEXT if self.chosen or self.over else SOFT
        self.create_text(px(16), high // 2 + px(1), text=self.sign, font=self.signs, fill=ink, anchor="w")
        self.create_text(px(46), high // 2 - px(1), text=self.words, font=self.made, fill=ink, anchor="w")
        if self.dot:
            self.create_image(wide - px(18), high // 2, image=disc(px(8), self.dot, fill), anchor="center")


class Switch(tk.Canvas):
    """On or off, at a click."""

    def __init__(self, parent, on: bool = False, behind: str = SIDE, command=None):
        self.wide, self.high = px(38), px(22)
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=self.wide,
                         height=self.high, cursor="hand2")
        self.on, self.behind, self.command = bool(on), behind, command
        self.bind("<ButtonRelease-1>", lambda event: self.invoke())
        self._draw()

    def invoke(self):
        self.on = not self.on
        self._draw()
        if self.command is not None:
            self.command(self.on)

    def _draw(self):
        fill = ACCENT if self.on else IDLE
        self.delete("all")
        rounded(self, 0, 0, self.wide, self.high, self.high // 2, fill, self.behind)
        knob = self.high - px(6)
        x = self.wide - px(3) - knob if self.on else px(3)
        self.create_image(x, px(3), image=disc(knob, ON_ACCENT if self.on else TEXT, fill), anchor="nw")


class Dot(tk.Canvas):
    """A small light: green, amber, red or unlit."""

    def __init__(self, parent, behind: str = CARD):
        self.size = px(10)
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=self.size, height=self.size)
        self.behind, self.colour = behind, ""
        self.show(IDLE)

    def show(self, colour: str):
        if colour != self.colour:
            self.colour = colour
            self.delete("all")
            self.create_image(0, 0, image=disc(self.size, colour, self.behind), anchor="nw")


class Step(tk.Canvas):
    """The mark before a step: its number, or a tick once it is done."""

    def __init__(self, parent, number: int, behind: str = CARD):
        self.size = px(28)
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=self.size, height=self.size)
        self.number, self.behind, self.done = number, behind, None
        self.show(False)

    def show(self, done: bool):
        if done == self.done:
            return
        self.done = done
        self.delete("all")
        self.create_image(0, 0, image=disc(self.size, GOOD if done else RAISED, self.behind), anchor="nw")
        middle = self.size // 2
        if done:
            self.create_text(middle, middle + px(1), text=TICK, font=font(10, False, "signs"), fill=ON_ACCENT)
        else:
            self.create_text(middle, middle - px(1), text=str(self.number), font=font(10, True), fill=SOFT)


class Scroll(tk.Canvas):
    """A thin bar to scroll a text by, there only while the text is longer than its room."""

    def __init__(self, parent, command, behind: str = CARD):
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=px(10))
        self.command, self.behind, self.first, self.last, self.over, self.held = command, behind, 0.0, 1.0, False, None
        self.bind("<Configure>", lambda event: self._draw())
        self.bind("<Enter>", lambda event: self._set(True))
        self.bind("<Leave>", lambda event: self._set(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)

    def set(self, first, last):
        """What the text tells its bar: the part of it in sight, as two shares of the whole."""
        self.first, self.last = float(first), float(last)
        self._draw()

    def _ends(self):
        high = max(1, self.winfo_height())
        top = self.first * high
        return top, max(self.last * high, top + px(28)), high

    def _set(self, over: bool):
        self.over = over
        self._draw()

    def _press(self, event):
        top, bottom, high = self._ends()
        if not top <= event.y <= bottom:  # beside the bar: bring the bar's middle there
            self.command("moveto", event.y / high - (self.last - self.first) / 2)
            top = self._ends()[0]
        self.held = event.y - top
        self._draw()

    def _drag(self, event):
        if self.held is not None:
            self.command("moveto", (event.y - self.held) / max(1, self.winfo_height()))

    def _release(self, event):
        self.held = None
        self._draw()

    def _draw(self):
        self.delete("all")
        if self.last - self.first >= 1.0:
            return
        top, bottom, _ = self._ends()
        wide = self.winfo_width()
        rounded(self, px(2), int(top), wide - px(2), int(bottom), wide, OVER if self.over or self.held is not None else RAISED,
                self.behind)


class Choice(tk.Canvas):
    """One line of a list that has dropped down (Dropdown)."""

    def __init__(self, parent, words: str, made, chosen: bool, wide: int, command):
        super().__init__(parent, background=RAISED, highlightthickness=0, borderwidth=0, width=wide, height=px(34),
                         cursor="hand2")
        self.words, self.made, self.chosen, self.command, self.over = words, made, chosen, command, False
        self.kind, self.enabled = "choice", True
        self.bind("<Enter>", lambda event: self._set(True))
        self.bind("<Leave>", lambda event: self._set(False))
        self.bind("<ButtonRelease-1>", lambda event: self.invoke())
        self._draw()

    def invoke(self):
        self.command()

    def _set(self, over: bool):
        self.over = over
        self._draw()

    def _draw(self):
        wide, high = int(self.cget("width")), int(self.cget("height"))
        self.delete("all")
        if self.over:
            rounded(self, px(4), px(2), wide - px(4), high - px(2), px(6), OVER, RAISED)
        self.create_text(px(16), high // 2 - px(1), text=self.words, font=self.made, anchor="w",
                         fill=TEXT if self.chosen or self.over else SOFT)
        if self.chosen:
            self.create_text(wide - px(16), high // 2 + px(1), text=TICK, font=font(9, False, "signs"), fill=ACCENT, anchor="e")


class Dropdown(tk.Canvas):
    """One of several, said on a button; pressing it drops the list of them down to pick
    from. `choices` are (what it stands for, its words, the face to set them in)."""

    def __init__(self, parent, choices: list, behind: str = CARD, command=None, wide: float = 190):
        self.wide, self.high = px(wide), px(34)
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0, width=self.wide,
                         height=self.high, cursor="hand2")
        self.choices, self.behind, self.command = choices, behind, command
        self.value, self.over, self.list, self.shut_at = None, False, None, 0.0
        self.faces = {value: tkfont.Font(family=face or LATIN, size=10, weight="bold") for value, _, face in choices}
        self.bind("<Enter>", lambda event: self._set(True))
        self.bind("<Leave>", lambda event: self._set(False))
        self.bind("<ButtonRelease-1>", lambda event: self.invoke())
        self._draw()

    @property
    def words(self) -> str:
        return next((words for value, words, _ in self.choices if value == self.value), "")

    def show(self, value):
        if value != self.value:
            self.value = value
            self._draw()

    def invoke(self):
        """Drop the list down, under the button or, with no room there, over it."""
        if self.list is not None or time.time() - self.shut_at < 0.25:  # the press that shut it is not one to open it
            return
        top = tk.Toplevel(self, background=LINE)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        inside = tk.Frame(top, background=RAISED)
        inside.pack(padx=1, pady=1)
        tk.Frame(inside, background=RAISED, height=px(4)).pack()
        for value, words, _ in self.choices:
            Choice(inside, words, self.faces[value], value == self.value, self.wide - 2,
                   command=lambda value=value: self._chosen(value)).pack()
        tk.Frame(inside, background=RAISED, height=px(4)).pack()
        top.update_idletasks()
        x, y = self.winfo_rootx(), self.winfo_rooty() + self.high + px(4)
        if y + top.winfo_reqheight() > self.winfo_screenheight() - px(56):
            y = self.winfo_rooty() - top.winfo_reqheight() - px(4)
        top.geometry(f"+{x}+{max(0, y)}")
        top.bind("<FocusOut>", lambda event: self.shut())
        top.bind("<Escape>", lambda event: self.shut())
        top.focus_force()
        self.list = top
        self._draw()

    def shut(self):
        if self.list is not None:
            self.list.destroy()
            self.list, self.shut_at = None, time.time()
            self._draw()

    def _chosen(self, value):
        self.shut()
        if self.command is not None:
            self.command(value)

    def _set(self, over: bool):
        self.over = over
        self._draw()

    def _draw(self):
        self.delete("all")
        rounded(self, 0, 0, self.wide, self.high, px(8), OVER if self.over or self.list is not None else RAISED, self.behind)
        if self.value in self.faces:
            self.create_text(px(14), self.high // 2 - px(1), text=self.words, font=self.faces[self.value], fill=TEXT, anchor="w")
        self.create_text(self.wide - px(14), self.high // 2 + px(1), text=DOWN, font=font(8, False, "signs"), fill=SOFT, anchor="e")


class Tray:
    """The program's icon in the corner of the taskbar by the clock, where a program that
    goes on working with its window put away is looked for. Pressing it calls `opened`;
    the other mouse button drops a list down, which `listed()` gives as (words, what to do).

    Windows tells an icon there what happens to it by messages to a window, so one of its
    own is made for that, never shown; Tk's loop passes the messages on like any others.
    They arrive in the middle of Tk's own waiting for events, where nothing of Tk's may be
    called: tkinter loses its place and the program ends. So what was asked for is only
    noted (wanted), and a timer of the window's own takes it up a moment later (_look).
    `there` says whether Windows took the icon: where it did not, there is no corner to go to.
    """

    TOLD = 0x8001  # the message Windows sends for the icon

    def __init__(self, root, icon, tip: str, opened, listed):
        self.root, self.opened, self.listed, self.there = root, opened, listed, False
        self.wanted = collections.deque()
        try:
            self._make(str(icon), tip)
        except (AttributeError, OSError, ValueError):
            self.there = False
        if self.there:
            root.after(150, self._look)

    def _look(self):
        while self.wanted:
            self.wanted.popleft()()
        try:
            if self.there:
                self.root.after(150, self._look)
        except tk.TclError:
            pass  # the window has gone

    def _make(self, icon: str, tip: str):
        from ctypes import wintypes
        user, shell, kernel = ctypes.windll.user32, ctypes.windll.shell32, ctypes.windll.kernel32
        answer = ctypes.c_ssize_t
        heard = ctypes.WINFUNCTYPE(answer, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class Kind(ctypes.Structure):  # WNDCLASSW
            _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", heard), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                        ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR)]

        class Icon(ctypes.Structure):  # NOTIFYICONDATAW
            _fields_ = [("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT),
                        ("uFlags", wintypes.UINT), ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON),
                        ("szTip", wintypes.WCHAR * 128), ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD),
                        ("szInfo", wintypes.WCHAR * 256), ("uVersion", wintypes.UINT), ("szInfoTitle", wintypes.WCHAR * 64),
                        ("dwInfoFlags", wintypes.DWORD), ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON)]

        user.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user.DefWindowProcW.restype = answer
        user.RegisterClassW.argtypes = [ctypes.POINTER(Kind)]
        user.RegisterClassW.restype = wintypes.ATOM
        user.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                         wintypes.HINSTANCE, wintypes.LPVOID]
        user.CreateWindowExW.restype = wintypes.HWND
        user.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
        user.LoadImageW.restype = wintypes.HANDLE
        user.DestroyWindow.argtypes = [wintypes.HWND]
        user.SetForegroundWindow.argtypes = [wintypes.HWND]
        user.CreatePopupMenu.restype = wintypes.HMENU
        user.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
        user.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        wintypes.HWND, ctypes.c_void_p]
        user.DestroyMenu.argtypes = [wintypes.HMENU]
        kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel.GetModuleHandleW.restype = wintypes.HMODULE
        shell.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(Icon)]

        self._heard = heard(self._hear)  # kept: Windows calls it for as long as the window is there
        ours, name = kernel.GetModuleHandleW(None), f"DarkroomBackendTray{os.getpid()}"
        kind = Kind()
        kind.lpfnWndProc, kind.hInstance, kind.lpszClassName = self._heard, ours, name
        if not user.RegisterClassW(ctypes.byref(kind)):
            raise OSError("no window class")
        # A window of its own for the messages: never shown, and with no button in the taskbar (a tool window).
        self.handle = user.CreateWindowExW(0x80, name, name, 0x80000000, 0, 0, 0, 0, None, None, ours, None)
        if not self.handle:
            raise OSError("no window")
        small = user.GetSystemMetrics(49)
        self.data = Icon()
        self.data.cbSize, self.data.hWnd, self.data.uID = ctypes.sizeof(Icon), self.handle, 1
        self.data.uFlags, self.data.uCallbackMessage = 1 | 2 | 4, self.TOLD  # it tells us, it has a picture and a name
        self.data.hIcon = user.LoadImageW(None, icon, 1, small, small, 0x10)
        self.data.szTip = tip[:127]
        self.there = bool(shell.Shell_NotifyIconW(0, ctypes.byref(self.data)))

    def _hear(self, handle, message, first, second):
        if message == self.TOLD:
            if second in (0x0202, 0x0203):  # the left button let go, or pressed twice
                self.wanted.append(self.opened)
            elif second == 0x0205:          # the right button let go
                self.wanted.append(self._list)
            return 0
        return ctypes.windll.user32.DefWindowProcW(handle, message, first, second)

    def _list(self):
        """Windows' own list at the pointer, as every icon in that corner has."""
        from ctypes import wintypes
        user, items = ctypes.windll.user32, self.listed()
        menu = user.CreatePopupMenu()
        for number, (words, _) in enumerate(items, 1):
            user.AppendMenuW(menu, 0, number, words)
        at = wintypes.POINT()
        user.GetCursorPos(ctypes.byref(at))
        user.SetForegroundWindow(self.handle)  # or the list stays up when something else is pressed
        picked = user.TrackPopupMenu(menu, 0x0100 | 0x0020, at.x, at.y, 0, self.handle, None)  # tell us which; above the pointer
        user.DestroyMenu(menu)
        if picked:
            items[picked - 1][1]()

    def remove(self):
        if self.there:
            self.there = False
            ctypes.windll.shell32.Shell_NotifyIconW(2, ctypes.byref(self.data))
            ctypes.windll.user32.DestroyWindow(self.handle)


def ask(root, title: str, message: str, choices: list, wide: float = 420):
    """A question in a small window of the same look, over the main one, which waits for the
    answer. `choices` are (words, kind of button, what it answers), left to right; Enter
    takes the first, and Escape or closing the small window answers None."""
    if root.state() != "normal":
        root.deiconify()  # a question shows with the window it is asked over, not without it
    top = tk.Toplevel(root, background=BG)
    top.withdraw()
    top.title(root.title())
    top.transient(root)
    top.resizable(False, False)
    answer = []
    inside = tk.Frame(top, background=BG)
    inside.pack(padx=px(28), pady=(px(24), px(22)))
    heading = Words(inside, 14, bold=True)
    heading.fit(px(wide))
    heading.say(title)
    heading.pack(anchor="w")
    body = Words(inside, 10, SOFT)
    body.fit(px(wide))
    body.say(message)
    body.pack(anchor="w", pady=(px(10), px(24)))
    tk.Frame(inside, background=BG, width=px(wide), height=1).pack()  # as wide as the words may be
    buttons = tk.Frame(inside, background=BG)
    buttons.pack(anchor="e")

    def choose(value):
        answer.append(value)
        top.destroy()

    for index, (words, kind, value) in enumerate(choices):
        made = Button(buttons, kind, behind=BG, command=lambda value=value: choose(value))
        made.say(words)
        made.pack(side="left", padx=(px(8) if index else 0, 0))
    top.bind("<Return>", lambda event: choose(choices[0][2]))
    top.bind("<Escape>", lambda event: top.destroy())
    top.update_idletasks()
    x = root.winfo_rootx() + (root.winfo_width() - top.winfo_reqwidth()) // 2
    y = root.winfo_rooty() + (root.winfo_height() - top.winfo_reqheight()) // 3
    top.geometry(f"+{max(0, x)}+{max(0, y)}")
    top.deiconify()
    dark_title(top)
    top.grab_set()
    top.focus_force()
    root.wait_window(top)
    return answer[0] if answer else None
