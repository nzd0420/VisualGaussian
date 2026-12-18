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
import ctypes
import struct
import tkinter as tk
from tkinter import font as tkfont

BG, SIDE, CARD, RAISED, LINE = "#101014", "#18181c", "#202024", "#2e2e33", "#2c2c31"
OVER = "#3a3a40"  # a raised thing with the pointer on it
TEXT, SOFT, FAINT = "#f5f5f5", "#a9a9af", "#74747c"
ACCENT, ACCENT_OVER, ACCENT_DOWN, ON_ACCENT = "#26bbff", "#61cdff", "#1c9fdb", "#0b0b0f"
GOOD, WAIT, BAD, IDLE = "#4ade80", "#fbbf24", "#f87171", "#5c5c64"
LATIN, CHINESE, MONO, ICONS = "Segoe UI", "Microsoft YaHei UI", "Consolas", "Segoe MDL2 Assets"

# Signs from Windows' own icon font.
HOME, CODE, GLOBE, LINES, PLAY, FOLDER, COPY, TICK, WORDS = (
    "\uE80F", "\uED14", "\uE774", "\uE8FD", "\uE768", "\uED25", "\uE8C8", "\uE73E", "\uE8C1")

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


def write_in(chinese: bool):
    """Set the text in the family made for the language: Segoe UI has no Chinese, and
    what Tk puts in its place is a different face in every size."""
    global _family
    _family = CHINESE if chinese else LATIN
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
    }

    def __init__(self, parent, kind: str = "plain", sign: str = "", behind: str = BG, command=None, small: bool = False):
        super().__init__(parent, background=behind, highlightthickness=0, borderwidth=0)
        self.kind, self.sign, self.behind, self.command, self.small = kind, sign, behind, command, small
        self.words, self.enabled, self.over, self.down = "", True, False, False
        self.made = font(9 if small else 10, True)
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
        self.made, self.signs = font(10, True), font(11, False, "signs")
        self.bind("<Configure>", lambda event: self._draw())
        self.bind("<Enter>", lambda event: self._set(over=True))
        self.bind("<Leave>", lambda event: self._set(over=False))
        self.bind("<ButtonRelease-1>", lambda event: self.invoke())

    def invoke(self):
        if self.command is not None:
            self.command()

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
        fill = RAISED if self.chosen else CARD if self.over else SIDE
        if fill != SIDE:
            rounded(self, 0, 0, wide, high, px(8), fill, SIDE)
        ink = TEXT if self.chosen or self.over else SOFT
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
