#!/usr/bin/env python3
"""Darkroom Backend: the training server of Darkroom as one program for Windows.

Double-clicking it does what docs/deployment.md does by hand on a computer with an NVIDIA
graphics card:

  1. the first time, makes a Python environment of its own with PyTorch and gsplat
     (about 6 GB on disk, downloaded once) in %LOCALAPPDATA%\\Darkroom;
  2. starts the two servers and keeps them running (scripts/always_on.py run);
  3. shows how to set up Tailscale Funnel, which gives the computer a public HTTPS
     address a headset reaches from any network, and checks that it works;
  4. shows the QR code a headset is paired with this computer by (scripts/pair_code.py).

The headset app knows nothing of this computer until it has read that code, so one
headset can be paired with whichever computer is at hand, and one build of the app
serves everybody.

Built into darkroom-backend.exe by .github/workflows/backend-exe.yml (PyInstaller); the
server's code travels inside the exe. From a checkout it runs as it is:

    python launcher/darkroom_backend.py            # the window
    python launcher/darkroom_backend.py --setup    # only make the environment, saying what it does

Nothing here is specific to one computer: the access token is made on the first start and
stays in the program's own folder.
"""
import argparse
import base64
import ctypes
import io
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

VERSION = "4.0"
FROZEN = getattr(sys, "frozen", False)
# The server's code: inside the exe, or the checkout this file is in.
PAYLOAD = Path(getattr(sys, "_MEIPASS", "")) / "payload" if FROZEN else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAYLOAD / "scripts"))
import pair_code  # noqa: E402

# The program's icon (make_icon.py draws it): the exe has it from the build, and the
# windows wear it too, in place of Tk's own.
ART = Path(getattr(sys, "_MEIPASS", "")) if FROZEN else Path(__file__).resolve().parent
ICON = ART / "darkroom.ico"
# The picture of the headsets on the window's home page, as make_headsets.py lays it out:
# several widths side by side, each in the same shape.
HEADSETS, HEADSET_WIDTHS, HEADSET_SHAPE = ART / "headsets.png", (300, 375, 450, 600), (25, 16)

HOME = Path(os.environ.get("DARKROOM_HOME") or Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Darkroom")
APP = HOME / "app"          # the server's code, and what it keeps: scans, scenes, logs
ENV = HOME / "env"          # its Python environment
TOOLS = HOME / "tools"
PYTHON = ENV / "Scripts" / "python.exe"
READY = ENV / "darkroom-ready.txt"
PORT, TRAIN_PORT = 6006, 8765
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# What the environment is made of. Changing any of it makes it be made again.
PYTHON_VERSION = "3.10"
TORCH = ["torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu124"]
GSPLAT = ("https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/"
          "gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl")
# packaging and setuptools are here because gsplat's CUDA backend imports the first, and
# torch.utils.cpp_extension, which it imports too, the second. Neither wheel asks for them
# and an environment made by uv has neither: without them training stops at its first render.
OTHERS = ["numpy<2", "opencv-python", "scikit-learn", "imageio", "tqdm", "pillow", "segno",
          "packaging", "setuptools",
          "https://github.com/rmbrualla/pycolmap/archive/cc7ea4b7301720ac29287dbe450952511b32125e.zip"]
GSPLAT_SOURCE = "https://github.com/nerfstudio-project/gsplat/archive/refs/tags/v1.5.3.zip"
UV = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
RECIPE = "\n".join([PYTHON_VERSION, *TORCH, GSPLAT, *OTHERS])
TAILSCALE_DOWNLOAD = "https://tailscale.com/download/windows"

CHINESE = False


def say(english: str, chinese: str) -> str:
    return chinese if CHINESE else english


def system_is_chinese() -> bool:
    try:
        return (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x04
    except (AttributeError, OSError):
        return (os.environ.get("LANG") or "").lower().startswith("zh")


# ------------------------------------------------------------------ making the environment

class Failed(Exception):
    """A step of the setup could not be done; the words are for the person."""


def download(url: str, to: Path, tell):
    """Fetch a file, saying how far it has got. Left under another name until whole."""
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "darkroom-backend"}),
                                    timeout=60) as reply, open(part, "wb") as out:
            total, got, said = int(reply.headers.get("Content-Length") or 0), 0, -1
            while True:
                chunk = reply.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                tenth = got * 10 // total if total else got >> 26
                if tenth != said:
                    said = tenth
                    tell(f"  {got / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""))
    except (OSError, urllib.error.URLError) as error:
        part.unlink(missing_ok=True)
        raise Failed(say(f"Could not download {url}: {error}", f"下载失败 {url}:{error}")) from error
    part.replace(to)


def stream(command: list, tell, cwd=None, env=None) -> int:
    """Run a command, passing on what it prints line by line."""
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, text=True, errors="replace", creationflags=NO_WINDOW)
    except OSError as error:
        raise Failed(f"{command[0]}: {error}") from error
    for line in process.stdout:
        if line.strip():
            tell("  " + line.rstrip()[:300])
    return process.wait()


def graphics_card() -> str:
    """The NVIDIA card's name and memory, or nothing when there is none to be found."""
    result, out = pair_code.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return out.strip().splitlines()[0].strip() if result == 0 and out.strip() else ""


def copy_code(tell):
    """Put the server's code where it runs. What the server keeps there (its token, the
    scans, the scenes, the logs) is left as it is."""
    stamp = APP / "darkroom-version.txt"
    wanted = VERSION + " " + str(int((PAYLOAD / "server" / "live_server.py").stat().st_mtime))
    if stamp.is_file() and stamp.read_text() == wanted and (APP / "scripts" / "always_on.py").is_file():
        return
    tell(say("Putting the server's code in place", "正在放置服务器代码"))
    for folder in ("server", "scripts", "viewer"):
        source = PAYLOAD / folder
        if not source.is_dir():
            raise Failed(f"{source} is missing from this program")
        for file in source.rglob("*"):
            relative = file.relative_to(PAYLOAD)
            if file.is_dir() or "__pycache__" in relative.parts or file.name in ("local.env",):
                continue
            target = APP / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    stamp.write_text(wanted)


def make_environment(tell):
    """Python, PyTorch, gsplat and the rest, in a folder of this program's own."""
    if READY.is_file() and READY.read_text() == RECIPE and PYTHON.is_file():
        return
    tell(say("Making the Python environment: about 3 GB to download, 6 GB on disk, once",
             "正在准备 Python 环境:下载约 3 GB,占用约 6 GB,只需一次"))
    uv = TOOLS / "uv.exe"
    if not uv.is_file():
        tell(say("Fetching uv, which installs Python and its packages", "正在下载 uv(用来安装 Python 和依赖)"))
        archive = TOOLS / "uv.zip"
        download(UV, archive, tell)
        with zipfile.ZipFile(archive) as packed:
            for name in packed.namelist():
                if name.endswith("uv.exe"):
                    uv.write_bytes(packed.read(name))
        archive.unlink(missing_ok=True)
        if not uv.is_file():
            raise Failed("uv.exe was not in the archive downloaded")
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(HOME / "python"), "UV_CACHE_DIR": str(HOME / "cache"),
           "UV_LINK_MODE": "copy", "UV_NO_PROGRESS": "1"}
    READY.unlink(missing_ok=True)
    steps = [
        (say(f"Python {PYTHON_VERSION}", f"Python {PYTHON_VERSION}"),
         [str(uv), "venv", "--python", PYTHON_VERSION, "--allow-existing", str(ENV)]),
        (say("PyTorch with CUDA (the large one: 2.5 GB)", "带 CUDA 的 PyTorch(最大的一项:2.5 GB)"),
         [str(uv), "pip", "install", "--python", str(PYTHON), *TORCH]),
        ("gsplat", [str(uv), "pip", "install", "--python", str(PYTHON), GSPLAT]),
        (say("The other packages", "其余依赖"), [str(uv), "pip", "install", "--python", str(PYTHON), *OTHERS]),
    ]
    for name, command in steps:
        tell(say(f"Installing: {name}", f"正在安装:{name}"))
        if stream(command, tell, env=env) != 0:
            raise Failed(say(f"Installing {name} failed. The lines above say why; starting the program again tries again.",
                             f"安装 {name} 失败,原因见上面几行;重新打开程序会再试一次。"))
    READY.write_text(RECIPE)
    shutil.rmtree(HOME / "cache", ignore_errors=True)


def fetch_examples(tell):
    """gsplat's examples folder, whose COLMAP reader the training server uses."""
    examples = APP / "third_party" / "gsplat" / "examples"
    if (examples / "datasets" / "colmap.py").is_file():
        return
    tell(say("Fetching gsplat's examples (its COLMAP reader)", "正在下载 gsplat 的 examples(读 COLMAP 用)"))
    archive = TOOLS / "gsplat.zip"
    download(GSPLAT_SOURCE, archive, tell)
    with zipfile.ZipFile(archive) as packed:
        for name in packed.namelist():
            head, _, rest = name.partition("/examples/")
            if rest and not name.endswith("/") and "/" not in head:
                target = examples / rest
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(packed.read(name))
    archive.unlink(missing_ok=True)
    if not (examples / "datasets" / "colmap.py").is_file():
        raise Failed("gsplat's examples were not in the archive downloaded")


def set_up(tell, need_card: bool = True) -> str:
    """Everything the servers need before they can start. Returns the graphics card."""
    HOME.mkdir(parents=True, exist_ok=True)
    card = graphics_card()
    if not card and need_card:
        raise Failed(say("No NVIDIA graphics card was found (nvidia-smi gave no answer). Darkroom trains on "
                         "one: install NVIDIA's current driver, or use a computer that has such a card.",
                         "没有找到 NVIDIA 显卡(nvidia-smi 没有回应)。Darkroom 的训练需要它:"
                         "请安装 NVIDIA 最新驱动,或换一台有 NVIDIA 显卡的电脑。"))
    copy_code(tell)
    make_environment(tell)
    fetch_examples(tell)
    return card


# ------------------------------------------------------------------ the servers

def answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def fetch_json(url: str, token: str = "", timeout: float = 6.0):
    """A JSON answer, or None; with the HTTP status when the server gave one."""
    request = urllib.request.Request(url, headers={"User-Agent": "darkroom-backend"})
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read() or b"{}"), reply.status
    except urllib.error.HTTPError as error:
        return None, error.code
    except (OSError, ValueError):
        return None, 0


def token() -> str:
    """The access token the server made for itself on its first start."""
    env = APP / "scripts" / "local.env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "ACCESS_TOKEN" and value.strip():
                return value.strip()
    return ""


def page_link(token: str) -> str:
    """The address that opens the backend's own page in a browser (viewer/dashboard.html:
    what the headset is doing, the scene as it trains). The proxy gives a key for the
    token, good once and for half a minute, and the address carries that: the token
    itself is in no address. Nothing when the servers do not answer."""
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/login/once", data=b"", method="POST",
                                     headers={"User-Agent": "darkroom-backend"})
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=6) as reply:
            key = json.loads(reply.read() or b"{}").get("key", "")
    except (OSError, ValueError):
        return ""
    return f"http://127.0.0.1:{PORT}/login?once={key}" if key else ""


def port_holder(port: int) -> str:
    """The program listening on a port, as a path, or nothing."""
    script = (f"(Get-Process -Id (Get-NetTCPConnection -LocalPort {port} -State Listen "
              "-ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess "
              "-ErrorAction SilentlyContinue).Path")
    result, out = pair_code.run(["powershell", "-NoProfile", "-Command", script], timeout=20)
    return out.strip().splitlines()[0].strip() if result == 0 and out.strip() else ""


class Servers:
    """The watchdog (scripts/always_on.py run), which starts the two servers and starts
    them again when they stop."""

    def __init__(self):
        self.process = None

    def start(self):
        (APP / "logs").mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [str(PYTHON), "-u", str(APP / "scripts" / "always_on.py"), "run", "--no-update"], cwd=APP,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True,
                           creationflags=NO_WINDOW)
        self.process = None


STARTUP = (Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
           / "darkroom-backend.cmd")


def set_startup(on: bool):
    """Start this program at every login, or stop doing so."""
    if not on:
        STARTUP.unlink(missing_ok=True)
        return
    program = f'"{sys.executable}"' if FROZEN else f'"{sys.executable}" "{Path(__file__).resolve()}"'
    STARTUP.parent.mkdir(parents=True, exist_ok=True)
    STARTUP.write_text(f'@echo off\nstart "Darkroom Backend" {program.replace("%", "%%")}\n', encoding="oem")


# ------------------------------------------------------------------ the window

def window():
    import tkinter as tk
    from tkinter import messagebox

    import ui  # how it looks: launcher/ui.py

    ui.crisp()
    root = tk.Tk()
    root.title("Darkroom Backend")
    try:
        root.iconbitmap(default=str(ICON))  # for this window and what it opens
    except tk.TclError:
        pass
    ui.start(root)
    ui.write_in(CHINESE)
    px = ui.px
    root.configure(background=ui.BG)
    wide = min(px(1080), root.winfo_screenwidth() - px(60))
    high = min(px(730), root.winfo_screenheight() - px(100))
    root.geometry(f"{wide}x{high}")
    root.minsize(min(px(980), wide), min(px(680), high))
    ui.dark_title(root)
    events = queue.Queue()  # from the working threads to the window
    servers = Servers()
    state = {"card": "", "setup": "working", "servers": "", "trainer": "", "tailscale": {}, "public": "",
             "token": "", "closing": False, "guided": False,
             # the page showing, the newest line of the log, and what the pairing code on show was made from
             "page": "home", "last": "", "code": None, "undrawn": "",
             # turning Funnel on: Tailscale is being waited on, the link it asks to have opened, whether it
             # ended without that having been done, and what it said when it failed otherwise
             "funnel_busy": False, "funnel_link": "", "funnel_left": False, "funnel_out": ""}
    closing = threading.Event()  # set when the window closes: a wait on Tailscale ends with it

    def tell(line: str):
        events.put(("log", line))

    # ---- the sidebar: the program's name, its pages, and what holds whichever page is showing
    side = tk.Frame(root, background=ui.SIDE, width=px(244))
    side.pack(side="left", fill="y")
    side.pack_propagate(False)
    brand = tk.Frame(side, background=ui.SIDE)
    brand.pack(fill="x", padx=px(20), pady=(px(24), px(22)))
    small_icon = ui.picture(ICON, px(38), ui.SIDE)
    if small_icon is not None:
        tk.Label(brand, image=small_icon, background=ui.SIDE, borderwidth=0).pack(side="left", padx=(0, px(12)))
    name = tk.Frame(brand, background=ui.SIDE)
    name.pack(side="left")
    ui.Words(name, 13, bold=True, text="Darkroom").pack(anchor="w")
    ui.Words(name, 9, ui.SOFT, text="Backend " + VERSION).pack(anchor="w")

    nav = {}
    for key, sign in (("home", ui.HOME), ("pair", ui.CODE), ("tailscale", ui.GLOBE), ("log", ui.LINES)):
        nav[key] = ui.Nav(side, sign, command=lambda key=key: go(key))
        nav[key].pack(fill="x", padx=px(12), pady=px(2))

    foot = tk.Frame(side, background=ui.SIDE)
    foot.pack(side="bottom", fill="x", padx=px(20), pady=(0, px(20)))
    startup_row = tk.Frame(foot, background=ui.SIDE)
    startup_row.pack(fill="x")
    startup_label = ui.Words(startup_row, 9, ui.SOFT)
    startup_label.pack(side="left")
    ui.Switch(startup_row, STARTUP.is_file(), ui.SIDE, command=set_startup).pack(side="right")
    language = ui.Button(foot, "plain", ui.WORDS, behind=ui.SIDE, small=True)
    language.pack(anchor="w", pady=(px(14), 0))

    # ---- the pages, one showing at a time
    main = tk.Frame(root, background=ui.BG)
    main.pack(side="left", fill="both", expand=True)
    pages, titles = {}, {}

    def page(key: str):
        pages[key] = tk.Frame(main, background=ui.BG)
        head = tk.Frame(pages[key], background=ui.BG)
        head.pack(fill="x", pady=(0, px(18)))
        titles[key] = ui.Words(head, 20, bold=True)
        titles[key].pack(side="left")
        return pages[key], head

    # home: where things stand, and the two things there are to do
    home, _ = page("home")
    hero = ui.Card(home, pad=28)
    hero.pack(fill="x")
    hero.body.columnconfigure(0, weight=1)
    told = tk.Frame(hero.body, background=ui.CARD)
    told.grid(row=0, column=0, sticky="ew")
    headsets = ui.one_of(HEADSETS, px(300), HEADSET_WIDTHS, *HEADSET_SHAPE)  # the headsets it is for
    if headsets is not None:
        sets = tk.Frame(hero.body, background=ui.CARD)
        sets.grid(row=0, column=1, padx=(px(12), 0))
        tk.Label(sets, image=headsets, background=ui.CARD, borderwidth=0).pack()
    caption = ui.Words(told, 9, ui.FAINT, bold=True, text="DARKROOM BACKEND " + VERSION)
    caption.pack(fill="x")
    headline = ui.Words(told, 22, bold=True)
    headline.pack(fill="x", pady=(px(6), px(4)))
    under = ui.Words(told, 10, ui.SOFT)
    under.pack(fill="x")
    ui.wrap(headline, told)
    ui.wrap(under, told)
    acts = tk.Frame(told, background=ui.CARD)
    acts.pack(anchor="w", pady=(px(22), 0))
    page_button = ui.Button(acts, "main", ui.PLAY, behind=ui.CARD)
    page_button.pack(side="left")
    pair_button = ui.Button(acts, "plain", behind=ui.CARD, command=lambda: go("pair"))
    pair_button.pack(side="left", padx=(px(10), 0))
    more_button = ui.Button(acts, "quiet", behind=ui.CARD)

    status_title = ui.Words(home, 12, bold=True)
    status_title.pack(fill="x", pady=(px(24), px(10)))
    tiles = tk.Frame(home, background=ui.BG)
    tiles.pack(fill="x")
    labels, values, dots = {}, {}, {}
    for index, key in enumerate(("card", "setup", "servers", "public")):
        tiles.columnconfigure(index % 2, weight=1, uniform="tile")
        tile = ui.Card(tiles, pad=18)
        tile.grid(row=index // 2, column=index % 2, sticky="nsew", pady=(0, px(12)),
                  padx=(0, px(6)) if index % 2 == 0 else (px(6), 0))
        top = tk.Frame(tile.body, background=ui.CARD)
        top.pack(fill="x")
        dots[key] = ui.Dot(top)
        dots[key].pack(side="left")
        labels[key] = ui.Words(top, 9, ui.SOFT, bold=True)
        labels[key].pack(side="left", padx=(px(8), 0))
        values[key] = ui.Words(tile.body, 11)
        values[key].pack(fill="x", pady=(px(8), 0))
        ui.wrap(values[key], tile.body)
    hint = ui.Words(home, 9, ui.FAINT)
    hint.pack(fill="x", pady=(px(4), 0))
    ui.wrap(hint, home)

    # pairing: the code a headset reads, when there is an address for it to hold
    pair, _ = page("pair")
    pairing = ui.Card(pair, pad=28)
    pairing.pack(fill="x")
    pairing.body.columnconfigure(1, weight=1)
    code_shown = tk.Canvas(pairing.body, background=ui.CARD, highlightthickness=0, borderwidth=0, width=1, height=1)
    pair_told = tk.Frame(pairing.body, background=ui.CARD)
    pair_told.grid(row=0, column=1, sticky="nsew")
    pair_head = ui.Words(pair_told, 15, bold=True)
    pair_head.pack(fill="x")
    pair_how = ui.Words(pair_told, 10, ui.SOFT)
    pair_how.pack(fill="x", pady=(px(10), 0))
    pair_warning = ui.Words(pair_told, 10, ui.WAIT)
    pair_warning.pack(fill="x", pady=(px(14), 0))
    for label in (pair_head, pair_how, pair_warning):
        ui.wrap(label, pair_told)
    pair_more = ui.Button(pair_told, "main", behind=ui.CARD, command=lambda: go("tailscale"))

    # Tailscale: the four steps to an address of its own, ticked as they are done
    setup, _ = page("tailscale")
    intro = ui.Words(setup, 10, ui.SOFT)
    intro.pack(fill="x", pady=(0, px(16)))
    ui.wrap(intro, setup)
    listed = ui.Card(setup, pad=10)
    listed.pack(fill="x")
    steps = []
    for index in range(4):
        if index:
            tk.Frame(listed.body, background=ui.LINE, height=1).pack(fill="x", padx=px(12))
        row = tk.Frame(listed.body, background=ui.CARD)
        row.pack(fill="x", padx=px(12), pady=px(12))
        mark = ui.Step(row, index + 1)
        mark.pack(side="left", anchor="n")
        body = tk.Frame(row, background=ui.CARD)
        body.pack(side="left", fill="x", expand=True, padx=(px(14), 0))
        text = ui.Words(body, 10)
        text.pack(fill="x")
        ui.wrap(text, body)
        steps.append((mark, text, ui.Button(body, "main" if index == 2 else "plain", behind=ui.CARD, small=True)))
    said = ui.Words(setup, 10, ui.WAIT)
    said.pack(fill="x", pady=(px(14), px(8)))
    ui.wrap(said, setup)
    # Tailscale's link, to open by hand or copy where no browser came up
    link_row = tk.Frame(setup, background=ui.BG)
    shown = tk.StringVar()
    field = tk.Frame(link_row, background=ui.RAISED)
    field.pack(side="left", fill="x", expand=True)
    tk.Entry(field, textvariable=shown, state="readonly", readonlybackground=ui.RAISED, foreground=ui.TEXT,
             borderwidth=0, highlightthickness=0, font=(ui.MONO, 10), selectbackground=ui.ACCENT,
             selectforeground=ui.ON_ACCENT).pack(fill="x", padx=px(10), pady=px(7))
    copy = ui.Button(link_row, "plain", ui.COPY, small=True)
    copy.pack(side="left", padx=(px(8), 0))

    # the log: what the set-up says as it goes
    logs, logs_head = page("log")
    logs_button = ui.Button(logs_head, "plain", ui.FOLDER,
                            command=lambda: os.startfile(APP / "logs") if (APP / "logs").is_dir() else None)  # noqa: S606
    logs_button.pack(side="right")
    console = ui.Card(logs, pad=14, stretch=True)
    console.pack(fill="both", expand=True)
    log = tk.Text(console.body, state="disabled", wrap="word", font=(ui.MONO, 9), background=ui.CARD,
                  foreground="#c9c9cf", borderwidth=0, highlightthickness=0, padx=px(4), pady=px(2),
                  selectbackground=ui.ACCENT, selectforeground=ui.ON_ACCENT, cursor="arrow")
    bar = ui.Scroll(console.body, log.yview)
    log.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    log.pack(side="left", fill="both", expand=True)

    def go(key: str):
        """Show a page."""
        state["page"] = key
        for name, frame in pages.items():
            if name == key:
                frame.pack(fill="both", expand=True, padx=px(36), pady=(px(26), px(22)))
            else:
                frame.pack_forget()
        paint()

    def colour(key: str, how: str):
        dots[key].show({"ok": ui.GOOD, "wait": ui.WAIT, "bad": ui.BAD}.get(how, ui.IDLE))

    def paint():
        """Everything the window says, from `state`, in the language chosen."""
        setup_is, tail = state["setup"], state["tailscale"]
        up, reached = state["servers"] == "up", state["public"] == "ok"
        why = (say("Tailscale is not installed: see the setup", "尚未安装 Tailscale,见配置教程") if not tail.get("installed")
               else say("Tailscale is not signed in: see the setup", "Tailscale 尚未登录,见配置教程") if not tail.get("signed_in")
               else say("Funnel is not on yet: see the setup", "Funnel 尚未打开,见配置教程") if not tail.get("funnel")
               else state["public"] or say("checking...", "检查中…"))

        for key, text in (("home", say("Home", "概览")), ("pair", say("Pair a headset", "绑定头显")),
                          ("tailscale", say("Tailscale setup", "Tailscale 配置教程")), ("log", say("Log", "日志"))):
            nav[key].show(text, chosen=state["page"] == key)
            titles[key].say(text)
        nav["tailscale"].show(dot=ui.WAIT if up and not reached else "")
        nav["log"].show(dot=ui.BAD if setup_is not in ("working", "ready") else "")
        startup_label.say(say("Start with Windows", "开机自动启动"))
        language.say("中文" if not CHINESE else "English")

        # home: one line for where things stand, and what there is to do about it
        more = None
        if setup_is == "working":
            head = say("Getting ready", "正在准备")
            below = state["last"] or say("Making the environment: the log has each step.", "正在准备运行环境,每一步都记在日志里。")
            more = (say("See the log", "查看日志"), "log")
        elif setup_is != "ready":
            head, below = say("Something is in the way", "出了点问题"), setup_is
            more = (say("See the log", "查看日志"), "log")
        elif not up:
            head, below = say("Starting the servers", "正在启动服务器"), state["servers"] or say("not started yet", "尚未启动")
        elif not reached:
            head, below = say("One step left: a public address", "还差一步:公网地址"), why
            more = (say("Tailscale setup", "Tailscale 配置教程"), "tailscale")
        else:
            head = {"loading": say("Loading a scan", "正在载入扫描"), "training": say("Training a scene", "正在训练场景"),
                    "done": say("A scene has been trained", "一个场景已训练完")}.get(
                        state["trainer"], say("Ready for a headset", "可以连接头显了"))
            below = say(f"Reached from outside at {tail.get('address', '')}", f"已从外部连通:{tail.get('address', '')}")
        headline.say(head)
        under.say(below)
        page_button.say(say("Open the dashboard", "打开面板"))
        page_button.enable(up)
        pair_button.say(say("Pair a headset", "绑定头显"))
        pair_button.enable(reached and bool(state["token"]))
        if more is None:
            more_button.pack_forget()
        else:
            more_button.say(more[0])
            more_button.command = lambda where=more[1]: go(where)
            more_button.pack(side="left", padx=(px(6), 0))

        status_title.say(say("Status", "状态"))
        labels["card"].say(say("Graphics card", "显卡"))
        labels["setup"].say(say("Environment", "运行环境"))
        labels["servers"].say(say("Servers", "服务器"))
        labels["public"].say(say("Public address", "公网地址"))
        hint.say(say(
            "Leave this window open while you use the headset: closing it stops the servers. "
            "The headset app is the same for every computer: it learns this one from the QR code under "
            "\"Pair a headset\". The dashboard opens in your browser and shows what the headset is doing "
            "and the scene as it trains.",
            "使用头显期间请保持这个窗口开着:关掉它服务器就停了。头显 app 对所有电脑都是同一个,"
            "它通过\"绑定头显\"里的二维码认识这台电脑。面板会在浏览器里打开,显示头显正在做什么,"
            "以及场景训练的实时画面。"))

        values["card"].say(state["card"] or say("looking...", "检测中…"))
        colour("card", "ok" if state["card"] else "wait")

        values["setup"].say({"working": say("being made: see the log", "正在准备,进度见日志"),
                                        "ready": say("ready", "已就绪")}.get(setup_is, setup_is))
        colour("setup", "ok" if setup_is == "ready" else "wait" if setup_is == "working" else "bad")

        if up:
            trainer = state["trainer"]
            running = {"idle": say("running, waiting for a scan", "运行中,等待扫描"),
                       "loading": say("running: a scan is being loaded", "运行中:正在载入扫描"),
                       "training": say("running: training a scene", "运行中:正在训练场景"),
                       "done": say("running: a scene has been trained", "运行中:一个场景已训练完")}
            values["servers"].say(running.get(trainer, say("running", "运行中")))
            colour("servers", "ok")
        else:
            values["servers"].say(state["servers"] or say("not started yet", "尚未启动"))
            colour("servers", "wait" if setup_is in ("working", "ready") else "bad")

        if reached:
            values["public"].say(say(f"{tail.get('address', '')}  (reached from outside)",
                                                f"{tail.get('address', '')}  (已从外部连通)"))
            colour("public", "ok")
        else:
            values["public"].say(why)
            colour("public", "wait" if tail.get("funnel") else "bad")

        paint_pairing(up, reached, why)
        paint_setup()
        logs_button.say(say("Open the logs folder", "打开日志文件夹"))

    def paint_pairing(up: bool, reached: bool, why: str):
        """The pairing code, only while its page is the one showing and there is an
        address for it to hold; otherwise what is still missing."""
        tail = state["tailscale"]
        if reached and state["token"] and state["page"] == "pair":
            made_from = (tail.get("address", ""), state["token"])
            if state["code"] != made_from:
                state["code"] = made_from
                try:
                    text = pair_code.payload(made_from[0], made_from[1], socket.gethostname())
                    picture = io.BytesIO()
                    pair_code.code(text).save(picture, kind="png", scale=max(4, round(6 * ui.SCALE)), border=4)
                    image = tk.PhotoImage(data=base64.b64encode(picture.getvalue()))
                except Exception as error:  # noqa: BLE001  (said on the page; the window goes on)
                    state["undrawn"] = f"{type(error).__name__}: {error}"
                else:
                    state["undrawn"] = ""
                    edge = image.width() + 2 * px(10)
                    code_shown.configure(width=edge, height=edge)
                    code_shown.delete("all")
                    ui.rounded(code_shown, 0, 0, edge, edge, px(12), "#ffffff", ui.CARD)
                    code_shown.create_image(edge // 2, edge // 2, image=image)
                    code_shown.image = image  # kept, or Tk forgets the picture
            pair_more.pack_forget()
            if state["undrawn"]:
                code_shown.grid_remove()
                pair_head.say(say("The code could not be drawn", "二维码画不出来"))
                pair_how.say(state["undrawn"])
                pair_warning.say("")
                return
            code_shown.grid(row=0, column=0, padx=(0, px(28)))
            pair_head.say(say("Look at this code through the headset", "戴上头显,看这个二维码"))
            pair_how.say(say(
                "Put the headset on and open Darkroom. A headset that has no computer yet looks for this code by "
                "itself; to move one from another computer, open its menu and pick Computer. Look straight at the "
                "code from about half a metre; if it is not read, lower the screen's brightness.",
                "戴上头显并打开 Darkroom。还没有绑定电脑的头显会自己找这个二维码;要把已绑定别的电脑的头显换过来,"
                "打开头显里的菜单,选择\"电脑\"。在约半米处正对二维码看;读不出来就把屏幕亮度调低一些。"))
            pair_warning.say(say(
                "The code holds this computer's access token: do not post a picture of it.",
                "二维码里有这台电脑的访问令牌:不要把它的照片发到网上。"))
            return
        if state["code"] is not None:
            code_shown.delete("all")
            code_shown.image = None
            state["code"] = None
        code_shown.grid_remove()
        pair_warning.say("")
        if reached and state["token"]:
            return  # another page is showing
        pair_head.say(say("No code to show yet", "现在还没有二维码"))
        if not up:
            pair_how.say(say(
                "The code holds the address a headset reaches this computer at. The servers are not running yet.",
                "二维码里是头显用来连到这台电脑的地址。服务器还没有运行起来。"))
            pair_more.pack_forget()
        else:
            pair_how.say(say(
                "The code holds the address a headset reaches this computer at, and there is none yet: ",
                "二维码里是头显用来连到这台电脑的地址,而现在还没有这个地址:") + why + say(".", "。"))
            pair_more.say(say("Tailscale setup", "Tailscale 配置教程"))
            pair_more.pack(anchor="w", pady=(px(18), 0))

    # ---- the Tailscale setup
    def copy_link():
        root.clipboard_clear()
        root.clipboard_append(state["funnel_link"])

    def funnel():
        # The first time on an account Tailscale prints a link and waits until Funnel has been allowed
        # there, so it is listened to while it runs: the link is opened as soon as it is said, and the
        # command is left to finish by itself once the person has agreed in the browser.
        if state["funnel_busy"]:
            if state["funnel_link"]:
                webbrowser.open(state["funnel_link"])  # the page again, for whoever closed it
            return
        state.update(funnel_busy=True, funnel_link="", funnel_left=False, funnel_out="")

        def work():
            ok, out = pair_code.start_funnel(PORT, heard=lambda said: events.put(("funnel_said", said)),
                                             stop=closing)
            events.put(("funnel", (ok, out)))
        threading.Thread(target=work, daemon=True).start()
        paint_setup()

    copy.command = copy_link
    steps[0][2].command = lambda: webbrowser.open(TAILSCALE_DOWNLOAD)
    steps[2][2].command = funnel

    def paint_setup():
        tail = state["tailscale"]
        intro.say(say(
            "A headset reaches this computer over the internet through Tailscale Funnel: a free service "
            "that gives the computer an HTTPS address of its own. It is set up once, with an account of "
            "your own; this page follows along and ticks each step when it is done.",
            "头显通过 Tailscale Funnel 从互联网连到这台电脑:这是一项免费服务,给这台电脑一个自己的 HTTPS 地址。"
            "只需用你自己的账号配置一次;这一页会跟着检查,每完成一步自动打勾。"))
        done = [bool(tail.get("installed")), bool(tail.get("signed_in")), bool(tail.get("funnel")),
                state["public"] == "ok"]
        sentences = [
            (say("Install Tailscale on this computer.", "在这台电脑上安装 Tailscale。"),
             say("Open the download page", "打开下载页面")),
            (say("Sign in: click the Tailscale icon near the clock and choose Log in. Any account works "
                 "(Google, Microsoft, GitHub...). Then, in its menu under Preferences, tick \"Run unattended\", "
                 "so that it stays connected when nobody is signed in to Windows.",
                 "登录:点击任务栏时钟旁的 Tailscale 图标,选择 Log in。任何账号都可以(Google、Microsoft、GitHub 等)。"
                 "然后在它的菜单 Preferences 里勾选\"Run unattended\",这样没人登录 Windows 时它也保持连接。"), ""),
            (say("Turn Funnel on for port 6006. The first time, Tailscale asks for Funnel to be allowed on "
                 "your account: a page opens in your browser, agree there, and this step finishes by itself.",
                 "为 6006 端口打开 Funnel。第一次使用时,Tailscale 要你在账号上允许 Funnel:"
                 "浏览器会打开一个网页,在那里点同意,这一步会自己完成。"),
             say("Open the page again", "重新打开网页") if state["funnel_busy"] and state["funnel_link"]
             else say("Turn Funnel on", "打开 Funnel")),
            (say("The address is reached from outside" + (f": {tail.get('address')}" if tail.get("address") else "")
                 + ". This is checked by itself once the servers are running; a new address can take a few "
                 "minutes to work the first time.",
                 "从外部能连到这个地址" + (f":{tail.get('address')}" if tail.get("address") else "")
                 + "。服务器启动后会自动检查;新地址第一次生效可能要等几分钟。"), ""),
        ]
        for (mark, text, button), finished, (sentence, action) in zip(steps, done, sentences):
            mark.show(finished)
            text.say(sentence)
            text.configure(foreground=ui.SOFT if finished else ui.TEXT)
            if action and not finished:
                button.say(action)
                button.pack(anchor="w", pady=(px(10), 0))
            else:
                button.pack_forget()
        steps[2][2].enable(not (state["funnel_busy"] and not state["funnel_link"]))
        # Under the steps: Tailscale waiting to be allowed, or what it said when it did not work.
        link = state["funnel_link"]
        if state["funnel_busy"] and link:
            said.say(say(
                "Tailscale is waiting for Funnel to be allowed on your account. A page has been opened in your "
                "browser: agree there, and this step finishes by itself. If no page came up, open this link:",
                "Tailscale 正在等你在账号上允许 Funnel。浏览器里已经打开了一个网页:在那里点同意,这一步会自己完成。"
                "如果网页没有打开,请手动打开这个链接:"))
        elif state["funnel_busy"]:
            said.say(say("Asking Tailscale…", "正在询问 Tailscale…"))
        elif state["funnel_left"]:
            said.say(say(
                "Funnel has not been allowed on your account yet. Open this link, agree, then press the button "
                "again:", "账号上还没有允许 Funnel。打开这个链接并同意,然后再点一次按钮:"))
        else:
            said.say(state["funnel_out"])
        copy.say(say("Copy", "复制"))
        shown.set(link)
        if link:
            link_row.pack(fill="x")
        else:
            link_row.pack_forget()

    def toggle_language():
        global CHINESE
        CHINESE = not CHINESE
        ui.write_in(CHINESE)
        paint()

    language.command = toggle_language

    # ---- the backend's own page
    def open_page():
        def work():
            link = page_link(state["token"])
            if link:
                webbrowser.open(link)
            else:
                tell(say("The dashboard could not be opened: the servers do not answer.",
                         "打不开面板:服务器没有回应。"))
        threading.Thread(target=work, daemon=True).start()

    page_button.command = open_page

    # ---- the work, on threads of its own
    def prepare():
        try:
            card = set_up(tell)
            events.put(("card", card))
            holder = port_holder(PORT) if answers(PORT) else ""
            # A server left over from this program's own last run is ended by the watchdog;
            # anything else on the port is somebody else's and is not touched.
            if holder and not holder.lower().startswith(str(HOME).lower()):
                events.put(("held", holder))
                return
            events.put(("ready", None))
        except Failed as error:
            events.put(("failed", str(error)))
        except Exception as error:  # noqa: BLE001  (said in the window, not lost with the thread)
            events.put(("failed", f"{type(error).__name__}: {error}"))

    def watch():
        """Every few seconds: are the servers up, is Tailscale set up, is the address
        reached from outside."""
        asked_outside = 0.0
        while not state["closing"]:
            found = {}
            if state["setup"] == "ready":
                found["token"] = token()
                status, code = fetch_json(f"http://127.0.0.1:{PORT}/scan/status", found["token"], 4)
                trainer, _ = fetch_json(f"http://127.0.0.1:{TRAIN_PORT}/api/status", "", 4)
                found["servers"] = "up" if status is not None and trainer is not None else (
                    say("starting (the first start takes a minute)", "正在启动(第一次要一分钟左右)") if servers.running()
                    else say("stopped", "已停止"))
                found["trainer"] = (trainer or {}).get("state", "")
            tail = pair_code.tailscale_state()
            found["tailscale"] = tail
            if tail.get("address") and found.get("servers") == "up":
                if state["public"] != "ok" or time.time() - asked_outside > 60:
                    asked_outside = time.time()
                    answer, code = fetch_json(tail["address"] + "/scan/status", found.get("token", ""), 12)
                    found["public"] = "ok" if answer is not None else (
                        say("the address answers, but refuses the access token", "地址有回应,但拒绝了访问令牌") if code in (401, 403)
                        else say("not reached from outside yet", "还不能从外部连通"))
                    if answer is not None:
                        tail["funnel"] = True  # it works, whatever Tailscale's own listing looked like
            elif not tail.get("address"):
                found["public"] = ""
            events.put(("found", found))
            time.sleep(3)

    def pump():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == "log":
                    state["last"] = value.strip()
                    log.configure(state="normal")
                    log.insert("end", value + "\n")
                    log.see("end")
                    log.configure(state="disabled")
                elif kind == "card":
                    state["card"] = value
                elif kind == "ready":
                    state["setup"] = "ready"
                    servers.start()
                    tell(say("The environment is ready; starting the servers", "环境已就绪,正在启动服务器"))
                elif kind == "held":
                    state["setup"] = say("ports in use by another program", "端口被别的程序占用")
                    messagebox.showwarning("Darkroom Backend", say(
                        f"Port {PORT} is in use by another program:\n{value}\n\nIf it is a Darkroom server you "
                        "started by hand, stop it (and python scripts/always_on.py uninstall), then open this "
                        "program again.",
                        f"{PORT} 端口被另一个程序占用:\n{value}\n\n如果那是你手动启动的 Darkroom 服务器,请先停掉它"
                        "(并运行 python scripts/always_on.py uninstall),然后重新打开本程序。"))
                elif kind == "failed":
                    state["setup"] = value
                    tell(value)
                elif kind == "funnel_said":  # Tailscale has said more while it runs
                    link = pair_code.funnel_link(value)
                    if link and link != state["funnel_link"]:
                        state["funnel_link"] = link
                        webbrowser.open(link)
                elif kind == "funnel":  # it has ended
                    ok, out = value
                    link = "" if ok else pair_code.funnel_link(out)
                    state.update(funnel_busy=False, funnel_link=link, funnel_left=bool(link),
                                 funnel_out="" if ok or link else out[:600])
                elif kind == "found":
                    state.update(value)
                    tail = state["tailscale"]
                    if state["setup"] == "ready" and state["servers"] == "up" and not state["guided"] \
                            and state["public"] != "ok":
                        state["guided"] = True  # once: to the setup, for whoever has not done it
                        if not (tail.get("installed") and tail.get("signed_in") and tail.get("funnel")):
                            go("tailscale")
                paint()
        except queue.Empty:
            pass
        finally:  # whatever went wrong above, the window goes on being told
            if not state["closing"]:
                root.after(300, pump)

    def close():
        if state["trainer"] in ("training", "loading") and not messagebox.askyesno("Darkroom Backend", say(
                "A scene is being trained. Stop the servers and close?", "正在训练场景。要停止服务器并关闭吗?")):
            return
        state["closing"] = True
        closing.set()
        servers.stop()
        root.destroy()

    # Something going wrong in the window itself is said in the log, where it can be read:
    # the exe has no console for Tk to print it to.
    root.report_callback_exception = lambda kind, error, trace: tell(f"{kind.__name__}: {error}")
    root.protocol("WM_DELETE_WINDOW", close)
    go("home")
    threading.Thread(target=prepare, daemon=True).start()
    threading.Thread(target=watch, daemon=True).start()
    root.after(300, pump)
    root.mainloop()
    servers.stop()


def main():
    global CHINESE
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", action="store_true",
                        help="make the environment, saying what is done, and stop there")
    parser.add_argument("--no-card", action="store_true", help="with --setup: go on without an NVIDIA card")
    args = parser.parse_args()
    CHINESE = system_is_chinese()
    if args.setup:
        try:
            card = set_up(lambda line: print(line, flush=True), need_card=not args.no_card)
        except Failed as error:
            sys.exit(str(error))
        print(f"ready: {card or 'no NVIDIA card'}; {PYTHON}")
        return
    if os.name != "nt" and not os.environ.get("DARKROOM_TRY"):
        sys.exit("Darkroom Backend is for Windows")
    window()


if __name__ == "__main__":
    main()
