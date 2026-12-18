#!/usr/bin/env python3
"""Darkroom Backend: the training server of Darkroom as one program for Windows.

Double-clicking it does what docs/deployment.md does by hand on a computer with an NVIDIA
graphics card:

  1. the first time, asks for a folder to keep everything in, and makes a Python
     environment of its own there with PyTorch and gsplat (about 6 GB on disk, downloaded once);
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
import words  # noqa: E402  (beside this file: what the window says in other languages)

# The program's icon (make_icon.py draws it): the exe has it from the build, and the
# windows wear it too, in place of Tk's own.
ART = Path(getattr(sys, "_MEIPASS", "")) if FROZEN else Path(__file__).resolve().parent
ICON = ART / "darkroom.ico"
# The picture of the headsets on the window's home page, as make_headsets.py lays it out:
# several widths side by side, each in the same shape.
HEADSETS, HEADSET_WIDTHS, HEADSET_SHAPE = ART / "headsets.png", (300, 375, 450, 600), (25, 16)

BASE = Path(os.environ.get("DARKROOM_HOME") or Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Darkroom")
SETTINGS = BASE / "settings.json"  # what the person chose: where everything is kept, the language
# Everything the program keeps is in one folder, which the person picks the first time the window
# opens (place): the server's code with its scans, scenes and logs, and the Python environment, 6 GB
# of it. Until one is picked, and for --setup with none picked, it is the folder the settings are in.
HOME = BASE
APP = HOME / "app"          # the server's code, and what it keeps: scans, scenes, logs
ENV = HOME / "env"          # its Python environment
TOOLS = HOME / "tools"
PYTHON = ENV / "Scripts" / "python.exe"
READY = ENV / "darkroom-ready.txt"
SCENES = ("captures", "scenes", "recordings")  # in APP: the scans received, the scenes built from them, recorded runs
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

LANGUAGE = "en"  # one of words.LANGUAGES; English until the person picks another


def say(english: str, chinese: str, **values) -> str:
    """The words in the language chosen. English and Chinese are given where they are said; the other
    languages are looked up by the English (words.py). `values` fill the {names} in them."""
    text = english if LANGUAGE == "en" else chinese if LANGUAGE == "zh" else \
        words.OTHER.get(english, {}).get(LANGUAGE, english)
    return text.format(**values) if values else text


def read_settings() -> dict:
    try:
        found = json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def write_settings(**changed):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps({**read_settings(), **changed}, indent=2, ensure_ascii=False), encoding="utf-8")


def place(folder):
    """Say where everything is kept, or is to be."""
    global HOME, APP, ENV, TOOLS, PYTHON, READY
    HOME = Path(folder)
    APP, ENV, TOOLS = HOME / "app", HOME / "env", HOME / "tools"
    PYTHON, READY = ENV / "Scripts" / "python.exe", ENV / "darkroom-ready.txt"


def environment_at(folder) -> str:
    """The environment in a folder the program could keep its things in: "ready" (one made
    to this program's recipe, used as it is), "other" (one unfinished, or made to an older
    recipe: it is made again there) or "none"."""
    folder = Path(folder)
    marker, python = folder / "env" / "darkroom-ready.txt", folder / "env" / "Scripts" / "python.exe"
    try:
        if marker.is_file() and marker.read_text() == RECIPE and python.is_file():
            return "ready"
    except OSError:
        pass
    return "other" if (folder / "env").exists() else "none"


def folder_for(chosen) -> Path:
    """The program's folder, for a folder the person picked: that folder if it is Darkroom's
    already, by its name or by what is in it, and a Darkroom folder inside it otherwise, so that
    picking D:\\ does not scatter its things over the drive."""
    chosen = Path(chosen)
    if chosen.name.lower() == "darkroom" or environment_at(chosen) != "none":
        return chosen
    return chosen / "Darkroom"


def free_space(folder) -> int:
    """Bytes free on the drive a folder is on, or would be; -1 when that cannot be told."""
    for place in (Path(folder), *Path(folder).parents):
        if place.exists():
            try:
                return shutil.disk_usage(place).free
            except OSError:
                return -1
    return -1


def amount(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def size_of(*folders) -> int:
    total = 0
    for folder in folders:
        for root, _, files in os.walk(folder):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return total


def leftovers() -> list:
    """Files that making the environment left behind, and the logs."""
    found = [file for folder in (HOME / "cache", APP / "logs") for file in folder.rglob("*") if file.is_file()]
    return found + [file for file in TOOLS.glob("*.zip*") if file.is_file()]


def kept() -> dict:
    """How much is on disk, in bytes: "scenes" (the scans, the scenes built from them and the
    recorded runs) and "cache" (leftovers())."""
    cache = 0
    for file in leftovers():
        try:
            cache += file.stat().st_size
        except OSError:
            pass
    return {"scenes": size_of(*(APP / name for name in SCENES)), "cache": cache}


def delete_scenes():
    for name in SCENES:
        shutil.rmtree(APP / name, ignore_errors=True)
        (APP / name).mkdir(parents=True, exist_ok=True)  # the servers expect the folders, empty or not


def delete_cache():
    for file in leftovers():
        try:
            file.unlink()
        except OSError:
            pass  # a log that a running server is writing stays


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
        raise Failed(say("Could not download {url}: {error}", "下载失败 {url}:{error}", url=url, error=error)) from error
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
        (f"Python {PYTHON_VERSION}",
         [str(uv), "venv", "--python", PYTHON_VERSION, "--allow-existing", str(ENV)]),
        (say("PyTorch with CUDA (the large one: 2.5 GB)", "带 CUDA 的 PyTorch(最大的一项:2.5 GB)"),
         [str(uv), "pip", "install", "--python", str(PYTHON), *TORCH]),
        ("gsplat", [str(uv), "pip", "install", "--python", str(PYTHON), GSPLAT]),
        (say("The other packages", "其余依赖"), [str(uv), "pip", "install", "--python", str(PYTHON), *OTHERS]),
    ]
    for name, command in steps:
        tell(say("Installing: {name}", "正在安装:{name}", name=name))
        if stream(command, tell, env=env) != 0:
            raise Failed(say("Installing {name} failed. The lines above say why; starting the program again tries again.",
                             "安装 {name} 失败,原因见上面几行;重新打开程序会再试一次。", name=name))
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


def forget_scene(token: str):
    """Have the servers, if they are running, let go of the scan and the scene they hold."""
    for url, key in ((f"http://127.0.0.1:{PORT}/scan/reset", token), (f"http://127.0.0.1:{TRAIN_PORT}/api/reset", "")):
        request = urllib.request.Request(url, data=b"{}", method="POST", headers={
            "User-Agent": "darkroom-backend", "Content-Type": "application/json"})
        if key:
            request.add_header("Authorization", "Bearer " + key)
        try:
            urllib.request.urlopen(request, timeout=6).close()
        except OSError:
            pass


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
    from tkinter import filedialog

    import ui  # how it looks: launcher/ui.py

    ui.crisp()
    root = tk.Tk()
    root.title("Darkroom Backend")
    try:
        root.iconbitmap(default=str(ICON))  # for this window and what it opens
    except tk.TclError:
        pass
    ui.start(root)
    ui.write_in(LANGUAGE)
    px = ui.px
    root.configure(background=ui.BG)
    wide = min(px(1080), root.winfo_screenwidth() - px(60))
    high = min(px(730), root.winfo_screenheight() - px(100))
    root.geometry(f"{wide}x{high}")
    root.minsize(min(px(980), wide), min(px(680), high))
    ui.dark_title(root)
    events = queue.Queue()  # from the working threads to the window
    servers = Servers()
    first = not read_settings().get("folder")  # nobody has said yet where the program is to keep its things
    state = {"card": "", "setup": "choose" if first else "working", "servers": "", "trainer": "", "tailscale": {},
             "public": "", "token": "", "closing": False, "guided": False,
             # the page showing, the newest line of the log, and what the pairing code on show was made from
             "page": "home", "last": "", "code": None, "undrawn": "",
             # the folder offered to keep everything in until one is settled on, and why it would not do
             "offered": HOME, "unfit": "",
             # how much the program keeps on disk (kept()), once it has been measured
             "kept": None, "measuring": False,
             # turning Funnel on: Tailscale is being waited on, the link it asks to have opened, whether it
             # ended without that having been done, and what it said when it failed otherwise
             "funnel_busy": False, "funnel_link": "", "funnel_left": False, "funnel_out": ""}
    closing = threading.Event()  # set when the window closes: a wait on Tailscale ends with it

    def tell(line: str):
        events.put(("log", line))

    # ---- the sidebar: the program's name and its pages, the settings last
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
    nav["settings"] = ui.Nav(side, ui.GEAR, command=lambda: go("settings"))
    nav["settings"].pack(side="bottom", fill="x", padx=px(12), pady=(px(2), px(16)))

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

    def field(parent):
        """A line of text that can be selected and copied but not changed, and what holds it."""
        held = tk.StringVar()
        frame = tk.Frame(parent, background=ui.RAISED)
        tk.Entry(frame, textvariable=held, state="readonly", readonlybackground=ui.RAISED, foreground=ui.TEXT,
                 borderwidth=0, highlightthickness=0, font=(ui.MONO, 10), selectbackground=ui.ACCENT,
                 selectforeground=ui.ON_ACCENT).pack(fill="x", padx=px(10), pady=px(7))
        return frame, held

    tongues = [(code, called, ui.family_of(code)) for code, called in words.LANGUAGES]
    drops = []  # the choice of language, wherever it is shown

    def languages(parent, behind: str):
        """The language in use, on a button that drops the list of them down, each in its own writing."""
        drops.append(ui.Dropdown(parent, tongues, behind, command=lambda code: speak(code)))
        return drops[-1]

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
    ui.Words(told, 9, ui.FAINT, bold=True, text="DARKROOM BACKEND " + VERSION).pack(fill="x")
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
    pair_how = ui.Words(pair_told, 10, ui.SOFT)       # what is missing, when there is no code to show
    pair_warning = ui.Words(pair_told, 10, ui.WAIT)   # and, with the code, what not to do with it
    for label in (pair_head, pair_how, pair_warning):
        ui.wrap(label, pair_told)
    pair_more = ui.Button(pair_told, "main", behind=ui.CARD, command=lambda: go("tailscale"))

    # Tailscale: the four steps to an address of its own, ticked as they are done
    setup, _ = page("tailscale")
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
    link_field, shown = field(link_row)
    link_field.pack(side="left", fill="x", expand=True)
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

    # the first time: where the environment is to go, before anything is made
    welcome, _ = page("welcome")
    asked = ui.Card(welcome, pad=28)
    asked.pack(fill="x")
    where_head = ui.Words(asked.body, 15, bold=True)
    where_head.pack(fill="x", pady=(0, px(16)))
    offer_row = tk.Frame(asked.body, background=ui.CARD)
    offer_row.pack(fill="x")
    offer_field, offered = field(offer_row)
    offer_field.pack(side="left", fill="x", expand=True)
    offer_button = ui.Button(offer_row, "plain", ui.FOLDER, behind=ui.CARD, small=True)
    offer_button.pack(side="left", padx=(px(8), 0))
    offer_trouble = ui.Words(asked.body, 10, ui.WAIT)  # said only when the folder will not do, or hardly
    ui.wrap(offer_trouble, asked.body)
    begin_button = ui.Button(asked.body, "main", behind=ui.CARD)
    begin_button.pack(anchor="w", pady=(px(22), 0))
    spoken = ui.Card(welcome, pad=28)
    spoken.pack(fill="x", pady=(px(12), 0))
    spoken_head = ui.Words(spoken.body, 12, bold=True)
    spoken_head.pack(fill="x", pady=(0, px(12)))
    languages(spoken.body, ui.CARD).pack(anchor="w")

    # the settings: what holds whichever page is showing
    settings, _ = page("settings")
    options = ui.Card(settings, pad=10)
    options.pack(fill="x")
    option = {}

    def offer(key: str):
        """A row of the settings: its name and a line about it on the left, room for what changes it on the right."""
        if option:
            tk.Frame(options.body, background=ui.LINE, height=1).pack(fill="x", padx=px(14))
        row = tk.Frame(options.body, background=ui.CARD)
        row.pack(fill="x", padx=px(14), pady=px(14))
        right = tk.Frame(row, background=ui.CARD)
        right.pack(side="right", padx=(px(16), 0))
        left = tk.Frame(row, background=ui.CARD)
        left.pack(side="left", fill="x", expand=True)
        called = ui.Words(left, 10, bold=True)
        called.pack(fill="x")
        about = ui.Words(left, 9, ui.SOFT)
        ui.wrap(about, left)
        option[key] = (called, about)
        return left, right

    _, right = offer("startup")
    ui.Switch(right, STARTUP.is_file(), ui.CARD, command=set_startup).pack()
    _, right = offer("language")
    languages(right, ui.CARD).pack()
    _, right = offer("environment")
    place_button = ui.Button(right, "plain", ui.FOLDER, behind=ui.CARD, small=True)
    place_button.pack()
    _, right = offer("scenes")
    scenes_button = ui.Button(right, "danger", behind=ui.CARD, small=True, command=lambda: delete("scenes"))
    scenes_button.pack()
    _, right = offer("cache")
    cache_button = ui.Button(right, "plain", behind=ui.CARD, small=True, command=lambda: delete("cache"))
    cache_button.pack()

    def go(key: str):
        """Show a page. Until it has been said where the environment goes, only that question and the settings."""
        if state["setup"] == "choose" and key != "settings":
            key = "welcome"
        elif key == "welcome":
            key = "home"
        state["page"] = key
        for name, frame in pages.items():
            if name == key:
                frame.pack(fill="both", expand=True, padx=px(36), pady=(px(26), px(22)))
            else:
                frame.pack_forget()
        if key == "settings":
            measure()
        paint()

    def colour(key: str, how: str):
        dots[key].show({"ok": ui.GOOD, "wait": ui.WAIT, "bad": ui.BAD}.get(how, ui.IDLE))

    def about_place(folder) -> tuple:
        """What is at a folder the environment could go in, in a sentence, and whether that is bad news."""
        found, free = environment_at(folder), free_space(folder)
        said = {"ready": say("An environment is already there: it is used as it is, and nothing is downloaded.",
                             "这里已经有装好的环境:直接使用,不用下载。"),
                "other": say("An unfinished or older environment is there: it is made again in that folder, about 3 GB to download.",
                             "这里有一个没装完或旧版本的环境:会在这个文件夹里重新装好,需下载约 3 GB。"),
                "none": say("Nothing is there yet: the environment is made in that folder, about 3 GB to download and 6 GB on disk.",
                            "这里还没有环境:会装在这个文件夹里,下载约 3 GB,占用约 6 GB。")}[found]
        short = found != "ready" and 0 <= free < 8e9
        if short:
            said += " " + say("That drive has only {free} free.", "该磁盘只剩 {free} 可用。", free=amount(free))
        elif free >= 0:
            said += " " + say("{free} free on that drive.", "该磁盘可用空间 {free}。", free=amount(free))
        return said, short

    def paint():
        """Everything the window says, from `state`, in the language chosen."""
        setup_is, tail = state["setup"], state["tailscale"]
        choosing = setup_is == "choose"
        up, reached = state["servers"] == "up", state["public"] == "ok"
        busy = state["trainer"] in ("training", "loading")
        why = (say("Tailscale is not installed: see the setup", "尚未安装 Tailscale,见配置教程") if not tail.get("installed")
               else say("Tailscale is not signed in: see the setup", "Tailscale 尚未登录,见配置教程") if not tail.get("signed_in")
               else say("Funnel is not on yet: see the setup", "Funnel 尚未打开,见配置教程") if not tail.get("funnel")
               else state["public"] or say("checking...", "检查中…"))

        for key, text in (("home", say("Home", "概览")), ("pair", say("Pair a headset", "绑定头显")),
                          ("tailscale", say("Tailscale setup", "Tailscale 配置教程")), ("log", say("Log", "日志")),
                          ("settings", say("Settings", "设置"))):
            nav[key].show(text, chosen=state["page"] == key)
            nav[key].enable(key == "settings" or not choosing)
            titles[key].say(text)
        titles["welcome"].say(say("Welcome", "欢迎"))
        nav["tailscale"].show(dot=ui.WAIT if up and not reached else "")
        nav["log"].show(dot=ui.BAD if setup_is not in ("choose", "working", "ready") else "")
        for drop in drops:
            drop.show(LANGUAGE)

        # home: one line for where things stand, and what there is to do about it
        more = None
        if setup_is in ("choose", "working"):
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
            below = say("Reached from outside at {address}", "已从外部连通:{address}", address=tail.get("address", ""))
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

        values["card"].say(state["card"] or say("looking...", "检测中…"))
        colour("card", "ok" if state["card"] else "wait")

        making = {"choose": say("not chosen yet where it goes", "还没有选择安装位置"),
                  "working": say("being made: see the log", "正在准备,进度见日志"), "ready": say("ready", "已就绪")}
        values["setup"].say(making.get(setup_is, setup_is))
        colour("setup", "ok" if setup_is == "ready" else "wait" if setup_is in ("choose", "working") else "bad")

        if up:
            running = {"idle": say("running, waiting for a scan", "运行中,等待扫描"),
                       "loading": say("running: a scan is being loaded", "运行中:正在载入扫描"),
                       "training": say("running: training a scene", "运行中:正在训练场景"),
                       "done": say("running: a scene has been trained", "运行中:一个场景已训练完")}
            values["servers"].say(running.get(state["trainer"], say("running", "运行中")))
            colour("servers", "ok")
        else:
            values["servers"].say(state["servers"] or say("not started yet", "尚未启动"))
            colour("servers", "wait" if setup_is in ("choose", "working", "ready") else "bad")

        if reached:
            values["public"].say(say("{address}  (reached from outside)", "{address}  (已从外部连通)",
                                     address=tail.get("address", "")))
            colour("public", "ok")
        else:
            values["public"].say(why)
            colour("public", "wait" if tail.get("funnel") else "bad")

        paint_pairing(up, reached, why)
        paint_setup()
        logs_button.say(say("Open the logs folder", "打开日志文件夹"))

        # the first time: where the environment goes
        if choosing:
            where_head.say(say("Where should Darkroom keep its files?", "Darkroom 的数据放在哪里?"))
            offered.set(str(state["offered"]))
            offer_button.say(say("Choose a folder", "选择文件夹"))
            # What is in the folder is looked at without a word: an environment there is used as it is.
            # Only trouble is said: a folder that cannot be written to, or a drive with too little room.
            free = free_space(state["offered"])
            short = environment_at(state["offered"]) != "ready" and 0 <= free < 8e9
            trouble = state["unfit"] or (say("That drive has only {free} free, and the environment takes about 6 GB.",
                                             "该磁盘只剩 {free} 可用,而环境要占用约 6 GB。", free=amount(free)) if short else "")
            offer_trouble.say(trouble)
            offer_trouble.configure(foreground=ui.BAD if state["unfit"] else ui.WAIT)
            if trouble:
                offer_trouble.pack(fill="x", pady=(px(12), 0), before=begin_button)
            else:
                offer_trouble.pack_forget()
            begin_button.say(say("Continue", "继续"))
            spoken_head.say(say("Language", "语言"))

        # the settings
        def row(key: str, called: str, about: str = ""):
            option[key][0].say(called)
            option[key][1].say(about)
            if about:
                option[key][1].pack(fill="x", pady=(px(4), 0))
            else:
                option[key][1].pack_forget()

        kept_now = state["kept"]

        def held(what: str) -> str:
            return say("measuring…", "正在统计…") if kept_now is None else amount(kept_now[what])

        row("startup", say("Start with Windows", "开机自动启动"))
        row("language", say("Language", "语言"))
        row("environment", say("Where Darkroom keeps its files", "数据存放位置"),
            str(state["offered"] if choosing else HOME) + "\n"
            + say("Environment: {state}", "运行环境:{state}", state=making.get(setup_is, setup_is)))
        place_button.say(say("Change the folder", "更改位置"))
        place_button.enable(setup_is != "working" and not busy)
        row("scenes", say("Scans and scenes", "扫描和场景"),
            say("The scans received, the scenes built from them and the recorded runs: {size}",
                "收到的扫描、由它们建成的场景和录下的训练过程:{size}", size=held("scenes")))
        scenes_button.say(say("Delete", "删除"))
        scenes_button.enable(kept_now is not None and kept_now["scenes"] > 0 and not busy and not state["measuring"])
        row("cache", say("Cache and logs", "缓存和日志"),
            say("What was left over from making the environment, and the logs: {size}",
                "安装环境时留下的临时文件和日志:{size}", size=held("cache")))
        cache_button.say(say("Delete", "删除"))
        cache_button.enable(kept_now is not None and kept_now["cache"] > 0 and setup_is != "working"
                            and not state["measuring"])

    def paint_pairing(up: bool, reached: bool, why: str):
        """The pairing code, only while its page is the one showing and there is an
        address for it to hold; otherwise what is still missing."""
        tail = state["tailscale"]
        pair_how.pack_forget()
        pair_warning.pack_forget()
        pair_more.pack_forget()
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
            if state["undrawn"]:
                code_shown.grid_remove()
                pair_head.say(say("The code could not be drawn", "二维码画不出来"))
                pair_how.say(state["undrawn"])
                pair_how.pack(fill="x", pady=(px(10), 0))
                return
            code_shown.grid(row=0, column=0, padx=(0, px(28)))
            pair_head.say(say("Look at this code through the headset", "戴上头显,看这个二维码"))
            pair_warning.say(say("The code holds this computer's access token: do not post a picture of it.",
                                 "二维码里有这台电脑的访问令牌:不要把它的照片发到网上。"))
            pair_warning.pack(fill="x", pady=(px(14), 0))
            return
        if state["code"] is not None:
            code_shown.delete("all")
            code_shown.image = None
            state["code"] = None
        code_shown.grid_remove()
        if reached and state["token"]:
            return  # another page is showing
        pair_head.say(say("No code to show yet", "现在还没有二维码"))
        pair_how.pack(fill="x", pady=(px(10), 0))
        if not up:
            pair_how.say(say(
                "The code holds the address a headset reaches this computer at. The servers are not running yet.",
                "二维码里是头显用来连到这台电脑的地址。服务器还没有运行起来。"))
        else:
            pair_how.say(say(
                "The code holds the address a headset reaches this computer at, and there is none yet: {why}.",
                "二维码里是头显用来连到这台电脑的地址,而现在还没有这个地址:{why}。", why=why))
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
            (say("The address is reached from outside: {address}. This is checked by itself once the servers are "
                 "running; a new address can take a few minutes to work the first time.",
                 "从外部能连到这个地址:{address}。服务器启动后会自动检查;新地址第一次生效可能要等几分钟。",
                 address=tail.get("address")) if tail.get("address")
             else say("The address is reached from outside. This is checked by itself once the servers are "
                      "running; a new address can take a few minutes to work the first time.",
                      "从外部能连到这个地址。服务器启动后会自动检查;新地址第一次生效可能要等几分钟。"), ""),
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

    # ---- the language, and where the environment goes
    def speak(code: str):
        global LANGUAGE
        LANGUAGE = code
        write_settings(language=code)
        ui.write_in(code)
        paint()

    def pick_folder(start) -> str:
        start = next((place for place in (Path(start), *Path(start).parents) if place.is_dir()), HOME)
        return filedialog.askdirectory(parent=root, title=say("Choose a folder", "选择文件夹"), initialdir=str(start))

    def unfit(folder: Path) -> str:
        """Why the environment cannot go in a folder, or nothing. The folder is made if it is not there."""
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / "darkroom-can-write.tmp"
            probe.write_text("")
            probe.unlink()
        except OSError as error:
            return say("That folder cannot be written to: {error}", "这个文件夹无法写入:{error}", error=error)
        return ""

    def offer_another():
        chosen = pick_folder(state["offered"])
        if chosen:
            state.update(offered=folder_for(chosen), unfit="")
            paint()

    def begin():
        """The first time: the folder offered is settled on, and the environment is made in it."""
        folder = Path(state["offered"])
        state["unfit"] = unfit(folder)
        if state["unfit"]:
            return paint()
        place(folder)
        write_settings(folder=str(folder), language=LANGUAGE)
        state["setup"] = "working"
        threading.Thread(target=prepare, daemon=True).start()
        go("home")

    def move_place():
        """From the settings: another folder to keep everything in. An environment that is there is
        used; otherwise one is made there. The servers are stopped for it and started again from the
        new folder. Nothing is moved but the access token, so that a headset stays paired."""
        if state["setup"] == "choose":
            return go("welcome")
        chosen = pick_folder(HOME)
        folder = folder_for(chosen) if chosen else None
        if folder is None or folder.resolve() == HOME.resolve():
            return
        found, _ = about_place(folder)
        agreed = ui.ask(root, say("Keep Darkroom's files in this folder?", "把 Darkroom 的数据放到这个文件夹吗?"), "\n\n".join((
            str(folder), found,
            say("The servers are stopped and started again from there. What is in the folder used now stays in it, "
                "the scans and scenes too: {old}. The access token goes along, so headsets stay paired.",
                "服务器会停止,并从新位置重新启动。现在这个文件夹里的东西(包括扫描和场景)留在原处:{old}。"
                "访问令牌会带过去,头显不用重新绑定。", old=HOME))),
            [(say("Use this folder", "使用这个文件夹"), "main", True), (say("Cancel", "取消"), "quiet", None)])
        if not agreed:
            return
        why = unfit(folder)
        if why:
            ui.ask(root, say("Where Darkroom keeps its files", "数据存放位置"), why, [(say("OK", "好"), "main", True)])
            return
        servers.stop()
        key = APP / "scripts" / "local.env"  # the access token, in the folder being left
        place(folder)
        if key.is_file() and not (APP / "scripts" / "local.env").exists():
            (APP / "scripts").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(key, APP / "scripts" / "local.env")
        tell(say("Darkroom's folder is now {folder}", "数据存放位置改为 {folder}", folder=folder))
        write_settings(folder=str(folder))
        state.update(setup="working", servers="", trainer="", public="", kept=None)
        threading.Thread(target=prepare, daemon=True).start()
        measure()
        paint()

    offer_button.command = offer_another
    begin_button.command = begin
    place_button.command = move_place

    # ---- what is kept on disk
    def measure():
        if not state["measuring"]:
            state["measuring"] = True
            threading.Thread(target=lambda: events.put(("kept", kept())), daemon=True).start()

    def delete(what: str):
        size = amount((state["kept"] or {}).get(what, 0))
        if what == "scenes":
            agreed = ui.ask(root, say("Delete every scan and scene?", "删除所有扫描和场景吗?"),
                            say("{size} in all: the scans received, the scenes built from them and the recorded "
                                "runs. This cannot be undone.",
                                "共 {size}:收到的扫描、由它们建成的场景和录下的训练过程。删除后无法恢复。", size=size),
                            [(say("Delete", "删除"), "danger", True), (say("Cancel", "取消"), "quiet", None)])
        else:
            agreed = ui.ask(root, say("Delete the cache and the logs?", "删除缓存和日志吗?"),
                            say("{size} in all. A log that a running server is writing stays.",
                                "共 {size}。正在运行的服务器还在写的日志会保留。", size=size),
                            [(say("Delete", "删除"), "danger", True), (say("Cancel", "取消"), "quiet", None)])
        if not agreed:
            return
        token_now = state["token"]

        def work():
            if what == "scenes":
                forget_scene(token_now)  # so that the servers show nothing that is about to go
                delete_scenes()
            else:
                delete_cache()
            events.put(("kept", kept()))
        state["measuring"] = True
        threading.Thread(target=work, daemon=True).start()
        paint()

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
                    paint()
                    ui.ask(root, say("Port {port} is in use", "{port} 端口被占用", port=PORT), say(
                        "Another program is listening on it:\n{holder}\n\nIf it is a Darkroom server you started "
                        "by hand, stop it (and python scripts/always_on.py uninstall), then open this program again.",
                        "另一个程序正在占用它:\n{holder}\n\n如果那是你手动启动的 Darkroom 服务器,请先停掉它"
                        "(并运行 python scripts/always_on.py uninstall),然后重新打开本程序。", holder=value),
                        [(say("OK", "好"), "main", True)])
                elif kind == "failed":
                    state["setup"] = value
                    tell(value)
                elif kind == "kept":  # what is on disk has been measured
                    state.update(kept=value, measuring=False)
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

    def show():
        """The window again, from wherever it was put away."""
        root.deiconify()
        root.lift()
        root.focus_force()

    def end():
        """Stop the servers and go."""
        state["closing"] = True
        closing.set()
        servers.stop()
        tray.remove()
        root.destroy()

    def close():
        """The window's own close button: close for good, which stops the servers, or only put the
        window away, the program going on with its icon in the corner by the clock."""
        choice = ui.ask(root, say("Close Darkroom Backend?", "要关闭 Darkroom Backend 吗?"), (
            say("A scene is being trained, and closing stops the servers. Minimized, the program keeps running, "
                "with its icon in the tray by the clock.",
                "正在训练场景,关闭会停止服务器。最小化后程序继续运行,图标在时钟旁的系统托盘里。")
            if state["trainer"] in ("training", "loading") else
            say("Closing stops the servers. Minimized, the program keeps running, with its icon in the tray by the clock.",
                "关闭会停止服务器。最小化后程序继续运行,图标在时钟旁的系统托盘里。")),
            [(say("Minimize to the tray", "最小化到系统托盘"), "main", "minimize"), (say("Close", "关闭"), "plain", "close"),
             (say("Cancel", "取消"), "quiet", None)])
        if choice == "minimize":
            if tray.there:
                root.withdraw()  # off the screen and off the taskbar: the icon by the clock brings it back
            else:
                root.iconify()   # no icon there to come back by: only down to the taskbar
        elif choice == "close":
            end()

    def quit_from_tray():
        if state["trainer"] in ("training", "loading") and not ui.ask(
                root, say("Quit Darkroom Backend?", "要退出 Darkroom Backend 吗?"),
                say("A scene is being trained, and quitting stops the servers.", "正在训练场景,退出会停止服务器。"),
                [(say("Quit", "退出"), "plain", True), (say("Cancel", "取消"), "quiet", None)]):
            return
        end()

    tray = ui.Tray(root, ICON, "Darkroom Backend", opened=show, listed=lambda: [
        (say("Open Darkroom Backend", "打开 Darkroom Backend"), show), (say("Quit", "退出"), quit_from_tray)])

    # Something going wrong in the window itself is said in the log, where it can be read:
    # the exe has no console for Tk to print it to.
    root.report_callback_exception = lambda kind, error, trace: tell(f"{kind.__name__}: {error}")
    root.protocol("WM_DELETE_WINDOW", close)
    go("home")
    if not first:
        threading.Thread(target=prepare, daemon=True).start()
    threading.Thread(target=watch, daemon=True).start()
    root.after(300, pump)
    root.mainloop()
    servers.stop()
    tray.remove()


def main():
    global LANGUAGE
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", action="store_true",
                        help="make the environment, saying what is done, and stop there")
    parser.add_argument("--no-card", action="store_true", help="with --setup: go on without an NVIDIA card")
    args = parser.parse_args()
    chosen = read_settings()
    if chosen.get("language") in dict(words.LANGUAGES):
        LANGUAGE = chosen["language"]
    if chosen.get("folder"):
        place(chosen["folder"])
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
