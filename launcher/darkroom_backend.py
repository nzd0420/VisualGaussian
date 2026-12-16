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

VERSION = "3.4"
FROZEN = getattr(sys, "frozen", False)
# The server's code: inside the exe, or the checkout this file is in.
PAYLOAD = Path(getattr(sys, "_MEIPASS", "")) / "payload" if FROZEN else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAYLOAD / "scripts"))
import pair_code  # noqa: E402

# The program's icon (make_icon.py draws it): the exe has it from the build, and the
# windows wear it too, in place of Tk's own.
ICON = (Path(getattr(sys, "_MEIPASS", "")) if FROZEN else Path(__file__).resolve().parent) / "darkroom.ico"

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
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("Darkroom Backend")
    try:
        root.iconbitmap(default=str(ICON))  # for this window and those it opens
    except tk.TclError:
        pass
    root.geometry("780x640")
    root.minsize(640, 520)
    events = queue.Queue()  # from the working threads to the window
    servers = Servers()
    state = {"card": "", "setup": "working", "servers": "", "trainer": "", "tailscale": {}, "public": "",
             "token": "", "closing": False, "guide": None, "guided": False,
             # turning Funnel on: Tailscale is being waited on, the link it asks to have opened, whether it
             # ended without that having been done, and what it said when it failed otherwise
             "funnel_busy": False, "funnel_link": "", "funnel_left": False, "funnel_out": ""}
    closing = threading.Event()  # set when the window closes: a wait on Tailscale ends with it

    def tell(line: str):
        events.put(("log", line))

    # ---- layout
    pad = {"padx": 12, "pady": 4}
    head = ttk.Frame(root)
    head.pack(fill="x", **pad)
    title = ttk.Label(head, text="Darkroom Backend " + VERSION, font=("Segoe UI", 15, "bold"))
    title.pack(side="left")
    language = ttk.Button(head, width=8)
    language.pack(side="right")

    rows = ttk.Frame(root)
    rows.pack(fill="x", **pad)
    rows.columnconfigure(2, weight=1)
    labels, values, dots = {}, {}, {}
    for index, key in enumerate(("card", "setup", "servers", "public")):
        dots[key] = tk.Label(rows, text="●", fg="#999999", font=("Segoe UI", 12))
        dots[key].grid(row=index, column=0, sticky="w")
        labels[key] = ttk.Label(rows, font=("Segoe UI", 10, "bold"))
        labels[key].grid(row=index, column=1, sticky="w", padx=(4, 12))
        values[key] = ttk.Label(rows, wraplength=520, justify="left")
        values[key].grid(row=index, column=2, sticky="w")

    buttons = ttk.Frame(root)
    buttons.pack(fill="x", **pad)
    page_button = ttk.Button(buttons)
    page_button.pack(side="left")
    pair_button = ttk.Button(buttons)
    pair_button.pack(side="left", padx=(8, 0))
    guide_button = ttk.Button(buttons)
    guide_button.pack(side="left", padx=8)
    logs_button = ttk.Button(buttons)
    logs_button.pack(side="left")
    startup = tk.BooleanVar(value=STARTUP.is_file())
    startup_box = ttk.Checkbutton(buttons, variable=startup, command=lambda: set_startup(startup.get()))
    startup_box.pack(side="right")

    hint = ttk.Label(root, wraplength=740, justify="left", foreground="#555555")
    hint.pack(fill="x", **pad)
    log = tk.Text(root, height=12, state="disabled", wrap="word", font=("Consolas", 9), background="#f4f4f4")
    log.pack(fill="both", expand=True, padx=12, pady=(4, 12))

    def colour(key: str, how: str):
        dots[key].configure(fg={"ok": "#1a9c3b", "wait": "#d08a00", "bad": "#c62828"}.get(how, "#999999"))

    def paint():
        """Everything the window says, from `state`, in the language chosen."""
        language.configure(text="中文" if not CHINESE else "English")
        labels["card"].configure(text=say("Graphics card", "显卡"))
        labels["setup"].configure(text=say("Environment", "运行环境"))
        labels["servers"].configure(text=say("Servers", "服务器"))
        labels["public"].configure(text=say("Public address", "公网地址"))
        page_button.configure(text=say("Open the dashboard", "打开面板"))
        pair_button.configure(text=say("Pair a headset", "绑定头显"))
        guide_button.configure(text=say("Tailscale setup", "Tailscale 配置教程"))
        logs_button.configure(text=say("Open the logs folder", "打开日志文件夹"))
        startup_box.configure(text=say("Start with Windows", "开机自动启动"))
        hint.configure(text=say(
            "Leave this window open while you use the headset: closing it stops the servers. "
            "The headset app is the same for every computer: it learns this one from the QR code under "
            "\"Pair a headset\". The dashboard opens in your browser and shows what the headset is doing "
            "and the scene as it trains.",
            "使用头显期间请保持这个窗口开着:关掉它服务器就停了。头显 app 对所有电脑都是同一个,"
            "它通过\"绑定头显\"里的二维码认识这台电脑。面板会在浏览器里打开,显示头显正在做什么,"
            "以及场景训练的实时画面。"))

        values["card"].configure(text=state["card"] or say("looking...", "检测中…"))
        colour("card", "ok" if state["card"] else "wait")

        setup = state["setup"]
        values["setup"].configure(text={"working": say("being made: see below", "正在准备,进度见下方"),
                                        "ready": say("ready", "已就绪")}.get(setup, setup))
        colour("setup", "ok" if setup == "ready" else "wait" if setup == "working" else "bad")

        if state["servers"] == "up":
            trainer = state["trainer"]
            words = {"idle": say("running, waiting for a scan", "运行中,等待扫描"),
                     "loading": say("running: a scan is being loaded", "运行中:正在载入扫描"),
                     "training": say("running: training a scene", "运行中:正在训练场景"),
                     "done": say("running: a scene has been trained", "运行中:一个场景已训练完")}
            values["servers"].configure(text=words.get(trainer, say("running", "运行中")))
            colour("servers", "ok")
        else:
            values["servers"].configure(text=state["servers"] or say("not started yet", "尚未启动"))
            colour("servers", "wait" if setup in ("working", "ready") else "bad")

        tail = state["tailscale"]
        if state["public"] == "ok":
            values["public"].configure(text=say(f"{tail.get('address', '')}  (reached from outside)",
                                                f"{tail.get('address', '')}  (已从外部连通)"))
            colour("public", "ok")
        else:
            why = (say("Tailscale is not installed: see the setup", "尚未安装 Tailscale,见配置教程") if not tail.get("installed")
                   else say("Tailscale is not signed in: see the setup", "Tailscale 尚未登录,见配置教程") if not tail.get("signed_in")
                   else say("Funnel is not on yet: see the setup", "Funnel 尚未打开,见配置教程") if not tail.get("funnel")
                   else state["public"] or say("checking...", "检查中…"))
            values["public"].configure(text=why)
            colour("public", "wait" if tail.get("funnel") else "bad")
        pair_button.state(["!disabled"] if state["public"] == "ok" and state["token"] else ["disabled"])
        page_button.state(["!disabled"] if state["servers"] == "up" else ["disabled"])
        if state["guide"] is not None:
            state["guide"]()

    def toggle_language():
        global CHINESE
        CHINESE = not CHINESE
        paint()

    language.configure(command=toggle_language)

    # ---- the Tailscale guide
    def open_guide():
        if state["guide"] is not None:
            return
        top = tk.Toplevel(root)
        top.geometry("640x620")
        intro = ttk.Label(top, wraplength=600, justify="left")
        intro.pack(fill="x", padx=14, pady=(12, 6))
        steps = []
        for _ in range(4):
            frame = ttk.Frame(top)
            frame.pack(fill="x", padx=14, pady=6)
            mark = tk.Label(frame, text="○", font=("Segoe UI", 14), width=2)
            mark.pack(side="left", anchor="n")
            body = ttk.Frame(frame)
            body.pack(side="left", fill="x", expand=True)
            text = ttk.Label(body, wraplength=540, justify="left")
            text.pack(anchor="w")
            button = ttk.Button(body)
            steps.append((mark, text, button))
        said = ttk.Label(top, wraplength=600, justify="left", foreground="#8a4b00")
        said.pack(fill="x", padx=14, pady=6)
        # Tailscale's link, to open by hand or copy where no browser came up
        link_row = ttk.Frame(top)
        shown = tk.StringVar()
        ttk.Entry(link_row, textvariable=shown, state="readonly").pack(side="left", fill="x", expand=True)
        copy = ttk.Button(link_row)
        copy.pack(side="left", padx=(6, 0))

        def copy_link():
            root.clipboard_clear()
            root.clipboard_append(state["funnel_link"])

        copy.configure(command=copy_link)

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
            repaint()

        steps[0][2].configure(command=lambda: webbrowser.open(TAILSCALE_DOWNLOAD))
        steps[2][2].configure(command=funnel)

        def repaint():
            tail = state["tailscale"]
            top.title(say("Tailscale setup", "Tailscale 配置教程"))
            intro.configure(text=say(
                "A headset reaches this computer over the internet through Tailscale Funnel: a free service "
                "that gives the computer an HTTPS address of its own. It is set up once, with an account of "
                "your own; this window follows along and ticks each step when it is done.",
                "头显通过 Tailscale Funnel 从互联网连到这台电脑:这是一项免费服务,给这台电脑一个自己的 HTTPS 地址。"
                "只需用你自己的账号配置一次;这个窗口会跟着检查,每完成一步自动打勾。"))
            done = [bool(tail.get("installed")), bool(tail.get("signed_in")), bool(tail.get("funnel")),
                    state["public"] == "ok"]
            words = [
                (say("1. Install Tailscale on this computer.", "1. 在这台电脑上安装 Tailscale。"),
                 say("Open the download page", "打开下载页面")),
                (say("2. Sign in: click the Tailscale icon near the clock and choose Log in. Any account works "
                     "(Google, Microsoft, GitHub...). Then, in its menu under Preferences, tick \"Run unattended\", "
                     "so that it stays connected when nobody is signed in to Windows.",
                     "2. 登录:点击任务栏时钟旁的 Tailscale 图标,选择 Log in。任何账号都可以(Google、Microsoft、GitHub 等)。"
                     "然后在它的菜单 Preferences 里勾选\"Run unattended\",这样没人登录 Windows 时它也保持连接。"), ""),
                (say("3. Turn Funnel on for port 6006. The first time, Tailscale asks for Funnel to be allowed on "
                     "your account: a page opens in your browser, agree there, and this step finishes by itself.",
                     "3. 为 6006 端口打开 Funnel。第一次使用时,Tailscale 要你在账号上允许 Funnel:"
                     "浏览器会打开一个网页,在那里点同意,这一步会自己完成。"),
                 say("Open the page again", "重新打开网页") if state["funnel_busy"] and state["funnel_link"]
                 else say("Turn Funnel on", "打开 Funnel")),
                (say("4. The address is reached from outside" + (f": {tail.get('address')}" if tail.get("address") else "")
                     + ". This is checked by itself once the servers are running; a new address can take a few "
                     "minutes to work the first time.",
                     "4. 从外部能连到这个地址" + (f":{tail.get('address')}" if tail.get("address") else "")
                     + "。服务器启动后会自动检查;新地址第一次生效可能要等几分钟。"), ""),
            ]
            for (mark, text, button), finished, (sentence, action) in zip(steps, done, words):
                mark.configure(text="✔" if finished else "○", fg="#1a9c3b" if finished else "#999999")
                text.configure(text=sentence)
                if action and not finished:
                    button.configure(text=action)
                    button.pack(anchor="w", pady=(4, 0))
                else:
                    button.pack_forget()
            steps[2][2].state(["disabled"] if state["funnel_busy"] and not state["funnel_link"] else ["!disabled"])
            # Under the steps: Tailscale waiting to be allowed, or what it said when it did not work.
            link = state["funnel_link"]
            if state["funnel_busy"] and link:
                said.configure(text=say(
                    "Tailscale is waiting for Funnel to be allowed on your account. A page has been opened in your "
                    "browser: agree there, and this step finishes by itself. If no page came up, open this link:",
                    "Tailscale 正在等你在账号上允许 Funnel。浏览器里已经打开了一个网页:在那里点同意,这一步会自己完成。"
                    "如果网页没有打开,请手动打开这个链接:"))
            elif state["funnel_busy"]:
                said.configure(text=say("Asking Tailscale…", "正在询问 Tailscale…"))
            elif state["funnel_left"]:
                said.configure(text=say(
                    "Funnel has not been allowed on your account yet. Open this link, agree, then press the button "
                    "again:", "账号上还没有允许 Funnel。打开这个链接并同意,然后再点一次按钮:"))
            else:
                said.configure(text=state["funnel_out"])
            copy.configure(text=say("Copy", "复制"))
            shown.set(link)
            if link:
                link_row.pack(fill="x", padx=14, pady=(0, 8))
            else:
                link_row.pack_forget()

        def closed():
            state["guide"] = None
            top.destroy()

        top.protocol("WM_DELETE_WINDOW", closed)
        state["guide"] = repaint
        repaint()

    guide_button.configure(command=open_guide)

    # ---- pairing
    def show_code():
        tail = state["tailscale"]
        text = pair_code.payload(tail.get("address", ""), state["token"], socket.gethostname())
        picture = io.BytesIO()
        pair_code.code(text).save(picture, kind="png", scale=9, border=4)
        top = tk.Toplevel(root)
        top.title(say("Pair a headset", "绑定头显"))
        top.configure(background="#202020")
        image = tk.PhotoImage(data=base64.b64encode(picture.getvalue()))
        shown = tk.Label(top, image=image, borderwidth=0)
        shown.image = image  # kept, or Tk forgets the picture
        shown.pack(padx=40, pady=(40, 16))
        tk.Label(top, background="#202020", foreground="#e8e8e8", wraplength=520, justify="left", text=say(
            "Put the headset on and open Darkroom. A headset that has no computer yet looks for this code by "
            "itself; to move one from another computer, open its menu and pick Computer. Look straight at the "
            "code from about half a metre; if it is not read, lower the screen's brightness.\n\n"
            "The code holds this computer's access token: do not post a picture of it.",
            "戴上头显并打开 Darkroom。还没有绑定电脑的头显会自己找这个二维码;要把已绑定别的电脑的头显换过来,"
            "打开头显里的菜单,选择\"电脑\"。在约半米处正对二维码看;读不出来就把屏幕亮度调低一些。\n\n"
            "二维码里有这台电脑的访问令牌:不要把它的照片发到网上。")).pack(padx=40, pady=(0, 30))

    pair_button.configure(command=show_code)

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

    page_button.configure(command=open_page)
    logs_button.configure(command=lambda: os.startfile(APP / "logs") if (APP / "logs").is_dir() else None)  # noqa: S606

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
                        state["guided"] = True
                        if not (tail.get("installed") and tail.get("signed_in") and tail.get("funnel")):
                            open_guide()
                paint()
        except queue.Empty:
            pass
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

    root.protocol("WM_DELETE_WINDOW", close)
    paint()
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
