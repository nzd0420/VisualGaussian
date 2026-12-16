#!/usr/bin/env python3
"""The QR code a headset is paired with a computer by.

The headset app is built knowing no server. It is told where one is by looking at a QR
code that holds the server's public address and its access token (app/Assets/Darkroom/
Pairing.cs): once at first use, and again from its menu to change computers. Darkroom
Backend, the Windows program, shows the code in its window. For a server started by hand:

    python scripts/pair_code.py                       # address from Tailscale, token from scripts/local.env
    python scripts/pair_code.py --server https://...  # another address

The code is written to logs/pair.png and opened. It holds the access token: show it to
your own headset, and do not post a picture of it.

    python scripts/pair_code.py --check FOLDER

writes made-up camera pictures of codes on a screen (small, at an angle, blurred, with
glare, mirrored) with what each should read as (a screen turned 35 degrees away is read,
one turned 40 is not), for the app's own check of its reader:
Darkroom.EditorTools.PairingCheck (needs numpy and opencv).

Needs segno (pip install segno), which draws the code.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
SCHEME = "darkroom://pair?"
TAILSCALE_PLACES = (r"C:\Program Files\Tailscale\tailscale.exe",
                    r"C:\Program Files (x86)\Tailscale\tailscale.exe",
                    "/Applications/Tailscale.app/Contents/MacOS/Tailscale")


def payload(server: str, token: str, name: str = "") -> str:
    """What the code says: the server's address, its access token and a name to show
    for the computer, each escaped as in a URL."""
    parts = [("server", server.rstrip("/")), ("token", token), ("name", name)]
    return SCHEME + "&".join(f"{key}={quote(value, safe='')}" for key, value in parts if value)


def code(text: str):
    """The QR code for a text, as segno draws it. With the least error correction: a
    screen shows a code undamaged, and what a camera across a desk needs is squares as
    large as they can be, which is as few of them as the text allows."""
    import segno
    return segno.make(text, error="l", micro=False, boost_error=False)


def save_png(text: str, path: Path, scale: int = 10):
    """The code as a PNG, black on white with the quiet border a reader needs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    code(text).save(str(path), scale=scale, border=4)


def tailscale() -> str:
    """Where Tailscale's command is, or nothing."""
    found = shutil.which("tailscale")
    if found:
        return found
    return next((place for place in TAILSCALE_PLACES if os.path.isfile(place)), "")


def run(command: list, timeout: float = 20.0):
    """A command's exit code and what it printed, with no window of its own on Windows;
    (None, why) when it could not be run."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout,
                              stdin=subprocess.DEVNULL, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def tailscale_state() -> dict:
    """How far Tailscale is set up on this computer:

    installed  its command was found
    signed_in  it is running and signed in to an account
    address    https://<this computer>.<tailnet>.ts.net, once signed in
    funnel     Funnel publishes `port` at that address
    said       Tailscale's own words, when something is in the way
    """
    state = {"installed": False, "signed_in": False, "address": "", "funnel": False, "said": ""}
    command = tailscale()
    if not command:
        return state
    state["installed"] = True
    result, out = run([command, "status", "--json"])
    try:
        status = json.loads(out) if result is not None else {}
    except ValueError:
        status = {}
    if status.get("BackendState") != "Running":
        state["said"] = status.get("BackendState") or out.strip()[:200]
        return state
    state["signed_in"] = True
    name = (status.get("Self") or {}).get("DNSName", "").rstrip(".")
    if name:
        state["address"] = "https://" + name
    result, out = run([command, "funnel", "status", "--json"])
    try:
        serving = json.loads(out) if result == 0 and out.strip() else {}
    except ValueError:
        serving = {}
    # {"AllowFunnel": {"<name>:443": true}, "Web": {"<name>:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:6006"}}}}}
    allowed = {host for host, on in (serving.get("AllowFunnel") or {}).items() if on}
    for host, web in (serving.get("Web") or {}).items():
        proxies = [handler.get("Proxy", "") for handler in (web.get("Handlers") or {}).values()]
        if host in allowed and host.endswith(":443") and any(proxy.endswith(":6006") for proxy in proxies):
            state["funnel"] = True
    return state


def follow(command: list, heard=None, wait: float = 600.0, stop=None):
    """A command run to its end, with what it prints handed on as it comes: `heard` is
    called with all it has said so far, each time it says more. This is for a command
    that asks something of the person and waits for it, where `run` would hear nothing
    until the wait was over. Returns its exit code and all it said; (None, what it had
    said) when it could not be started, when it had not ended after `wait` seconds, or
    when `stop` (a threading.Event) was set: in the last two it is ended."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=flags)
    except OSError as error:
        return None, str(error)
    said = []

    def listen():
        # Whatever has come, at once: a question may be left without the end of its line.
        while True:
            piece = process.stdout.read1(4096)
            if not piece:
                return
            said.append(piece)
            if heard is not None:
                heard(b"".join(said).decode("utf-8", "replace"))

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    until = time.time() + wait
    ended = False
    while process.poll() is None:
        if time.time() > until or (stop is not None and stop.is_set()):
            process.kill()
            ended = True
            break
        time.sleep(0.2)
    process.wait()
    listener.join(2.0)
    return (None if ended else process.returncode), b"".join(said).decode("utf-8", "replace")


def funnel_link(said: str) -> str:
    """The link in what Tailscale said, where it asks for something to be allowed on the
    account: nothing when it asks for nothing."""
    return next((word for word in said.split() if word.startswith("https://login.tailscale.com")), "")


def start_funnel(port: int = 6006, heard=None, wait: float = 600.0, stop=None):
    """Ask Tailscale to publish a local port at this computer's public address, and keep
    doing so across restarts. Returns whether it did and what it said.

    The first time Funnel is used on an account, Tailscale prints a link that allows it
    there and then waits, without ending, until that has been done in a browser; only
    then does it go on and publish the port. So what it says is handed to `heard` as it
    comes (see `follow`; `funnel_link` finds the link in it), and it is given `wait`
    seconds, or until `stop` is set, to be answered."""
    command = tailscale()
    if not command:
        return False, "Tailscale is not installed"
    result, out = follow([command, "funnel", "--bg", str(port)], heard, wait, stop)
    return result == 0, out.strip()


def local_token() -> str:
    """This copy's access token: scripts/local.env, where the server keeps it."""
    env = ROOT / "scripts" / "local.env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "ACCESS_TOKEN" and value.strip():
                return value.strip().strip('"').strip("'")
    return ""


# ------------------------------------------------------------------ check pictures

def check_pictures(folder: Path):
    """Made-up camera pictures of codes on a screen, and what each should read as."""
    import cv2
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    ours = payload("https://scan-laptop.tail0a1b2c.ts.net", "kq3ZrY8mT1vW5xNc7Lp0HsDf2Jg6BuEa9oXiVtQyRMl", "SCAN-LAPTOP")
    other = "https://example.com/not-a-pairing-code"

    def screen(text: str, module: int) -> np.ndarray:
        """A computer's screen showing the code: the code on white, in a window, on a
        desktop that is not white."""
        matrix = np.array([[0 if dark else 255 for dark in row] for row in code(text).matrix], np.uint8)
        drawn = np.kron(matrix, np.ones((module, module), np.uint8))
        side = drawn.shape[0] + 8 * module
        window = np.full((side + 6 * module, side + 14 * module), 235, np.uint8)
        window[4 * module:4 * module + drawn.shape[0], 7 * module:7 * module + drawn.shape[0]] = drawn
        desk = np.full((window.shape[0] + 40, window.shape[1] + 120), 70, np.uint8)
        desk[20:-20, 60:-60] = window
        return cv2.cvtColor(desk, cv2.COLOR_GRAY2BGR)

    def room() -> np.ndarray:
        """Something to look at around the screen: blotches, as a room out of focus."""
        coarse = rng.uniform(40, 170, (15, 20, 3)).astype(np.float32)
        return cv2.resize(coarse, (1280, 960), interpolation=cv2.INTER_CUBIC).clip(0, 255)

    def photograph(shown: np.ndarray, across: float, turn: float, blur: float, gain: float,
                   lift: float, noise: float) -> np.ndarray:
        """The screen as the headset's camera has it: `across` pixels wide, turned
        `turn` degrees about the upright, out of focus by `blur`, brightened `gain`
        times with `lift` added (glare), and grainy."""
        tall, wide = shown.shape[:2]
        scale = across / wide
        half_w, half_h = wide * scale / 2, tall * scale / 2
        squeeze, lean = np.cos(np.radians(turn)), np.sin(np.radians(turn)) * 0.18
        cx, cy = 640 + rng.uniform(-150, 150), 480 + rng.uniform(-100, 100)
        corners = np.float32([[cx - half_w * squeeze, cy - half_h * (1 - lean)],
                              [cx + half_w * squeeze, cy - half_h * (1 + lean)],
                              [cx + half_w * squeeze, cy + half_h * (1 + lean)],
                              [cx - half_w * squeeze, cy + half_h * (1 - lean)]])
        flat = np.float32([[0, 0], [wide, 0], [wide, tall], [0, tall]])
        warp = cv2.getPerspectiveTransform(flat, corners)
        picture = room()
        there = cv2.warpPerspective(np.full((tall, wide), 255, np.uint8), warp, (1280, 960), flags=cv2.INTER_LINEAR)
        drawn = cv2.warpPerspective(shown.astype(np.float32), warp, (1280, 960), flags=cv2.INTER_AREA)
        mask = (there.astype(np.float32) / 255.0)[:, :, None]
        picture = picture * (1 - mask) + drawn * mask
        if blur > 0:
            picture = cv2.GaussianBlur(picture, (0, 0), blur)
        picture = picture * gain + lift + rng.normal(0, noise, picture.shape)
        return picture.clip(0, 255).astype(np.uint8)

    made = []

    def keep(name: str, picture: np.ndarray, text: str):
        cv2.imwrite(str(folder / f"{name}.png"), picture)
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
        made.append(name)

    shown = screen(ours, 8)
    keep("01-near", photograph(shown, 620, 0, 0.6, 1.0, 0, 2), ours)
    keep("02-arm-length", photograph(shown, 420, 0, 0.9, 1.0, 0, 3), ours)
    keep("03-across-the-desk", photograph(shown, 300, 0, 0.8, 1.0, 0, 3), ours)
    keep("04-turned-25", photograph(shown, 480, 25, 0.9, 1.0, 0, 3), ours)
    keep("05-turned-35", photograph(shown, 520, 35, 0.9, 1.0, 0, 3), ours)
    keep("06-out-of-focus", photograph(shown, 480, 10, 1.8, 1.0, 0, 3), ours)
    keep("07-glare", photograph(shown, 480, 10, 0.9, 1.35, 60, 4), ours)
    keep("08-dim", photograph(shown, 480, 10, 0.9, 0.35, 0, 5), ours)
    keep("09-grainy", photograph(shown, 480, 15, 1.0, 1.0, 0, 14), ours)
    keep("10-upside-down-rows", photograph(shown, 480, 10, 0.9, 1.0, 0, 3)[::-1].copy(), ours)
    keep("11-another-code", photograph(screen(other, 8), 420, 0, 0.8, 1.0, 0, 3), other)
    keep("12-no-code", room().astype(np.uint8), "")
    print(f"{len(made)} pictures in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", default="", help="the server's public address (default: this computer's Tailscale address)")
    parser.add_argument("--token", default="", help="its access token (default: ACCESS_TOKEN in scripts/local.env)")
    parser.add_argument("--out", default=str(ROOT / "logs" / "pair.png"), help="where the code is written")
    parser.add_argument("--check", metavar="FOLDER", help="write pictures for the app's check of its reader instead")
    args = parser.parse_args()
    if args.check:
        return check_pictures(Path(args.check))
    server = args.server or tailscale_state()["address"]
    token = args.token or local_token()
    if not server:
        sys.exit("No address: Tailscale is not signed in here. Give one with --server https://...")
    if not token:
        sys.exit("No access token in scripts/local.env: start the server once, or give one with --token")
    out = Path(args.out)
    save_png(payload(server, token, socket.gethostname()), out)
    print(f"The pairing code is in {out}. It holds the access token: do not post it.")
    if sys.platform == "win32":
        os.startfile(out)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.run(["open", str(out)])


if __name__ == "__main__":
    main()
