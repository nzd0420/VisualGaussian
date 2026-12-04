#!/usr/bin/env python3
"""Keep this Windows computer serving Darkroom: start the backend at login, start it again
when it stops, and keep Windows from sleeping while it runs.

    python scripts/always_on.py install     # start the watchdog at every login (no admin)
    python scripts/always_on.py uninstall
    python scripts/always_on.py run         # the watchdog itself

`run` starts `scripts/run_local.py --public` and checks every 30 s that something answers
on ports 6006 (the viewer and API) and 8765 (the training server). After three failed
checks in a row, or as soon as the launcher exits, it ends the whole process tree and
starts it again. Ports already held by an earlier backend are freed first. Its log is
logs/always_on.log; the backend's own output goes to logs/run_local.log and logs/server.log.

It also keeps this copy of the project up to date: once a minute it asks GitHub whether
the branch checked out here has moved on, and if it has, and nothing is being scanned or
trained, it takes the new commits (fast-forward only: a copy with changes of its own is
left as it is, and the log says so) and starts the backend again on them. So pushing to
that branch is all it takes to change what this computer runs. `run --no-update` leaves
the code alone.

Run install with the darkroom environment's python.exe: the file it puts in the Startup
folder calls that interpreter by its full path, with no `conda activate`.
"""
import argparse
import csv
import ctypes
import importlib.util
import json
import logging
import msvcrt
import os
import socket
import subprocess
import sys
import time
import urllib.request
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "scripts" / "run_local.py"
LOGS = ROOT / "logs"
PORTS = (6006, 8765)  # the viewer (what the public address points at), the training server
CHECK_EVERY = 30  # seconds
MISSES = 3  # failed checks in a row before a restart
UPDATE_EVERY = 60  # seconds between looks at GitHub
QUIET_FOR = 600  # seconds a finished run is left on show before the backend is restarted
STARTUP_FILE = (Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu"
                / "Programs" / "Startup" / "darkroom-always-on.cmd")

log = logging.getLogger("always_on")


def check_environment():
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("gsplat") is None:
        sys.exit(f"{sys.executable} has no torch or gsplat: use the darkroom environment's python.exe")


def install():
    check_environment()
    env, python = Path(sys.prefix), Path(sys.executable).resolve()
    paths = [env / "Library" / "bin", env, env / "Scripts"]  # what conda activate would add

    def quoted(path):
        return str(path).replace("%", "%%")

    lines = ["@echo off",
             "rem Starts the Darkroom backend at login. Made by scripts/always_on.py install;",
             "rem `python scripts/always_on.py uninstall` removes it.",
             'set "PATH=' + ";".join(map(quoted, paths)) + ';%PATH%"',
             f'cd /d "{quoted(ROOT)}"',
             f'start "Darkroom backend" /min "{quoted(python)}" "{quoted(Path(__file__).resolve())}" run']
    STARTUP_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Text mode writes Windows line endings; cmd.exe reads the OEM code page.
    STARTUP_FILE.write_text("\n".join(lines) + "\n", encoding="oem")
    print(f"Installed: {STARTUP_FILE}")
    print("It runs at your next login; to start it now: python scripts/always_on.py run")


def uninstall():
    if STARTUP_FILE.exists():
        STARTUP_FILE.unlink()
        print(f"Removed: {STARTUP_FILE}")
    else:
        print(f"Not installed (no {STARTUP_FILE})")


def answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            return True
    except OSError:
        return False


def port_owners() -> dict:
    """{pid: port} for whatever listens on our ports. A listener's remote end is port 0,
    which, unlike the state column, netstat does not translate."""
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, errors="replace").stdout
    owners = {}
    for fields in map(str.split, out.splitlines()):
        if len(fields) == 5 and fields[0] == "TCP" and fields[2].endswith(":0") and fields[4] != "0":
            port = int(fields[1].rsplit(":", 1)[1])
            if port in PORTS:
                owners[int(fields[4])] = port
    return owners


def image_name(pid: int) -> str:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, errors="replace").stdout
    return next(csv.reader(out.splitlines()), [""])[0].lower()


def kill_tree(pid: int):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def clear_ports():
    """End an earlier backend still holding our ports. Only Python processes are ended:
    anything else on these ports is left alone and reported."""
    owners = port_owners()
    for pid, port in owners.items():
        name = image_name(pid)
        if name not in ("python.exe", "pythonw.exe"):
            raise RuntimeError(f"port {port} is held by {name or '?'} (PID {pid}), not by Python; "
                               "leaving it alone")
    for pid, port in owners.items():
        log.info("Ending PID %d, left over on port %d", pid, port)
        kill_tree(pid)
    deadline = time.monotonic() + 15
    while port_owners():
        if time.monotonic() > deadline:
            raise RuntimeError(f"ports still held after taskkill: {port_owners()}")
        time.sleep(1)


def start():
    with open(LOGS / "run_local.log", "ab") as out:
        backend = subprocess.Popen([sys.executable, "-u", str(LAUNCHER), "--public"], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
    log.info("Started run_local.py --public (PID %d)", backend.pid)
    return backend


def git(*arguments, timeout=60) -> str:
    """git's answer, or an error: it is never left waiting for a password."""
    done = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True,
                          errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if done.returncode:
        raise RuntimeError(f"git {' '.join(arguments)}: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout.strip()


class Updates:
    """Follows the branch checked out here on GitHub (see the top of this file)."""

    def __init__(self, wanted: bool):
        self.wanted = wanted
        self.looked = 0.0
        self.said = ""  # the last thing logged, so that it is said once and not every minute
        self.quiet_since = None  # when the training server was first seen with a finished run
        self.changed_watchdog = False

    def _say(self, words: str):
        if words != self.said:
            log.info("%s", words)
            self.said = words

    def _busy(self) -> str:
        """What is going on that a restart would spoil, or nothing."""
        frames = [folder.stat().st_mtime for folder in (ROOT / "captures").glob("*/frames")]
        if frames and time.time() - max(frames) < 180:
            return "photos of a scan are arriving"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORTS[1]}/api/status", timeout=5) as reply:
                state = json.loads(reply.read()).get("state", "")
        except (OSError, ValueError):
            return "the training server does not say what it is doing"
        if state in ("loading", "training"):
            self.quiet_since = None
            return "a scene is training"
        if state != "idle":  # a finished run: someone may still be looking at it
            self.quiet_since = self.quiet_since or time.monotonic()
            if time.monotonic() - self.quiet_since < QUIET_FOR:
                return "a scene was trained a moment ago"
        return ""

    def taken(self) -> str:
        """Take what is new on GitHub, if there is anything and nothing is in the way.
        Returns what was done, for the log, or nothing."""
        if not self.wanted or time.monotonic() - self.looked < UPDATE_EVERY:
            return ""
        self.looked = time.monotonic()
        try:
            here = git("rev-parse", "HEAD")
            git("fetch", "--quiet", "--no-tags")
            there = git("rev-parse", "@{upstream}")
            if here == there:
                self.said = ""
                return ""
            if subprocess.run(["git", "merge-base", "--is-ancestor", here, there], cwd=ROOT).returncode:
                self._say("GitHub has other commits than this copy, which has some of its own: "
                          "not updating (git status will show)")
                return ""
            busy = self._busy()
            if busy:
                self._say(f"New commits on GitHub ({there[:7]}); waiting to take them: {busy}")
                return ""
            self.changed_watchdog = bool(git("diff", "--name-only", here, there, "--", "scripts/always_on.py"))
            git("merge", "--ff-only", "--quiet", there)
            return f"updated from {here[:7]} to {there[:7]}"
        except FileNotFoundError:
            self.wanted = False
            self._say("git is not on the PATH: the code is not kept up to date")
        except (RuntimeError, subprocess.SubprocessError, OSError) as error:
            self._say(f"Could not look for updates: {error}")
        return ""


def watch(backend, updates) -> str:
    """Return, with the reason, once the backend needs starting again."""
    misses, up = 0, False
    while True:
        try:
            return f"run_local.py exited with code {backend.wait(timeout=CHECK_EVERY)}"
        except subprocess.TimeoutExpired:
            pass
        down = [port for port in PORTS if not answers(port)]
        if not down:
            if not up:
                log.info("Backend is up: ports %s answer", ", ".join(map(str, PORTS)))
            misses, up = 0, True
            update = updates.taken()
            if update:
                return update
            continue
        misses += 1
        log.warning("Check %d/%d: nothing answers on port %s", misses, MISSES, ", ".join(map(str, down)))
        if misses >= MISSES:
            return f"port {', '.join(map(str, down))} did not answer {MISSES} checks in a row"


def keep_awake():
    """Ask Windows not to sleep when idle, for as long as this thread runs. The screen may still
    turn off; closing the lid is governed by the power settings, not by this."""
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes, set_state.restype = [ctypes.c_uint32], ctypes.c_uint32
    if not set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        log.warning("SetThreadExecutionState failed: Windows may still sleep when idle")


def run(update: bool = True):
    check_environment()
    LOGS.mkdir(exist_ok=True)
    lock = open(LOGS / "always_on.lock", "wb")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit("Another always_on.py run is already watching this backend")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[RotatingFileHandler(LOGS / "always_on.log", maxBytes=1_000_000,
                                                      backupCount=3, encoding="utf-8"),
                                  logging.StreamHandler()])
    log.info("Watchdog started (PID %d)%s", os.getpid(),
             "" if update else "; not keeping the code up to date")
    keep_awake()
    backend = None
    updates = Updates(update)
    try:
        while True:
            try:
                clear_ports()
                backend, began = start(), time.monotonic()
                reason = watch(backend, updates)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                reason, began = str(error), time.monotonic()
                log.error("%s", reason)
            if backend is not None:
                if backend.poll() is None:
                    kill_tree(backend.pid)
                backend.wait()
                backend = None  # an exited launcher may leave children: clear_ports() ends them
            if updates.changed_watchdog:
                # This file itself is new: hand over to a fresh copy of it, in this window.
                log.warning("The watchdog was updated: starting the new one (%s)", reason)
                clear_ports()
                lock.close()
                subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run"], cwd=ROOT)
                return
            # Retry at once after a long run; wait a while when it fails straight away.
            pause = 2 if time.monotonic() - began > 120 else CHECK_EVERY
            log.warning("Starting again in %d s: %s", pause, reason)
            time.sleep(pause)
    except KeyboardInterrupt:
        log.info("Stopping")
    finally:
        if backend is not None and backend.poll() is None:
            kill_tree(backend.pid)
        log.info("Watchdog stopped")


def main():
    if os.name != "nt":
        sys.exit("always_on.py is for Windows")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].replace("\n", " "))
    parser.add_argument("action", choices=["install", "uninstall", "run"])
    parser.add_argument("--no-update", action="store_true",
                        help="with run: do not take new commits from GitHub")
    args = parser.parse_args()
    if args.action == "run":
        run(update=not args.no_update)
    else:
        {"install": install, "uninstall": uninstall}[args.action]()


if __name__ == "__main__":
    main()
