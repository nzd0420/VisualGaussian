"""What the backend's own page (viewer/dashboard.html) is told beside the training itself:
what the headset is doing, as far as the requests it makes say, and what the graphics
card of this computer is doing. dev_proxy.py answers GET /dash/state with it.

Nothing here asks the headset for anything. A headset sends photos, pieces of its
head's path, its own log, and asks for the scene's frames; what it is doing is read off
which of those came and when.
"""
import collections
import json
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path

# An address in a line of the headset's log is not shown: the page may be on a screen
# that others see, and the address of this computer is half of what reaches it.
ADDRESS = re.compile(r"https?://[^\s\"'<>]+|[\w.-]+\.ts\.net[^\s\"'<>]*")

# Which requests are a headset's, and what each says it is doing.
KINDS = (("/scan/frame", "photo"), ("/scan/depth", "depth"), ("/scan/path", "path"),
         ("/scan/finish", "finish"), ("/scan/reset", "reset"), ("/api/reset", "reset"),
         ("/api/stop", "stop"), ("/scan/status", "poll"), ("/api/status", "poll"),
         ("/api/stream", "stream"), ("/api/ack", "ack"), ("/debug/log", "log"),
         ("/mirror/frame", "mirror"))

AWAY_S = 15.0   # nothing from the headset for this long: it is taken to be away
PHOTO_S = 6.0   # a photo within this: photos are being taken


def kind_of(path: str) -> str:
    """What a request to `path` is, of the things a headset sends; nothing for any other."""
    path = path.split("?", 1)[0]
    for start, kind in KINDS:
        if path == start:
            return kind
    return ""


class Headset:
    """What the headset has sent of late, and what that says it is doing."""

    def __init__(self, now=time.time):
        self.now = now
        self.lock = threading.Lock()
        self.seen = 0.0                 # when anything last came
        self.counts: dict = {}          # kind -> [how many, when the last]
        self.streams = 0                # frame streams it has open
        self.scan = ""                  # the scan its last photo was for
        self.photos = 0                 # photos of that scan it has sent
        self.trail = collections.deque(maxlen=600)   # head poses [t_ms, px, py, pz, qx, qy, qz, qw]
        self.lines = collections.deque(maxlen=200)   # [when, a line of its log]
        self.events = collections.deque(maxlen=60)   # [when, what]: a scan begun, finished, reset

    def note(self, path: str) -> str:
        """A request of the headset's has come. Returns its kind."""
        kind = kind_of(path)
        if not kind:
            return ""
        now = self.now()
        with self.lock:
            self.seen = now
            count = self.counts.setdefault(kind, [0, 0.0])
            count[0] += 1
            count[1] = now
            if kind in ("finish", "reset", "stop"):
                self.events.append([now, kind])
        return kind

    def photo(self, scan: str, t_ms: float, head: list | None):
        """A photo of `scan` has been taken in, with the head at its moment if it brought one."""
        with self.lock:
            if scan != self.scan:
                self.scan, self.photos = scan, 0
                self.events.append([self.now(), "scan"])
            self.photos += 1
            if head is not None and len(head) == 7:
                self._pose([t_ms, *head])

    def path(self, rows: list):
        """A piece of the head's path: every fourth pose is kept, which is enough to draw."""
        with self.lock:
            for row in rows[::4] + rows[-1:]:
                if len(row) >= 8:
                    self._pose([float(value) for value in row[:8]])

    def _pose(self, row: list):
        if self.trail and row[0] < self.trail[-1][0] - 5000.0:
            self.trail.clear()  # the headset's clock has started again: an app opened anew
        if not self.trail or row[0] > self.trail[-1][0]:
            self.trail.append(row)

    def stream(self, change: int):
        with self.lock:
            self.streams = max(0, self.streams + change)

    def log(self, body: bytes):
        """What the app sent of its own log: {"at": ms, "lines": [...]}."""
        try:
            said = json.loads(body)
            lines = [str(line) for line in said.get("lines", [])][:40]
        except (ValueError, AttributeError):
            return
        now = self.now()
        with self.lock:
            for line in lines:
                # As the app writes them, less the mark it puts before every line of its own.
                self.lines.append([now, ADDRESS.sub("<address>", line.removeprefix("[darkroom] "))[:300]])

    def doing(self, scan: dict, training: str) -> str:
        """One word for what the headset is doing: `scan` is the scan's status
        (Scans.report), `training` the training server's state.

        away       nothing has come from it for a quarter of a minute, or ever
        scanning   it is sending the photos of a scan that is not finished
        paused     it has sent photos of such a scan, and none for some seconds
        handed     the scan is finished and is being made ready to train
        walking    its scan is training and it is sending more photos of it
        watching   it has the scene's frames coming, and sends no photos
        idle       it is there and asks how things are, no more
        """
        now = self.now()
        with self.lock:
            seen, streams = self.seen, self.streams
            photo = self.counts.get("photo", [0, 0.0])[1]
        if not seen or now - seen > AWAY_S:
            return "away"
        state = scan.get("state", "idle")
        taking = now - photo < PHOTO_S
        if state == "receiving":
            return "scanning" if taking else "paused"
        if state in ("building", "uploading", "starting"):
            return "handed"
        if state == "training" and taking:
            return "walking"
        if streams > 0 and training in ("loading", "training", "done"):
            return "watching"
        return "idle"

    def report(self, after_ms: float = 0.0) -> dict:
        """For the page: when it was last heard from, what it has sent, the head's poses
        newer than `after_ms` (the page keeps the ones it has), and the end of its log."""
        now = self.now()
        with self.lock:
            if self.trail and after_ms > self.trail[-1][0]:
                after_ms = 0.0  # the page has poses of a clock that has since started again
            return {
                "seen": round(now - self.seen, 1) if self.seen else None,
                "sent": {kind: {"count": count, "age": round(now - at, 1)} for kind, (count, at) in self.counts.items()},
                "streams": self.streams,
                "scan": self.scan, "photos": self.photos,
                "poses": [row for row in self.trail if row[0] > after_ms][-240:],
                "log": [[round(now - at, 1), line] for at, line in list(self.lines)[-60:]],
                "events": [[round(now - at, 1), what] for at, what in self.events],
            }


class Once:
    """Keys that open the page once: the program that started the servers, which has
    the access token, asks for one and sends the browser to /login?once=<key>, so that
    the token itself is never in an address. A key is good for half a minute and once."""

    def __init__(self, life_s: float = 30.0, now=time.time):
        self.life_s, self.now = life_s, now
        self.keys: dict = {}
        self.lock = threading.Lock()

    def make(self) -> str:
        key = secrets.token_urlsafe(24)
        with self.lock:
            now = self.now()
            self.keys = {k: until for k, until in self.keys.items() if until > now}
            self.keys[key] = now + self.life_s
        return key

    def take(self, key: str) -> bool:
        with self.lock:
            until = self.keys.pop(key, 0.0)
        return until > self.now()


def scan_folder(captures: Path, name: str) -> Path | None:
    """The folder a scan's photos are in: its own, or for a scan being trained again
    (`<scan>-walk`, `<scan>-all`) the one it was made from."""
    safe = "".join(c for c in name if c.isalnum() or c in "_-")
    for candidate in (safe, safe.removesuffix("-walk").removesuffix("-all")):
        if candidate and (captures / candidate / "frames.jsonl").is_file():
            return captures / candidate
    return None


class Photos:
    """The newest photos of a scan, by name, read from the end of its frames.jsonl and
    read again only when that file has grown."""

    def __init__(self):
        self.key, self.found = None, {"id": "", "count": 0, "latest": []}

    def of(self, folder: Path | None, most: int = 12) -> dict:
        if folder is None:
            return {"id": "", "count": 0, "latest": []}
        lines = folder / "frames.jsonl"
        try:
            stat = lines.stat()
        except OSError:
            return {"id": folder.name, "count": 0, "latest": []}
        key = (str(lines), stat.st_size, stat.st_mtime_ns)
        if key != self.key:
            count, latest = 0, collections.deque(maxlen=most)
            with open(lines, "rb") as file:
                for line in file:
                    if not line.strip():
                        continue
                    count += 1
                    latest.append(line)
            names = []
            for line in latest:
                try:
                    record = json.loads(line)
                    names.append({"name": f"{record['side']}_{int(record['n']):04d}.jpg", "t": record["t"]})
                except (ValueError, KeyError):
                    continue
            self.key, self.found = key, {"id": folder.name, "count": count, "latest": names}
        return self.found


class Card:
    """The graphics card of this computer, as nvidia-smi tells it, asked at most every
    two seconds; nothing where there is no such program."""

    def __init__(self):
        self.at, self.found, self.missing = 0.0, None, False

    def now(self) -> dict | None:
        if self.missing or time.time() - self.at < 2.0:
            return self.found
        self.at = time.time()
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
                creationflags=0x08000000 if os.name == "nt" else 0).stdout.strip().splitlines()
            name, busy, used, total, warm = [part.strip() for part in out[0].split(",")]
            self.found = {"name": name, "busy": float(busy), "used_mb": float(used), "total_mb": float(total),
                          "temperature": float(warm)}
        except FileNotFoundError:
            self.missing, self.found = True, None
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            self.found = None
        return self.found
