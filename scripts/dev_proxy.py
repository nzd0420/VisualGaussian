#!/usr/bin/env python3
"""Receive scans, forward /api/* to the training server, and serve the backend's page.

The server in front of the training server, on the same computer; scripts/run_local.py
starts both. A headset sends its scans here (scripts/webxr_scan.py turns each into a
training scene), follows the training through /api/*, and the backend's own page
(viewer/dashboard.html) is served from here.

    python3 scripts/dev_proxy.py                        # http://localhost:8090
    python3 scripts/dev_proxy.py --public --port 6006   # every address, token required

--public is for something in front of it that adds HTTPS and gives it an address a
headset reaches: Tailscale Funnel, or a cloud GPU instance's public port. Then every
request must carry the access token (ACCESS_TOKEN in scripts/local.env, made on the
first run): the app sends `Authorization: Bearer <token>`, a browser is asked for it
once and keeps it in a cookie.
"""
import argparse
import hmac
import http.client
import json
import math
import os
import mimetypes
import secrets
import socket
import time
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import re

import dashboard
import webxr_scan
from webxr_scan import Scans, checked_pose, photo_poses, read_poses, settings

ROOT = (Path(__file__).resolve().parent.parent / "viewer").resolve()
DEBUG = (Path(__file__).resolve().parent.parent / "captures" / "_debug").resolve()


def local_addresses() -> list:
    """This computer's IPv4 addresses that another device on the network could use."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    try:  # the address of the default route, in case the host name does not resolve
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # nothing is sent
            found.add(probe.getsockname()[0])
    except OSError:
        pass
    usable = [a for a in found if not a.startswith(("127.", "169.254."))]
    return sorted(usable, key=lambda a: (not a.startswith("192.168."), a))


COOKIE = "darkroom_token"
MAX_BODY = 64 << 20  # bytes; a long scan's pose history is a few megabytes
LOGIN_PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Darkroom</title>
<style>body{font:18px system-ui,sans-serif;background:#0a0c11;color:#eef1f6;display:grid;
place-items:center;min-height:100vh;margin:0}form{display:grid;gap:12px;width:min(90vw,360px)}
input,button{font:inherit;padding:12px;border-radius:8px;border:1px solid #2a3040;
background:#1b1f29;color:inherit}button{background:#7cf3c6;color:#0a0c11;border:0}</style>
<form method="post" action="/login"><label for="token">Access token</label>
<input id="token" name="token" type="password" autocomplete="current-password" autofocus>
<button>Open</button>__NOTE__</form>"""


def new_token() -> str:
    """Make an access token and keep it in scripts/local.env, where settings() reads it."""
    token = secrets.token_urlsafe(24)
    path = Path(__file__).with_name("local.env")
    text = path.read_text() if path.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(text + "\n# What every request to a public server must carry.\n"
                    f"ACCESS_TOKEN={token}\n")
    path.chmod(0o600)
    return token


def make_handler(upstream_host, upstream_port, scans, token="", headset=None):
    # For the backend's own page (viewer/dashboard.html, GET /dash/state): what the
    # headset has sent of late, keys that open the page once, a scan's newest photos,
    # and this computer's graphics card.
    headset = headset or dashboard.Headset()
    once, photos, card = dashboard.Once(), dashboard.Photos(), dashboard.Card()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _matches(self, offered: str) -> bool:
            return hmac.compare_digest(offered.encode(), token.encode())

        def _allowed(self) -> bool:
            """With an access token set, has this request shown it? An app sends it in an
            Authorization header; a browser in the cookie that /login gave it."""
            if not token:
                return True
            header = self.headers.get("Authorization", "")
            if header.startswith("Bearer "):
                return self._matches(header[7:].strip())
            try:
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                return False
            return COOKIE in cookie and self._matches(cookie[COOKIE].value)

        def _refuse(self, note="", page=False):
            """401: the login page for someone opening a page, a short message otherwise.
            The connection is closed, so an unread request body is not mistaken for the
            next request."""
            self.close_connection = True
            extra = {"WWW-Authenticate": "Bearer", "Connection": "close"}
            if page or "text/html" in self.headers.get("Accept", ""):
                page = LOGIN_PAGE.replace("__NOTE__", f"<small>{note}</small>" if note else "")
                return self._reply(401, page.encode(), "text/html; charset=utf-8", extra)
            self._reply(401, b"access token required", extra=extra)

        def _login(self):
            """The login page's form: the right token is kept by the browser as a cookie."""
            length = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(self.rfile.read(length).decode("utf-8", "replace")) if length else {}
            if not token or not self._matches(form.get("token", [""])[0].strip()):
                time.sleep(0.5)
                return self._refuse("That is not the token.", page=True)
            self._reply(303, extra={"Location": "/dashboard.html", "Set-Cookie": self._cookie()})

        def _cookie(self) -> str:
            # Over plain HTTP only this computer itself is served, and it needs no Secure.
            local = self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")
            return (f"{COOKIE}={token}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict"
                    + ("" if local else "; Secure"))

        def _login_once(self):
            """GET /login?once=<key>: the program that started the servers, which has the
            token, asked for the key (POST /login/once) and sent the browser here, so the
            token itself is in no address. The browser gets the cookie that the login
            form gives, and the backend's own page."""
            key = parse_qs(urlparse(self.path).query).get("once", [""])[0]
            if not token:
                return self._reply(303, extra={"Location": "/dashboard.html"})
            if not once.take(key):
                return self._refuse("That link has been used already, or is too old.", page=True)
            self._reply(303, extra={"Location": "/dashboard.html", "Set-Cookie": self._cookie()})

        def _own_page(self) -> bool:
            """Whether it is this server's own page asking, or the program that started
            the servers: what either asks for is not the headset's doing."""
            return bool(self.headers.get("X-Darkroom-Page")) or \
                self.headers.get("User-Agent", "").startswith("darkroom-backend")

        def _dash(self):
            """GET /dash/state: all that the backend's own page shows, in one answer:
            what the headset is doing (dashboard.Headset), the scan's status, the
            training server's, the scan's newest photos and the graphics card.
            `after`: the head's poses newer than this, in the headset's milliseconds."""
            try:
                after = float(parse_qs(urlparse(self.path).query).get("after", ["0"])[0])
            except ValueError:
                after = 0.0
            try:
                upstream = http.client.HTTPConnection(upstream_host, upstream_port, timeout=5)
                upstream.request("GET", "/api/status")
                training = json.loads(upstream.getresponse().read())
                upstream.close()
            except (OSError, ValueError):
                training = {"state": "offline"}
            scan = scans.report()
            name = scan.get("id") or (training.get("config") or {}).get("scene", "")
            said = headset.report(after)
            said["doing"] = headset.doing(scan, training.get("state", ""))
            folder = dashboard.scan_folder(webxr_scan.CAPTURES, name) if name else None
            body = {"headset": said, "scan": scan, "training": training, "photos": photos.of(folder),
                    "card": card.now()}
            self._reply(200, json.dumps(body).encode(), "application/json")

        def _reply(self, code, body=b"", content_type="text/plain", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self, method):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            try:
                upstream = http.client.HTTPConnection(upstream_host, upstream_port, timeout=60)
                upstream.request(method, self.path, body=body,
                                 headers={"Content-Type": "application/json"})
                response = upstream.getresponse()
                data = response.read()
            except OSError as error:
                return self._reply(502, f"training server unreachable: {error}".encode())
            self._reply(response.status, data,
                        response.getheader("Content-Type", "application/octet-stream"))

        def _proxy_stream(self):
            """Pass the frame stream through as it arrives, without buffering it."""
            try:
                upstream = http.client.HTTPConnection(upstream_host, upstream_port, timeout=30)
                upstream.request("GET", self.path)
                response = upstream.getresponse()
            except OSError as error:
                return self._reply(502, f"training server unreachable: {error}".encode())
            self.send_response(response.status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while chunk := response.read1(1 << 16):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                upstream.close()

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/login":
                return self._login_once()
            if not self._allowed():
                return self._refuse()
            sent = "" if self._own_page() else headset.note(self.path)
            if self.path.startswith("/dash/state"):
                return self._dash()
            if self.path.startswith("/scan/photos"):
                # Every left-camera photo of a scan with the pose it was taken from.
                query = parse_qs(urlparse(self.path).query)
                try:
                    # `latency_ms` tries another figure for how long before its
                    # timestamp a photo was taken than the one scans are built with.
                    latency = float(query.get("latency_ms", [scans.latency_ms])[0])
                    # `track=1` pairs every photo with the head's path, also those that
                    # came with the head at their own moment.
                    found = photo_poses(scans._dir(query["id"][0]), scans.calibration, latency,
                                        track=query.get("track", ["0"])[0] == "1")
                except (KeyError, ValueError, OSError):
                    return self._reply(404, b"{}", "application/json")
                return self._reply(200, json.dumps(found).encode(), "application/json")
            if self.path.startswith("/scan/photo?"):
                query = parse_qs(urlparse(self.path).query)
                name = query.get("name", [""])[0]
                try:
                    if not re.fullmatch(r"(left|right)_\d{4}\.jpg", name):
                        raise ValueError(name)
                    data = (scans._dir(query["id"][0]) / "frames" / name).read_bytes()
                except (KeyError, ValueError, OSError):
                    return self._reply(404, b"not found")
                return self._reply(200, data, "image/jpeg")
            if self.path.startswith("/scan/poses"):
                # The head path of a recorded scan, thinned to about 30 samples a second.
                # `all=1`: every pose there is, those sent while photos were added
                # included, for looking into a scan.
                query = parse_qs(urlparse(self.path).query)
                try:
                    if query.get("all", ["0"])[0] == "1":
                        rows = read_poses(scans._dir(query["id"][0]))
                    else:
                        rows = json.loads((scans._dir(query["id"][0]) / "poses.json").read_text())[::3]
                except (KeyError, ValueError, OSError):
                    return self._reply(404, b"[]", "application/json")
                return self._reply(200, json.dumps(rows).encode(), "application/json")
            if self.path.startswith("/scan/status"):
                return self._reply(200, json.dumps(scans.report()).encode(), "application/json")
            if self.path.startswith("/api/stream"):
                if sent:
                    headset.stream(+1)
                try:
                    return self._proxy_stream()
                finally:
                    if sent:
                        headset.stream(-1)
            if self.path.startswith("/api/"):
                return self._proxy("GET")
            # What is left is a file of the backend's own page, which is also what the
            # server's bare address opens.
            relative = self.path.split("?", 1)[0].lstrip("/") or "dashboard.html"
            if relative == "dashboard":
                relative = "dashboard.html"
            target = (ROOT / relative).resolve()
            if ROOT not in target.parents or not target.is_file():
                return self._reply(404, b"not found")
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix == ".js":
                content_type = "text/javascript"
            self._reply(200, target.read_bytes(), content_type)

        def _debug(self):
            """POST /debug/log: the app's own log, a few lines at a time. Kept in
            captures/_debug/log.jsonl, and shown on the backend's page."""
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            DEBUG.mkdir(parents=True, exist_ok=True)
            with open(DEBUG / "log.jsonl", "ab") as file:
                file.write(body.strip() + b"\n")
            if not self._own_page():
                headset.log(body)
            self._reply(200, b"ok")

        def _scan(self):
            """A scan from the headset: photos arrive one by one, then the pose history."""
            url = urlparse(self.path)
            query = {key: value[0] for key, value in parse_qs(url.query).items()}
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            try:
                if url.path == "/scan/frame":
                    # A sender that knows its camera's intrinsics for this picture gives them.
                    given = {key: float(query[key]) for key in ("fx", "fy", "cx", "cy") if key in query}
                    # And one that asked the headset where the head was at that moment.
                    head = [float(value) for value in query["head"].split(",")] if "head" in query else None
                    # And one that knows where the camera sits in its own headset.
                    # Numbers that cannot be a lens pose are left out, and the photo is taken
                    # with the calibration file's, as one sent without them is.
                    seat = None
                    if "lt" in query and "lr" in query:
                        try:
                            seat = checked_pose(query["lt"].split(","), query["lr"].split(","))
                        except ValueError:
                            pass
                    # And what the camera said of the picture itself, kept with it: how old
                    # its timestamp made it when the sender had it, and how long it was
                    # exposed, both in milliseconds.
                    noted = {}
                    for key, name in (("age", "stamp_age_ms"), ("exp", "exposure_ms")):
                        try:
                            value = float(query[key])
                        except (KeyError, ValueError):
                            continue
                        if math.isfinite(value):
                            noted[name] = value
                    scans.add_frame(query["id"], query["side"], int(query["n"]), float(query["t"]),
                                    int(query["w"]), int(query["h"]), body,
                                    given if len(given) == 4 else None, head, seat, noted or None)
                    if not self._own_page():
                        headset.photo(query["id"], float(query["t"]), head)
                elif url.path == "/scan/depth":
                    scans.add_depth(query["id"], float(query["t"]), body)
                elif url.path == "/scan/path":
                    # While a scan trains and photos are added to it: a piece of the head's
                    # path, which gives the photos it reaches their poses (TopUp).
                    poses = json.loads(body)["poses"]
                    found = scans.add_path(query["id"], poses)
                    if not self._own_page():
                        headset.path(poses)
                    return self._reply(200, json.dumps(found).encode(), "application/json")
                elif url.path == "/scan/reset":
                    scans.status = {"state": "idle"}
                    scans.topup = None
                elif url.path == "/scan/again":
                    # Train a scan again from what was kept of it (Scans.again).
                    scans.again(query["id"], json.loads(body or b"{}"))
                elif url.path == "/scan/finish":
                    payload = json.loads(body)
                    scans.finish(query["id"], payload["poses"], payload.get("options", {}))
                else:
                    return self._reply(404, b"not found")
            except (KeyError, ValueError) as error:
                return self._reply(400, str(error).encode())
            self._reply(200, b"ok")

        def do_POST(self):
            if int(self.headers.get("Content-Length") or 0) > MAX_BODY:
                self.close_connection = True
                return self._reply(413, b"too large", extra={"Connection": "close"})
            if self.path.split("?", 1)[0] == "/login":
                return self._login()
            if not self._allowed():
                return self._refuse()
            if not self._own_page():
                headset.note(self.path)
            if self.path.split("?", 1)[0] == "/login/once":
                # A key that opens the backend's page once, for whoever has the token.
                return self._reply(200, json.dumps({"key": once.make()}).encode(), "application/json")
            if self.path.startswith("/scan/"):
                return self._scan()
            if self.path.startswith("/debug/"):
                return self._debug()
            if self.path.startswith("/api/"):
                return self._proxy("POST")
            self._reply(404, b"not found")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 to serve the local network as well")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8090)))
    parser.add_argument("--public", action="store_true",
                        help="serve the internet from behind a gateway that adds HTTPS: "
                             "listens on every address and requires the access token")
    parser.add_argument("--upstream", default="127.0.0.1:8765",
                        help="the training server, which reads this computer's scenes/ folder")
    args = parser.parse_args()
    token = settings()["ACCESS_TOKEN"]
    if args.public:
        args.host = "0.0.0.0"
        if not token:
            token = new_token()
            print("Made an access token: ACCESS_TOKEN in scripts/local.env", flush=True)
    upstream_host, upstream_port = args.upstream.rsplit(":", 1)
    scans = Scans(upstream_host, int(upstream_port))
    handler = make_handler(upstream_host, int(upstream_port), scans, token)
    if token:
        print("Requests must carry the access token (ACCESS_TOKEN in scripts/local.env)",
              flush=True)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    shown = ["localhost", *local_addresses()] if args.host == "0.0.0.0" else [args.host]
    for address in shown:
        print(f"Backend on http://{address}:{args.port}  (api -> {args.upstream})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
