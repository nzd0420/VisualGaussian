#!/usr/bin/env python3
"""Send a made-up scan to a running viewer server and watch it train: a check of the
whole path (upload, pose conversion, training, the frame stream) with no headset.

    python3 scripts/synthetic_scan.py http://127.0.0.1:8090
    ACCESS_TOKEN=... python3 scripts/synthetic_scan.py https://<public address> --photos 16

The scan is a walk in a small circle inside a box-shaped room with patterned walls. The
photos are ray-traced with the same lens model and timing the server assumes
(scripts/webxr_scan.py), so the camera poses it works out are exact and the held-out
PSNR climbs steadily: from 6 dB to about 22 dB over the default 3000 steps on an
RTX 3080 Ti. If it stays near 10 dB, the conversion and the photos disagree.

Needs numpy and Pillow. The access token is read from the ACCESS_TOKEN environment
variable, or from scripts/local.env.
"""
import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from webxr_scan import Lens, PoseHistory, settings  # noqa: E402

LATENCY_MS = 15.0  # what Scans() subtracts from a photo's timestamp
ROOM_MIN = np.array([-2.0, -2.6, -2.5])  # COLMAP world: y down, so the ceiling is at -2.6
ROOM_MAX = np.array([2.0, 0.0, 2.5])


def head_pose(t_ms: float, turn_ms: float):
    """Head pose in three.js axes: walking a 0.5 m circle, looking outwards, bobbing a bit."""
    a = 2 * np.pi * t_ms / turn_ms
    position = [0.5 * np.sin(a), 1.6 + 0.08 * np.sin(3 * a), -0.5 * np.cos(a)]
    half = -a / 2  # yaw about +y; at a = 0 the head looks along -z
    return position, [0.0, np.sin(half), 0.0, np.cos(half)]


def wall_colour(points: np.ndarray, face: np.ndarray) -> np.ndarray:
    """A different pattern on each of the six faces: stripes, checks and a smooth wash."""
    rgb = np.zeros(points.shape, np.float64)
    for index in range(6):
        hit = face == index
        if not hit.any():
            continue
        axis = index // 2
        u, v = (points[hit][:, k] for k in range(3) if k != axis)
        check = ((np.floor(u * 4) + np.floor(v * 4)) % 2) * 0.35
        wash = 0.5 + 0.5 * np.sin(u * (2.1 + index) + v * (1.3 + 0.7 * index))
        dots = (np.sin(u * 23 + index) * np.sin(v * 19 - index) > 0.6) * 0.3
        base = np.array([[0.9, 0.5, 0.3], [0.3, 0.7, 0.9], [0.5, 0.9, 0.4],
                         [0.9, 0.8, 0.3], [0.7, 0.4, 0.9], [0.4, 0.9, 0.8]])[index]
        rgb[hit] = np.clip(base * (0.35 + 0.4 * wash[:, None]) + check[:, None] + dots[:, None], 0, 1)
    return rgb


def photo(lens: Lens, R: np.ndarray, C: np.ndarray) -> bytes:
    """What a camera at C with camera-to-world rotation R sees of the room, as a JPEG."""
    v, u = np.mgrid[0:lens.height, 0:lens.width]
    rays = np.stack([(u + 0.5 - lens.cx) / lens.fx, (v + 0.5 - lens.cy) / lens.fy,
                     np.ones(u.shape)], axis=-1).reshape(-1, 3) @ R.T
    with np.errstate(divide="ignore"):
        ahead = np.where(rays > 0, (ROOM_MAX - C) / rays, (ROOM_MIN - C) / rays)
    ahead = np.where(np.isfinite(ahead) & (ahead > 0), ahead, np.inf)  # rays along a wall
    axis = np.argmin(ahead, axis=1)
    distance = ahead[np.arange(len(rays)), axis]
    points = C + rays * distance[:, None]
    face = axis * 2 + (rays[np.arange(len(rays)), axis] > 0)
    rgb = (wall_colour(points, face) * 255).astype(np.uint8).reshape(lens.height, lens.width, 3)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "JPEG", quality=90)
    return out.getvalue()


class Client:
    def __init__(self, base: str, token: str):
        self.base, self.token = base.rstrip("/"), token

    def call(self, path: str, body: bytes | None = None, timeout: float = 120.0):
        request = urllib.request.Request(self.base + path, data=body,
                                         method="POST" if body is not None else "GET")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        return urllib.request.urlopen(request, timeout=timeout)

    def json(self, path: str, body: bytes | None = None):
        return json.load(self.call(path, body))


def read_exact(stream, count: int) -> bytes:
    data = b""
    while len(data) < count:
        chunk = stream.read(count - len(data))
        if not chunk:
            raise ConnectionError("stream closed")
        data += chunk
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", help="the viewer server, e.g. http://127.0.0.1:8090")
    parser.add_argument("--photos", type=int, default=40, help="photos per camera")
    parser.add_argument("--size", type=int, default=1024, help="photo width and height")
    parser.add_argument("--steps", type=int, default=3000, help="training steps")
    parser.add_argument("--own-intrinsics", action="store_true",
                        help="send 1280x960 photos from a lens of its own, with their intrinsics, "
                             "as the headset app does")
    parser.add_argument("--watch", type=float, default=60.0,
                        help="seconds to follow the frame stream (0: until training ends)")
    args = parser.parse_args()
    client = Client(args.base, settings()["ACCESS_TOKEN"])
    calibration = json.loads(Path(__file__).with_name("quest_cameras.json").read_text())
    lenses = {side: Lens(calibration[side], args.size, args.size) for side in ("left", "right")}
    sizes, given = f"&w={args.size}&h={args.size}", {side: "" for side in lenses}
    if args.own_intrinsics:
        own = {"left": {"fx": 868.0, "fy": 869.5, "cx": 644.3, "cy": 477.1},
               "right": {"fx": 866.2, "fy": 867.9, "cx": 636.8, "cy": 482.6}}
        lenses = {side: Lens(calibration[side], 1280, 960, own[side]) for side in own}
        sizes = "&w=1280&h=960"
        given = {side: "".join(f"&{key}={value}" for key, value in own[side].items()) for side in own}

    try:
        client.json("/scan/status")
    except urllib.error.HTTPError as error:
        sys.exit(f"The server answered {error.code}"
                 + (": set ACCESS_TOKEN to its access token" if error.code == 401 else ""))

    every_ms, turn_ms = 450.0, args.photos * 450.0
    poses = []
    for t in np.arange(-200.0, turn_ms + 200.0, 1000.0 / 90):
        position, quaternion = head_pose(t, turn_ms)
        poses.append([float(t), *position, *quaternion])
    history = PoseHistory(poses)
    scan_id = f"scan-synthetic-{time.strftime('%H%M%S')}"
    started, sent = time.time(), 0
    for n in range(args.photos):
        t = n * every_ms
        head = history.at(t - LATENCY_MS)
        for side, lens in lenses.items():
            jpeg = photo(lens, *lens.pose(*head))
            client.call(f"/scan/frame?id={scan_id}&side={side}&n={n}&t={t}{sizes}{given[side]}",
                        jpeg).read()
            sent += len(jpeg)
    took = time.time() - started
    print(f"{scan_id}: sent {2 * args.photos} photos, {sent / 1e6:.1f} MB in {took:.0f} s", flush=True)
    client.call(f"/scan/finish?id={scan_id}", json.dumps(
        {"poses": poses, "options": {"steps": args.steps}}).encode()).read()

    state = ""
    while True:
        status = client.json("/scan/status")
        if status.get("id") == scan_id and status["state"] != state:
            state = status["state"]
            print(f"  scan: {state} {status.get('message', '')}", flush=True)
        if state in ("training", "error"):
            break
        time.sleep(1)
    if state == "error":
        sys.exit(1)

    # Follow the frame stream as a viewer would, acknowledging each frame.
    viewer = f"synthetic{int(time.time()) % 100000}"
    stream = client.call(f"/api/stream?id={viewer}", timeout=30)
    began, frames, received, arrivals, last = time.time(), 0, 0, [], None
    ended = None  # when training was first seen to have ended
    while args.watch == 0 or time.time() - began < args.watch:
        prefix = read_exact(stream, 8)
        if prefix[:4] != b"LSPL":
            sys.exit("the stream is not in the LSPL format: something in between rewrote it")
        meta = json.loads(read_exact(stream, int.from_bytes(prefix[4:], "little")))
        if not meta.get("bytes"):
            # A heartbeat. Once training has ended, the last frame may still be on its
            # way on a slow link: wait for it, for a while.
            status = client.json("/api/status")
            if status["state"] in ("done", "error", "stopped"):
                ended = ended or time.time()
                if status["state"] != "done" or (last and last["step"] >= status["step"]) \
                        or time.time() - ended > 60:
                    break
            continue
        read_exact(stream, meta["bytes"])
        frames, received, last = frames + 1, received + meta["bytes"], meta
        arrivals.append(time.time() - began)
        client.call(f"/api/ack?id={viewer}&run={meta['run']}&seq={meta['seq']}", b"").read()
        if frames % 10 == 1:
            print(f"  frame {frames}: step {meta['step']}, {meta['gaussians']} Gaussians, "
                  f"PSNR {meta['psnr']:.1f} dB, {meta['bytes'] / 1e3:.0f} kB, "
                  f"made {meta['elapsed']:.1f} s into the run", flush=True)
    stream.close()
    status = client.json("/api/status")
    gaps = np.diff(arrivals) if len(arrivals) > 1 else np.array([0.0])
    print(f"stream: {frames} frames, {received / 1e6:.1f} MB in {time.time() - began:.0f} s; "
          f"gap between frames median {np.median(gaps):.2f} s, longest {gaps.max():.2f} s")
    print(f"training: {status['state']}, step {status['step']}/{status['max_steps']}, "
          f"{status['gaussians']} Gaussians, {status['steps_per_sec']:.0f} steps/s"
          + (f", last frame PSNR {last['psnr']:.1f} dB" if last else ""))
    if status["state"] == "error":
        print(status["error"][-800:])
        sys.exit(1)


if __name__ == "__main__":
    main()
