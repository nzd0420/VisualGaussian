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

With --depth each moment's photos come with what the headset's depth sensor would have
measured, as the headset app sends it: the scan starts from those points, and photos
added later are given their distances (scripts/webxr_scan.py).

With --rooms 2 there is a second room behind a door, and the scan goes on into it:

    python3 scripts/synthetic_scan.py http://127.0.0.1:8090 --rooms 2 --watch 0

The first room is scanned and training starts, as before. A third of the way through,
the walk goes on through the door and round the second room, and its photos are sent as
they are taken, with the head's path a second at a time: the run takes them in, grows,
and gets longer (server/growth.py). At the end the held-out PSNR is given for each room.
Two more runs give what to compare that with:

    --order first      the first room only: what it comes to when nothing is added
    --order together   every photo in one scan, trained from the start for as many
                       steps as the grown run took (--steps): the most to hope for

Needs numpy and Pillow. The access token is read from the ACCESS_TOKEN environment
variable, or from scripts/local.env.
"""
import argparse
import io
import json
import sys
import threading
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
# With --rooms 2: a second room beyond the wall at z = 2.5, through a door in that wall.
ROOM_B_MIN = np.array([-2.0, -2.6, 2.5])
ROOM_B_MAX = np.array([2.0, 0.0, 7.5])
ROOMS = [(ROOM_MIN, ROOM_MAX), (ROOM_B_MIN, ROOM_B_MAX)]
DOOR_HALF, DOOR_TOP = 0.6, -2.1  # the door: 1.2 m wide, from the floor up to 2.1 m
WALK_MS = 10000.0  # from the first circle to the second, 5 m at half a metre a second


def head_pose(t_ms: float, turn_ms: float):
    """Head pose in three.js axes: walking a 0.5 m circle, looking outwards, bobbing a bit."""
    a = 2 * np.pi * t_ms / turn_ms
    position = [0.5 * np.sin(a), 1.6 + 0.08 * np.sin(3 * a), -0.5 * np.cos(a)]
    half = -a / 2  # yaw about +y; at a = 0 the head looks along -z
    return position, [0.0, np.sin(half), 0.0, np.cos(half)]


def head_pose_two(t_ms: float, turn_ms: float):
    """With two rooms: the circle in the first, then straight through the door (the
    circle ends facing it), then the same circle 5 m on, in the middle of the second."""
    if t_ms <= turn_ms:
        return head_pose(t_ms, turn_ms)
    along = min((t_ms - turn_ms) / WALK_MS, 1.0)
    a = 2 * np.pi * max(t_ms - turn_ms - WALK_MS, 0.0) / turn_ms
    position = [0.5 * np.sin(a), 1.6 + 0.08 * np.sin(3 * a), -5.0 * along - 0.5 * np.cos(a)]
    half = -(2 * np.pi + a) / 2
    return position, [0.0, np.sin(half), 0.0, np.cos(half)]


def wall_colour(points: np.ndarray, face: np.ndarray, room: int = 0) -> np.ndarray:
    """A different pattern on each of the six faces: stripes, checks and a smooth wash.
    The second room has the patterns on other faces."""
    rgb = np.zeros(points.shape, np.float64)
    for index in range(6):
        hit = face == (index + 3 * room) % 6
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


def walls(C: np.ndarray, rays: np.ndarray, room: int):
    """Where rays from C leave a room, and by which of its six faces. C may be outside,
    looking in through the door: then it is the far side that the rays leave by."""
    low, high = ROOMS[room]
    with np.errstate(divide="ignore", invalid="ignore"):
        ahead = np.where(rays > 0, (high - C) / rays, (low - C) / rays)
    ahead = np.where(np.isfinite(ahead) & (ahead > 0), ahead, np.inf)  # rays along a wall
    axis = np.argmin(ahead, axis=1)
    distance = ahead[np.arange(len(rays)), axis]
    return C + rays * distance[:, None], axis * 2 + (rays[np.arange(len(rays)), axis] > 0)


def seen(C: np.ndarray, rays: np.ndarray, rooms: int = 1):
    """What rays from C end on: the points, and their colours. With two rooms, a ray
    through the door ends in the other one."""
    room = 1 if rooms == 2 and C[2] > ROOM_MAX[2] else 0
    points, face = walls(C, rays, room)
    colour = wall_colour(points, face, room)
    if rooms == 2:
        # The wall between the rooms is face 5 of the first and face 4 of the second.
        door = ((face == (5 if room == 0 else 4)) & (np.abs(points[:, 0]) < DOOR_HALF)
                & (points[:, 1] > DOOR_TOP))
        if door.any():
            beyond, beyond_face = walls(C, rays[door], 1 - room)
            points[door] = beyond
            colour[door] = wall_colour(beyond, beyond_face, 1 - room)
    return points, colour


def photo(lens: Lens, R: np.ndarray, C: np.ndarray, rooms: int = 1) -> bytes:
    """What a camera at C with camera-to-world rotation R sees of the room, as a JPEG.
    With two rooms, also what it sees of the other one through the door."""
    v, u = np.mgrid[0:lens.height, 0:lens.width]
    rays = np.stack([(u + 0.5 - lens.cx) / lens.fx, (v + 0.5 - lens.cy) / lens.fy,
                     np.ones(u.shape)], axis=-1).reshape(-1, 3) @ R.T
    _, colour = seen(C, rays, rooms)
    rgb = (colour * 255).astype(np.uint8).reshape(lens.height, lens.width, 3)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "JPEG", quality=90)
    return out.getvalue()


def depth_capture(R: np.ndarray, C: np.ndarray, rooms: int = 1, side: int = 64,
                  half: float = 0.9, reach: float = 8.0) -> bytes:
    """What the headset's depth sensor would send for a camera at C: a grid of `side`
    by `side` points of the room, out to `half` (a tangent) on every side of where it
    looks and no farther off than `reach`, as float32 x, y, z in WebXR's axes (the
    headset app's Depth.cs)."""
    across = (np.arange(side) + 0.5) / side * 2 * half - half
    x, y = np.meshgrid(across, across)
    points, _ = seen(C, np.stack([x.ravel(), y.ravel(), np.ones(side * side)], axis=1) @ R.T, rooms)
    off = ((points - C) @ R)[:, 2]
    points = points[(off >= 0.25) & (off <= reach)]
    return (points * np.array([1.0, -1.0, -1.0])).astype(np.float32).tobytes()


class Client:
    def __init__(self, base: str, token: str):
        self.base, self.token = base.rstrip("/"), token

    def call(self, path: str, body: bytes | None = None, timeout: float = 120.0):
        request = urllib.request.Request(self.base + path, data=body,
                                         method="POST" if body is not None else "GET")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        # Tried again when the link drops, as the app does with each photo: one dropped
        # connection otherwise ended the walk, and the run was of half its photos.
        for attempt in range(5):
            try:
                return urllib.request.urlopen(request, timeout=timeout)
            except urllib.error.HTTPError:
                raise  # the server answered: asking again changes nothing
            except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
                if attempt == 4:
                    raise
                print(f"  the link dropped ({error}): trying again", flush=True)
                time.sleep(1.0 + attempt)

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
    parser.add_argument("--rooms", type=int, choices=(1, 2), default=1,
                        help="2: a second room behind a door, which the scan goes on into")
    parser.add_argument("--order", choices=("grow", "first", "together"), default="grow",
                        help="with two rooms: add the second while the first trains (grow), "
                             "scan the first only, or scan both before training starts")
    parser.add_argument("--depth", action="store_true",
                        help="send what the headset's depth sensor would measure with each moment's "
                             "photos, as the headset app does")
    parser.add_argument("--grow-at", type=float, default=0.33,
                        help="how far into the run to walk on, as a share of --steps")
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
    two = args.rooms == 2
    # The whole walk: with two rooms, on through the door and round the second.
    walk_ms = turn_ms + (WALK_MS + turn_ms if two else 0.0)
    moments = int(walk_ms // every_ms) if two else args.photos
    # What is scanned before training starts, and what is added while it goes on.
    first = moments if not two or args.order == "together" else args.photos
    scan_ms = walk_ms if first == moments else turn_ms
    grow = two and args.order == "grow"

    def path(start_ms: float, end_ms: float) -> list:
        rows = []
        for t in np.arange(start_ms, end_ms, 1000.0 / 90):
            position, quaternion = head_pose_two(t, turn_ms) if two else head_pose(t, turn_ms)
            rows.append([float(t), *position, *quaternion])
        return rows

    poses = path(-200.0, scan_ms + 200.0)
    history = PoseHistory(path(-200.0, walk_ms + 200.0))
    scan_id = f"scan-synthetic-{time.strftime('%H%M%S')}"

    def send(n: int) -> int:
        """Both cameras' photos of moment n. Returns the bytes sent."""
        t, size = n * every_ms, 0
        head = history.at(t - LATENCY_MS)
        for side, lens in lenses.items():
            jpeg = photo(lens, *lens.pose(*head), rooms=args.rooms)
            client.call(f"/scan/frame?id={scan_id}&side={side}&n={n}&t={t}{sizes}{given[side]}",
                        jpeg).read()
            size += len(jpeg)
        if args.depth:
            capture = depth_capture(*lenses["left"].pose(*head), rooms=args.rooms)
            client.call(f"/scan/depth?id={scan_id}&t={t}", capture).read()
            size += len(capture)
        return size

    started = time.time()
    sent = sum(send(n) for n in range(first))
    took = time.time() - started
    print(f"{scan_id}: sent {2 * first} photos, {sent / 1e6:.1f} MB in {took:.0f} s", flush=True)
    client.call(f"/scan/finish?id={scan_id}", json.dumps(
        {"poses": poses, "options": {"steps": args.steps, "topup": grow}}).encode()).read()

    def walk_on():
        """The rest of the walk, as the headset would send it while the scan trains: the
        photos of each second as they are taken, then that second of the head's path."""
        while client.json("/api/status").get("step", 0) < args.steps * args.grow_at:
            time.sleep(0.5)
        status = client.json("/api/status")
        print(f"  walking on at step {status['step']}: {moments - first} more moments", flush=True)
        n, at_ms, began, report = first, scan_ms + 200.0, time.time(), {}
        while at_ms < walk_ms + 200.0:
            while n < moments and n * every_ms < at_ms + 1000.0:
                send(n)
                n += 1
            report = client.json(f"/scan/path?id={scan_id}", json.dumps(
                {"poses": path(at_ms, at_ms + 1000.0)}).encode())
            if not report.get("open"):
                print(f"  no more photos are taken: {report.get('reason')}", flush=True)
                return
            at_ms += 1000.0
            time.sleep(max(0.0, (at_ms - scan_ms - 200.0) / 1000.0 - (time.time() - began)))
        print(f"  walked on: {report.get('added')} photos added, {report.get('dropped')} dropped, "
              f"{report.get('waiting')} waiting, in {time.time() - began:.0f} s", flush=True)

    walker = threading.Thread(target=walk_on, daemon=True)

    state = ""
    while True:
        status = client.json("/scan/status")
        if status.get("id") == scan_id and status["state"] != state:
            state = status["state"]
            print(f"  scan: {state} {status.get('message', '')}"
                  + (f" (first points: {status['points_from']})" if status.get("points_from") else ""), flush=True)
            if status.get("depth"):
                print(f"  the depth sensor beside the two cameras: {status['depth']}", flush=True)
        if state in ("training", "error"):
            break
        time.sleep(1)
    if state == "error":
        sys.exit(1)
    if grow:
        walker.start()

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
                if walker.is_alive():
                    ended = None  # done for now: the photos still to come take it up again
                elif status["state"] != "done" or (last and last["step"] >= status["step"]) \
                        or time.time() - ended > 60:
                    break
            else:
                ended = None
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
    final = status.get("final")
    if two and final:
        # Held-out PSNR room by room: the first circle, then the way through the door
        # and the second circle together.
        rooms = {"first room": [], "second room": []}
        for name, value in final.get("held_out", {}).items():
            number = int(name.rsplit(".", 1)[0].split("_")[1])
            rooms["first room" if number < args.photos else "second room"].append(value)
        parts = ", ".join(f"{room} {np.mean(values):.1f} dB over {len(values)} photos"
                          for room, values in rooms.items() if values)
        views = status.get("views", {})
        print(f"held out: {final['psnr']:.1f} dB over {final['views']} photos; {parts}")
        print(f"photos: {views.get('photos')} in the run, {views.get('added')} added while it trained, "
              f"{views.get('seeded')} Gaussians started for them"
              + (f" ({views.get('sensed')} photos by the depth sensor's distances)" if views.get("sensed") else "")
              + f"; {status['max_steps']} steps in all; measuring took {status.get('took', {}).get('measure', 0):.0f} s")


if __name__ == "__main__":
    main()
