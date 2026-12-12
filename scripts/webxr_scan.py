"""Turn a scan made inside the WebXR viewer into a scene the training server can load.

The viewer sends passthrough camera frames while its AR session runs, then the headset's
pose history. Here each frame gets the camera pose it was taken from, the result is
written as a COLMAP workspace, copied to the GPU machine, and training is started.

Because the poses come from the same AR session that later displays the result, the
trained Gaussians are already in the viewer's coordinates: they appear where the real
things are, with nothing to line up.

Coordinates. WebXR and three.js: x right, y up, z towards the viewer. COLMAP world and
OpenCV cameras: x right, y down, z forward. The two differ by FLIP = diag(1, -1, -1),
for the world and for the camera axes alike.

The lens-to-head convention follows scripts/quest_to_colmap.py, which was checked against
real OpenQuestCapture recordings from the same headset.

Needs numpy only.
"""
from __future__ import annotations

import bisect
import http.client
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from growth import borne_out, pair_depths  # noqa: E402  (numpy only, as this is)

CAPTURES = ROOT / "captures"
SCENES = ROOT / "scenes"  # with no GPU machine: the local training server's --scenes-dir
REFINE = ROOT / "refine"  # COLMAP's own files for the scans whose cameras it puts right (refine.py)


def settings() -> dict:
    """Where the GPU machine is: scripts/local.env, overridden by the environment.

    GPU_HOST is its SSH alias, GPU_DIR the project folder on it (see local.env.example).
    ACCESS_TOKEN, when set, is what every request to the viewer's server must carry.
    """
    values = {"GPU_HOST": "", "GPU_DIR": "live-splat", "ACCESS_TOKEN": ""}
    path = Path(__file__).with_name("local.env")
    if path.exists():
        for line in path.read_text().splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and not key.startswith("#"):
                values[key.strip()] = value.strip().strip('"')
    for key in values:
        values[key] = os.environ.get(key) or values[key]
    return values


FLIP = np.diag([1.0, -1.0, -1.0])  # three.js <-> COLMAP, world and camera axes
TO_UNITY = np.diag([1.0, 1.0, -1.0])  # three.js <-> Unity (left-handed, z forward)
FLIP_Y = np.diag([1.0, -1.0, 1.0])  # Unity <-> COLMAP


def quat_to_matrix(q) -> np.ndarray:
    """(x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> COLMAP quaternion (w, x, y, z)."""
    m = R
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def slerp(q0, q1, a: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


class Lens:
    """One passthrough camera: intrinsics for a given image size, and its pose in the head."""

    def __init__(self, calibration: dict, width: int, height: int, intrinsics: dict | None = None,
                 pose: dict | None = None):
        self.width, self.height = width, height
        if intrinsics:
            # The headset app asks the camera itself for the intrinsics of its pictures.
            self.fx, self.fy = intrinsics["fx"], intrinsics["fy"]
            self.cx, self.cy = intrinsics["cx"], intrinsics["cy"]
        else:
            # The browser's image is the centre of the calibrated sensor image, cropped to
            # the requested aspect (a 4:3 stream from a square sensor on the Quest 3), then
            # scaled.
            sensor_w, sensor_h = calibration["width"], calibration["height"]
            scale = max(width / sensor_w, height / sensor_h)
            crop_x = (sensor_w - width / scale) / 2
            crop_y = (sensor_h - height / scale) / 2
            self.fx, self.fy = calibration["fx"] * scale, calibration["fy"] * scale
            self.cx = (calibration["cx"] - crop_x) * scale
            self.cy = (calibration["cy"] - crop_y) * scale
        # Where the camera sits in the head differs a little from headset to headset. The
        # app reads its own headset's numbers (Android's lens pose) and sends them with
        # each photo; without them, those of the headset the project was made with.
        self.pose_from = "headset" if pose else "calibration file"
        t, r = (pose["lens_t"], pose["lens_r"]) if pose else (calibration["translation"], calibration["rotation"])
        # Reuses the lens-pose conversion in quest_to_colmap.py, adapted from
        # quest-3d-reconstruction under MIT. See THIRD_PARTY_NOTICES.md.
        self.t_head = np.array([t[0], t[1], -t[2]])
        self.R_head = quat_to_matrix((-r[0], -r[1], r[2], r[3])).T @ np.diag([1.0, -1.0, -1.0])

    def pose(self, R_head_three: np.ndarray, p_head_three: np.ndarray):
        """Camera-to-world rotation and centre in the COLMAP world, from a WebXR head pose."""
        R_u = TO_UNITY @ R_head_three @ TO_UNITY
        p_u = TO_UNITY @ p_head_three
        R_cam, p_cam = R_u @ self.R_head, p_u + R_u @ self.t_head
        return FLIP_Y @ R_cam @ FLIP_Y, FLIP_Y @ p_cam


def sent_intrinsics(record: dict) -> dict | None:
    """The intrinsics that came with a photo, if its sender gave any."""
    if all(key in record for key in ("fx", "fy", "cx", "cy")):
        return {key: record[key] for key in ("fx", "fy", "cx", "cy")}
    return None


def sent_pose(record: dict) -> dict | None:
    """Where the camera sits in the head, if the photo's sender said: Android's lens
    pose, a translation in metres and a rotation (x, y, z, w)."""
    if "lens_t" in record and "lens_r" in record:
        return {"lens_t": record["lens_t"], "lens_r": record["lens_r"]}
    return None


def checked_pose(translation, rotation) -> dict:
    """A lens pose as it was sent, or a ValueError: three and four finite numbers, a
    camera within 20 cm of the middle of the head, a rotation of length one."""
    t, r = [float(value) for value in translation], [float(value) for value in rotation]
    if len(t) != 3 or len(r) != 4 or not all(math.isfinite(value) for value in t + r):
        raise ValueError("bad lens pose")
    if math.sqrt(sum(value * value for value in t)) > 0.2 or abs(math.sqrt(sum(value * value for value in r)) - 1) > 0.01:
        raise ValueError("bad lens pose")
    return {"lens_t": t, "lens_r": r}


class PoseHistory:
    """Head poses [t_ms, px, py, pz, qx, qy, qz, qw], interpolated to any time. More can
    be added as the head goes on."""

    def __init__(self, rows=()):
        self.t, self.p, self.q = [], [], []
        self.extend(rows)

    def extend(self, rows):
        rows = sorted(([float(value) for value in row[:8]] for row in rows), key=lambda row: row[0])
        if rows and self.t and rows[0][0] <= self.t[-1]:
            # Not after what is there (a piece sent twice, or late): sort it all again.
            rows = sorted([[t, *p, *q] for t, p, q in zip(self.t, self.p, self.q)] + rows,
                          key=lambda row: row[0])
            self.t, self.p, self.q = [], [], []
        for row in rows:
            self.t.append(row[0])
            self.p.append(np.array(row[1:4]))
            self.q.append(np.array(row[4:8]))

    @property
    def last(self) -> float:
        """The time of the newest pose; minus infinity with none."""
        return self.t[-1] if self.t else float("-inf")

    def at(self, t_ms: float, window_ms: float = 80.0):
        i = bisect.bisect_left(self.t, t_ms)
        if i == 0 or i == len(self.t):
            return None
        t0, t1 = self.t[i - 1], self.t[i]
        if t_ms - t0 > window_ms or t1 - t_ms > window_ms:
            return None
        a = (t_ms - t0) / (t1 - t0)
        return quat_to_matrix(slerp(self.q[i - 1], self.q[i], a)), (1 - a) * self.p[i - 1] + a * self.p[i]


def head_of(record: dict, history: PoseHistory, t_ms: float, window_ms: float, track: bool = False):
    """The head when a photo was taken: rotation and position. A photo that came with
    the head as the headset tracked it at the photo's own moment (app 1.8 on) has that.
    Any other, or every one when `track` is set, is paired with the head's path at
    `t_ms`: frame-by-frame predictions, interpolated."""
    given = record.get("head")
    if given and not track:
        return quat_to_matrix(np.array(given[3:7], dtype=float)), np.array(given[:3], dtype=float)
    return history.at(t_ms, window_ms)


def read_poses(scan_dir: Path) -> list:
    """A scan's head path: what came when it was finished, and the pieces sent after
    that, while photos were still being added (TopUp)."""
    rows = json.loads((scan_dir / "poses.json").read_text())
    more = scan_dir / "poses_more.jsonl"
    if more.exists():
        for line in more.read_text().splitlines():
            if line:
                rows.extend(json.loads(line))
    return rows


def write_colmap(out: Path, lenses: dict, frames: list, points: np.ndarray, colours: np.ndarray):
    """frames: (name, camera id, R camera-to-world, centre). Binary COLMAP model."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(lenses)))
        for cid, lens in lenses.items():
            f.write(struct.pack("<iiQQ", cid, 1, lens.width, lens.height))  # 1 = PINHOLE
            f.write(struct.pack("<4d", lens.fx, lens.fy, lens.cx, lens.cy))
    with open(out / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(frames)))
        for iid, (name, cid, R, C) in enumerate(frames, start=1):
            R_wc = R.T
            f.write(struct.pack("<i4d3di", iid, *matrix_to_qvec(R_wc), *(-R_wc @ C), cid))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))
    with open(out / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for pid, (p, c) in enumerate(zip(points, colours), start=1):
            f.write(struct.pack("<Q3d3Bd", pid, *p, *c, 0.0))
            f.write(struct.pack("<Q", 0))


# The headset's depth sensor lights the room itself and measures a bare wall as well as
# anything, but only so far. Its distances are taken up to this many metres, and what the
# two cameras measure between them past it. (Not measured on a headset yet: the summary
# of a scan that brings depth says how the two agree, nearer and farther: depth_check.)
DEPTH_REACH_M = 4.0
DEPTH_NEAR_MS = 300.0  # a capture belongs to a photo taken within this of it
TWIN_MS = 5.0  # the two cameras' photos of one moment are had this near each other (0.3 to 2.6 ms on a headset)


def depth_world(points) -> np.ndarray:
    """A depth capture as the headset sends it, float32 x, y, z in the room and in WebXR's
    axes, in the COLMAP world; points that are not numbers left out."""
    points = np.asarray(points, np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    return points * np.array([1.0, -1.0, -1.0], np.float32)


def read_depth(scan_dir: Path, until_ms: float | None = None) -> list:
    """What the depth sensor measured during a scan, a capture with each photo moment:
    (the moment, points [N, 3] in the COLMAP world, in metres), in order. With
    `until_ms`, only captures from before that moment. A capture sent twice is read
    once, and one cut short by a lost connection is left out."""
    path = scan_dir / "depth.bin"
    captures = {}
    if path.exists():
        data = path.read_bytes()
        offset = 0
        while offset + 12 <= len(data):
            t, count = struct.unpack_from("<dI", data, offset)
            offset += 12
            if offset + count * 12 > len(data):
                break
            if t not in captures and (until_ms is None or t < until_ms):
                captures[t] = depth_world(np.frombuffer(data, np.float32, count * 3, offset))
            offset += count * 12
    return sorted(captures.items())


def capture_near(captures: list, t: float, within_ms: float = DEPTH_NEAR_MS):
    """The points of the capture taken nearest the moment `t`, or None with none near."""
    if not captures:
        return None
    at = bisect.bisect_left(captures, (t,))
    near = [captures[i] for i in (at - 1, at) if 0 <= i < len(captures)]
    moment, points = min(near, key=lambda capture: abs(capture[0] - t))
    return points if abs(moment - t) <= within_ms else None


def depth_in_photo(points: np.ndarray, lens, R: np.ndarray, C: np.ndarray, reach: float):
    """Where a capture's points are in a photo and how far off, for those the photo sees
    and that are no farther than `reach`: columns, rows, and distances along the
    camera's axis, and which of the points they are."""
    cam = (np.asarray(points, np.float64) - C) @ R  # world -> camera
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = lens.fx * cam[:, 0] / z + lens.cx
        v = lens.fy * cam[:, 1] / z + lens.cy
    seen = (z > 0.1) & (z <= reach) & (u >= 0) & (u <= lens.width - 1) & (v >= 0) & (v <= lens.height - 1)
    return u[seen], v[seen], z[seen], np.flatnonzero(seen)


def sensor_points(captures: list, frames: list, lenses: dict, times: dict, images: Path,
                  reach: float = DEPTH_REACH_M, voxel: float = 0.03):
    """Starting points from the depth sensor, in the colours of the photos.

    Each capture is looked for in the left photo taken with it: a point that photo
    sees, no farther than `reach` from its camera, is kept, in the photo's colour
    there (grey where the photo cannot be read here). Then one point for each cell
    `voxel` across, so that a wall looked at for a minute has no more than one looked
    at for a second. Returns positions and colours.
    """
    none = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    left = [(times[name], name, cid, R, C) for name, cid, R, C in frames if name.startswith("left")]
    if not left or not captures:
        return none
    xyz, rgb = [], []
    for t, name, cid, R, C in left:
        points = capture_near(captures, t)
        if points is None:
            continue
        u, v, _, which = depth_in_photo(points, lenses[cid], R, C, reach)
        if not len(which):
            continue
        photo = read_photo(images / name)
        colour = np.full((len(which), 3), 128, np.uint8)
        if photo is not None:
            tall, wide = photo.shape[:2]
            colour = photo[np.clip(np.rint(v * tall / lenses[cid].height).astype(int), 0, tall - 1),
                           np.clip(np.rint(u * wide / lenses[cid].width).astype(int), 0, wide - 1)]
        xyz.append(points[which].astype(np.float64))
        rgb.append(colour.astype(np.uint8))
    if not xyz:
        return none
    xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
    _, first = np.unique(np.floor(xyz / voxel).astype(np.int64), axis=0, return_index=True)
    return xyz[first], rgb[first]


def depth_check(captures: list, frames: list, lenses: dict, times: dict, images: Path,
                moments_most: int = 24, tried: int = 400) -> dict:
    """How the depth sensor and the two cameras agree, where both measure a thing: the
    one check there is on either, short of a tape measure.

    For some moments of the scan, the capture's points are found in the left photo and
    the two cameras measure the same places (growth.pair_depths). Says, for points
    the sensor puts nearer than 2 m, 2 to 4 m and 4 to 8 m off: how many were
    compared, the median of the cameras' distance over the sensor's, and the share
    that agree within 15%. Sensor points the wrong way up or in the wrong axes agree
    nowhere; a sensor that is good near and poor far shows where it stops being good.
    """
    twins = {}
    for frame in frames:
        side, _, number = Path(frame[0]).stem.partition("_")
        twins.setdefault(number, {})[side] = frame
    moments = [pair for pair in twins.values() if "left" in pair and "right" in pair
               and capture_near(captures, times[pair["left"][0]]) is not None]
    if not moments:
        return {}
    moments = [moments[int(i)] for i in np.linspace(0, len(moments) - 1, min(len(moments), moments_most))]
    rng = np.random.default_rng(0)

    def matrix(lens, wide, tall):
        return np.array([[lens.fx * wide / lens.width, 0.0, lens.cx * wide / lens.width],
                         [0.0, lens.fy * tall / lens.height, lens.cy * tall / lens.height], [0.0, 0.0, 1.0]])

    def placed(R, C):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, C
        return pose

    sensed, measured = [], []
    for pair in moments:
        (name, cid, R, C), (other_name, other_cid, other_R, other_C) = pair["left"], pair["right"]
        image, other = read_photo(images / name), read_photo(images / other_name)
        if image is None or other is None:
            return {}
        u, v, z, _ = depth_in_photo(capture_near(captures, times[name]), lenses[cid], R, C, 8.0)
        if len(z) > tried:
            pick = rng.choice(len(z), tried, replace=False)
            u, v, z = u[pick], v[pick], z[pick]
        if not len(z):
            continue
        tall, wide = image.shape[:2]
        u, v = u * wide / lenses[cid].width, v * tall / lenses[cid].height
        inside = (u >= 12) & (u <= wide - 13) & (v >= 12) & (v <= tall - 13)
        u, v, z = u[inside], v[inside], z[inside]
        try:
            told = pair_depths(u, v, image, matrix(lenses[cid], wide, tall), placed(R, C), other,
                               matrix(lenses[other_cid], *other.shape[1::-1]), placed(other_R, other_C),
                               0.3, 30.0, reach=6)
        except Exception:
            traceback.print_exc()
            return {}
        sure = np.isfinite(told)
        sensed.append(z[sure])
        measured.append(told[sure])
    if not sensed:
        return {}
    sensed, measured = np.concatenate(sensed), np.concatenate(measured)
    report = {}
    for name, low, high in (("under 2 m", 0.0, 2.0), ("2 to 4 m", 2.0, 4.0), ("4 to 8 m", 4.0, 8.0)):
        band = (sensed > low) & (sensed <= high)
        if band.sum() >= 5:
            ratio = measured[band] / sensed[band]
            report[name] = {"points": int(band.sum()), "cameras_over_sensor": round(float(np.median(ratio)), 3),
                            "within_15pc": round(float((np.abs(ratio - 1.0) <= 0.15).mean()), 3)}
    return report


def read_photo(path: Path):
    """A photo as [h, w, 3] in 0..255, red first, or None where nothing here can read one."""
    try:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return None if image is None else image[:, :, ::-1]
    except ImportError:
        pass
    try:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
    except (ImportError, OSError):
        return None


# How many points a scan starts from.
FIRST_POINTS = 40000


def build_workspace(scan_dir: Path, out: Path, calibration: dict, latency_ms: float,
                    window_ms: float = 200.0, copy_images: bool = True,
                    until_ms: float | None = None, later: tuple | None = None,
                    track: bool = False, depth: bool = True) -> dict:
    """Pair every received frame with its camera pose and write the COLMAP workspace.
    With `until_ms`, only the frames taken before that moment: the scan as it was when
    it was finished, without the photos added after. `later` is (a moment, a latency):
    frames taken from that moment on are paired by that latency instead. `track` pairs
    every photo with the head's path, also one that came with its own head (head_of).

    The scan's first points, FIRST_POINTS of them: where the depth sensor measured the
    room to be (sensor_points), if the scan brought depth and `depth` is left on, and
    for the rest, or for all of them on a scan with no depth, anywhere along the view
    rays. (Starting them where the two cameras measure things to be was tried, on a
    hallway, a hall and a walk outdoors replayed, and made the held-out photos no
    better: -0.33, -0.04 and +0.03 dB, with a replay's own scatter at 0.1.)"""
    history = PoseHistory(read_poses(scan_dir))
    records = [json.loads(line) for line in (scan_dir / "frames.jsonl").read_text().splitlines() if line]
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    lenses, ids, frames, times, dropped = {}, {}, [], {}, 0
    for record in sorted(records, key=lambda r: (r["t"], r["side"])):
        side = record["side"]
        if side not in ids:
            ids[side] = len(ids) + 1
            lenses[ids[side]] = Lens(calibration[side], record["width"], record["height"],
                                     sent_intrinsics(record), sent_pose(record))
        if until_ms is not None and record["t"] - latency_ms >= until_ms:
            continue
        own = later[1] if later is not None and record["t"] - latency_ms >= later[0] else latency_ms
        head = head_of(record, history, record["t"] - own, window_ms, track)
        if head is None:
            dropped += 1
            continue
        R, C = lenses[ids[side]].pose(*head)
        name = f"{side}_{record['n']:04d}.jpg"
        if copy_images:
            shutil.copyfile(scan_dir / "frames" / name, out / "images" / name)
        frames.append((name, ids[side], R, C))
        times[name] = record["t"]
    if len(frames) < 8:
        raise ValueError(f"only {len(frames)} usable frames ({dropped} had no head pose)")

    # The first points: where the depth sensor measured the room to be, as far as it
    # reaches, on a scan that brought depth.
    images = scan_dir / "frames"
    captures = read_depth(scan_dir, None if until_ms is None else until_ms + latency_ms) if depth else []
    points, colours = sensor_points(captures, frames, lenses, times, images)
    if len(points) < 3000:
        points, colours = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    seeded = "depth sensor" if len(points) else "random"
    rng = np.random.default_rng(0)
    if len(points) > FIRST_POINTS:
        keep = rng.choice(len(points), FIRST_POINTS, replace=False)
        points, colours = points[keep], colours[keep]
    sensed = len(points)
    if len(points) < FIRST_POINTS:
        # The rest, or all of them: along the view rays, where the cameras were
        # looking. A run grows from the number it starts with, and later photos are
        # given Gaussians in proportion to it, so a scan between bare walls, where
        # little can be measured, starts with as many as any other.
        pick = rng.integers(0, len(frames), FIRST_POINTS - len(points))
        centres = np.stack([frames[i][3] for i in pick])
        forward = np.stack([frames[i][2][:, 2] for i in pick])
        side_step = np.stack([frames[i][2][:, 0] for i in pick]) * rng.uniform(-0.6, 0.6, (len(pick), 1))
        up_step = np.stack([frames[i][2][:, 1] for i in pick]) * rng.uniform(-0.6, 0.6, (len(pick), 1))
        along = rng.uniform(0.3, 3.0, (len(pick), 1))
        points = np.concatenate([points, centres + (forward + side_step + up_step) * along])
        colours = np.concatenate([colours, rng.integers(90, 170, (len(pick), 3)).astype(np.uint8)])
    write_colmap(out / "sparse" / "0", lenses, frames, points, colours)

    cams = np.stack([frame[3] for frame in frames])
    summary = {
        "source": "WebXR scan", "frames": len(frames), "dropped": dropped,
        "latency_ms": latency_ms, "points": int(len(points)), "points_from": seeded,
        "lens_pose": next(iter(lenses.values())).pose_from if lenses else "",
        "points_sensed": int(sensed),
        "depth_captures": len(captures),
        "coloured_points": int((colours != 128).any(axis=1).sum()),
        "camera_extent_m": np.round(cams.max(0) - cams.min(0), 2).tolist(),
        # The scene is already in the AR session's coordinates: nothing to line up.
        "anchored": True,
        "world": "COLMAP; y down (gravity), metres; three.js world times diag(1, -1, -1)",
    }
    if captures:
        # How the sensor and the two cameras agree where both measure a thing.
        summary["depth_check"] = depth_check(captures, frames, lenses, times, images)
    (out / "quest_capture.json").write_text(json.dumps(summary, indent=2))
    return summary


def photo_poses(scan_dir: Path, calibration: dict, latency_ms: float, side: str = "left",
                window_ms: float = 200.0, track: bool = False) -> dict:
    """Where each photo of one camera was taken, in three.js room coordinates.

    The same poses that training uses, for a viewer that wants to stand where a photo
    was taken and compare it with the reconstruction. Also the camera's field of view.
    """
    history = PoseHistory(read_poses(scan_dir))
    records = [json.loads(line) for line in (scan_dir / "frames.jsonl").read_text().splitlines() if line]
    lens, photos = None, []
    for record in sorted(records, key=lambda r: r["t"]):
        if record["side"] != side:
            continue
        lens = lens or Lens(calibration[side], record["width"], record["height"],
                            sent_intrinsics(record), sent_pose(record))
        head = head_of(record, history, record["t"] - latency_ms, window_ms, track)
        if head is None:
            continue
        R, C = lens.pose(*head)  # COLMAP world, OpenCV camera
        w, x, y, z = matrix_to_qvec(FLIP @ R @ FLIP)  # three.js world, three.js camera
        photos.append({"name": f"{side}_{record['n']:04d}.jpg", "t": record["t"],
                       "p": (FLIP @ C).tolist(), "q": [x, y, z, w]})
    if lens is None:
        return {"photos": [], "fov": 0.0}
    fov = float(np.degrees(2 * np.arctan(lens.height / 2 / lens.fy)))
    return {"photos": photos, "fov": fov}


def lens_in_head(calibration: dict, width: int, height: int, side: str = "left") -> dict:
    """Where one camera sits on the head, in three.js axes, and its vertical field of view
    for an image of this size: a headset page can draw the scene as that camera sees it."""
    lens = Lens(calibration[side], width, height)
    R, C = lens.pose(np.eye(3), np.zeros(3))  # with the head at the origin, looking ahead
    w, x, y, z = matrix_to_qvec(FLIP @ R @ FLIP)
    fov = float(np.degrees(2 * np.arctan(height / 2 / lens.fy)))
    return {"p": (FLIP @ C).tolist(), "q": [x, y, z, w], "fov": fov, "aspect": width / height}


def first_points(summary: dict) -> dict:
    """For a scan's status: what its first points were put by, and, on a scan that
    brought depth, how the sensor and the two cameras agree (depth_check)."""
    said = {"points_from": summary.get("points_from", ""), "lens_pose": summary.get("lens_pose", "")}
    if summary.get("depth_check"):
        said["depth"] = summary["depth_check"]
    return said


class TopUp:
    """Photos taken after a scan was finished, while it trains: each is given its pose
    and handed to the training server, which adds it to the run in progress.

    The wearer has walked on, into a room the scan did not cover. The headset goes on
    taking photos by itself and sends them as before, and now also sends the head's
    path in pieces, a second or so at a time: a photo's pose is worked out as soon as
    the path reaches the moment it was taken, in the same way and by the same lenses as
    the scan's own photos. So the new photos are in the scan's coordinates, and what is
    built from them joins on to what is there.

    The photo files are put in the scene's more/ folder, where the training server
    reads them. Everything is also kept with the scan (frames/, frames.jsonl,
    poses_more.jsonl), so that build_workspace can later make one workspace of all of
    it, to train from the start for comparison.
    """

    def __init__(self, scan_id: str, scan_dir: Path, out: Path, calibration: dict,
                 latency_ms: float, upstream: tuple, window_ms: float = 200.0,
                 patience_s: float = 15.0, track: bool = False, depth: bool = True):
        self.scan_id, self.scan_dir, self.out = scan_id, scan_dir, out
        # What the depth sensor measured, capture by capture, the scan's own and those
        # that come with the photos added: a photo is passed on with the distances of
        # the capture taken with it. None: depth is not used for this run.
        self.captures = read_depth(scan_dir) if depth else None
        self.sensed = 0  # photos passed on with distances from the sensor
        self.track = track  # pair every photo with the path, also one that brings its head
        self.calibration, self.latency_ms, self.window_ms = calibration, latency_ms, window_ms
        self.upstream, self.patience_s = upstream, patience_s
        records = [json.loads(line) for line in (scan_dir / "frames.jsonl").read_text().splitlines() if line]
        self.lenses = {}  # by side: the lens the scan's own photos were given
        for record in sorted(records, key=lambda r: (r["t"], r["side"])):
            self._lens(record)
        self.history = PoseHistory(read_poses(scan_dir))
        self.waiting: list = []  # (record, when it came) for photos the path has not reached
        self.added = self.dropped = 0
        self.open, self.reason = True, ""
        self.lock = threading.Lock()
        (out / "more").mkdir(parents=True, exist_ok=True)

    def _lens(self, record: dict) -> Lens:
        side = record["side"]
        if side not in self.lenses:
            self.lenses[side] = Lens(self.calibration[side], record["width"], record["height"],
                                     sent_intrinsics(record), sent_pose(record))
        return self.lenses[side]

    def report(self) -> dict:
        return {"open": self.open, "added": self.added, "waiting": len(self.waiting),
                "dropped": self.dropped, "reason": self.reason, "with_depth": self.sensed}

    def depth(self, t: float, points: np.ndarray):
        """A depth capture that came with a photo added while the scan trains."""
        with self.lock:
            if self.captures is not None and not any(t == moment for moment, _ in self.captures[-8:]):
                bisect.insort(self.captures, (t, points), key=lambda capture: capture[0])

    def _depth_due(self, record: dict, came: float, now: float) -> bool:
        """Whether to hold a photo back a moment for its depth capture, which is sent
        beside it and can arrive after it: only on a scan that brings depth, while no
        capture near the photo or after it has come, and not for long."""
        if not self.captures or now - came > 2.0:
            return False
        return record["t"] > self.captures[-1][0] + DEPTH_NEAR_MS

    def photo(self, record: dict):
        with self.lock:
            self.waiting.append((record, time.time()))

    def path(self, rows: list) -> dict:
        """A piece of the head's path. Photos it reaches are posed and passed on."""
        with self.lock:
            if rows:
                self.history.extend(rows)
                with open(self.scan_dir / "poses_more.jsonl", "a") as f:
                    f.write(json.dumps(rows) + "\n")
            ready = self._ready()
            if ready and self.open:
                self._pass_on(ready)
            return self.report()

    def _ready(self) -> list:
        """Photos whose moment the path now covers, as views for the training server.
        One the path has a gap at is dropped, as is one that has waited too long."""
        ready, still = [], []
        now = time.time()
        for record, came in self.waiting:
            t = record["t"] - self.latency_ms
            if t > self.history.last and (self.track or not record.get("head")):
                if now - came > self.patience_s:
                    self.dropped += 1
                else:
                    still.append((record, came))
                continue
            head = head_of(record, self.history, t, self.window_ms, self.track)
            if head is None:
                self.dropped += 1
                continue
            if self._depth_due(record, came, now):
                still.append((record, came))
                continue
            lens = self._lens(record)
            R, C = lens.pose(*head)
            name = f"{record['side']}_{record['n']:04d}.jpg"
            view = {"name": name, "fx": lens.fx, "fy": lens.fy, "cx": lens.cx, "cy": lens.cy,
                    "R": R.reshape(-1).tolist(), "C": C.tolist()}
            points = capture_near(self.captures, record["t"]) if self.captures else None
            if points is not None:
                # How far off things are in this photo, where the depth sensor reached:
                # columns, rows and distances, three numbers to a point.
                u, v, z, _ = depth_in_photo(points, lens, R, C, DEPTH_REACH_M)
                if len(z) >= 8:
                    view["depth"] = np.round(np.stack([u, v, z], axis=1), 3).ravel().tolist()
                    self.sensed += 1
            ready.append(view)
        self.waiting = still
        return ready

    def _pass_on(self, views: list):
        for view in views:
            shutil.copyfile(self.scan_dir / "frames" / view["name"], self.out / "more" / view["name"])
        try:
            connection = http.client.HTTPConnection(*self.upstream, timeout=30)
            connection.request("POST", "/api/views",
                               body=json.dumps({"scene": self.scan_id, "views": views}))
            reply = json.loads(connection.getresponse().read())
            connection.close()
        except (OSError, ValueError) as error:
            reply = {"ok": False, "error": f"training server unreachable: {error}"}
        self.added += int(reply.get("added", 0))
        self.dropped += len(views) - int(reply.get("added", 0))
        if not reply.get("ok"):
            self.open, self.reason = False, str(reply.get("error", "refused"))[:200]
        elif reply.get("full"):
            self.open, self.reason = False, "the run holds all the photos it can"


class Refining:
    """A scan's cameras being put right from its pictures, by COLMAP, while the photos
    come in and while the scan trains (refine.py). Features and matches are found as the
    photos arrive, which is most of the work; once the scan is training, the cameras are
    worked out and given to the training server (POST /api/poses), and again each time
    a walk has added a fifth more moments, and once more when it has stopped. Nothing
    waits for it: the training has the headset's poses until then, and keeps them if
    this comes to nothing. The run is given COLMAP's cameras as they are, laid on the
    headset's as one piece, and takes from them how each camera sits against those
    taken about it; where the whole of them is, it keeps as it has it."""

    def __init__(self, scan_dir: Path, calibration: dict, latency_ms: float, upstream: tuple,
                 until: float | None = None):
        self.scan_dir, self.calibration, self.latency_ms, self.upstream = scan_dir, calibration, latency_ms, upstream
        self.scene = ""     # the scene trained from this scan, once it is training
        self.until = until  # only the photos taken before this moment: a walk gone through again
        self.topup = None   # what gives the photos added to the scan their poses, to be told of their moments
        self.alive = True
        self.solved = 0    # the moments the last correction was worked out from
        self.placed: dict = {}  # the cameras of the last working out, which the next starts from: photo -> (R, C)
        self.retimed = None  # the latency that puts the photos at the moments they were taken, once known (_retime)
        self.watch = False  # worked out and reported, and the run given nothing: to tell what the working out costs a run
        self.report: dict = {"state": "finding features"}
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.alive = False

    def _loop(self):
        import refine
        work, failures = None, 0
        seen, since, last = 0, time.time(), 0.0  # the moments in hand, when the last came, how long the last working out took
        while self.alive and failures < 4:
            try:
                # Where the headset put each photo: at the moment it came with, or, once
                # those are known to be out (_retime), at the moment it was taken.
                photos, lenses = refine.scan_photos(
                    self.scan_dir, self.calibration, self.latency_ms if self.retimed is None else self.retimed,
                    self.until, track=self.retimed is not None)
                if "left" in lenses and "right" in lenses and photos:
                    if work is None:
                        work = refine.Refine(REFINE / self.scan_dir.name, self.scan_dir / "frames",
                                             lenses, refine.seat_of(lenses))
                    moments = work.prepare(photos)
                    if moments != seen:
                        seen, since = moments, time.time()
                    topup = self.topup
                    if topup is not None and self.retimed is not None and not topup.track:
                        topup.track, topup.latency_ms = True, self.retimed  # one made since the moments were put right
                    scene = self.scene
                    # Worked out when there is a fifth more of the scan than last time,
                    # and once more for what came after that, when no more has come for
                    # a while: the end of a walk is not left as the headset had it.
                    grown = moments >= max(self.solved + 8, int(self.solved * 1.2))
                    quiet = moments > self.solved and time.time() - since > max(20.0, 0.5 * last)
                    if scene and moments >= 8 and (grown or quiet):
                        began = time.time()
                        result = work.solve(photos, self.placed)
                        self.solved, last = moments, time.time() - began
                        if result is None:
                            self.report = {"state": "too little of the scan could be placed", "moments": moments}
                        elif self.alive and self.scene == scene:
                            # The run is given them all, as COLMAP has them, and puts
                            # those it has not settled itself among those it has
                            # (live_server: _repose).
                            sent = {"ok": False, "error": "only watched"} if self.watch else \
                                self._send(scene, result["whole"], result.get("seat"))
                            if sent.get("ok") or self.watch:
                                self.placed.update(result["whole"])
                            # And what the cameras say of the photos' moments: if those
                            # are out, the photos still to come are placed at the
                            # moments they are taken.
                            moment = refine.moment_offset(self.scan_dir, lenses, photos, result["whole"])
                            used = moment is not None and not self.watch and self._retime(moment)
                            self.report = {"state": "given to the training" if sent.get("ok") else str(sent.get("error", "not taken"))[:120],
                                           "moments": moments,
                                           **{key: result[key] for key in ("photos", "placed", "scale", "moved_mm", "turned_deg",
                                                                           "apart_mm", "seat_deg", "took")
                                              if key in result}}
                            if moment is not None:
                                self.report["moment"] = {**moment, "used": used}
                            print(f"[scan {scene}] cameras from the pictures: {self.report}", flush=True)
                failures = 0
            except Exception as error:
                failures += 1
                traceback.print_exc()
                self.report = {"state": "failed", "error": str(error)[:200]}
            time.sleep(2.0)

    def _retime(self, moment: dict) -> bool:
        """The photos are given their poses at the moments the pictures say they were
        taken, when those are surely not the moments they came with: by 8 ms or more,
        known to 2 ms, from 60 photos. (On the headset this was written with, the app's
        moments are right to a millisecond, and nothing is changed: the app takes a
        photo to be from 16 ms before its timestamp, which was measured on that headset
        and need not hold on another.) Such photos take their poses from the head's
        path at the corrected moment, not the head that came with them, which was asked
        for at the wrong one: those still to come, as they come; the scan's own are put
        right by the pictures' cameras themselves. Returns whether that is being done."""
        if moment["photos"] < 60 or moment["sure_to_ms"] > 2.0 or abs(moment["later_ms"]) < 8.0:
            return self.retimed is not None  # as it was: once put right, the moments stay so
        self.retimed = self.latency_ms - moment["later_ms"]
        topup = self.topup
        if topup is not None:
            topup.track, topup.latency_ms = True, self.retimed
        return True

    def _send(self, scene: str, poses: dict, seat) -> dict:
        body = json.dumps({"scene": scene, "seat": seat,
                           "poses": [[name, R.reshape(-1).tolist(), C.tolist()] for name, (R, C) in poses.items()]})
        connection = http.client.HTTPConnection(*self.upstream, timeout=60)
        connection.request("POST", "/api/poses", body=body)
        reply = json.loads(connection.getresponse().read())
        connection.close()
        return reply


class Scans:
    """Receives scans from the viewer and turns each into a training run."""

    def __init__(self, upstream_host: str, upstream_port: int, ssh_host: str, remote_dir: str,
                 latency_ms: float = 15.0, steps: int = 7000):
        self.upstream = (upstream_host, upstream_port)
        self.ssh_host, self.remote_dir = ssh_host, remote_dir
        # A photo is taken about this long before its timestamp, measured with
        # scripts/calibrate_scan.py on a 139-photo walking scan: held-out PSNR was flat
        # from 0 to 30 ms (18.9, 18.8 dB) and fell beyond (17.8 at 60, 16.9 at 120).
        self.latency_ms, self.steps = latency_ms, steps
        self.calibration = json.loads((Path(__file__).with_name("quest_cameras.json")).read_text())
        self.status = {"state": "idle"}
        self.topup: TopUp | None = None  # for the scan that is training, if it takes more photos
        self.numbers = ("", {})  # a scan's name, and the numbers its photos are kept under (_numbers)
        self.refining: Refining | None = None  # the scan in hand, its cameras being put right (Refining)
        self.lock = threading.Lock()

    def report(self) -> dict:
        """The scan's status, with how the photos added since it was finished are doing
        and what has come of putting its cameras right from its pictures."""
        said = self.status
        topup = self.topup
        if topup is not None and self.status.get("id") == topup.scan_id:
            said = {**said, "topup": topup.report()}
        refining = self.refining
        if refining is not None and refining.scene and refining.scene == self.status.get("id"):
            said = {**said, "cameras": refining.report}
        return said

    def _refine(self, scan_dir: Path, latency_ms: float, wanted: bool = True,
                until: float | None = None) -> Refining | None:
        """Start putting a scan's cameras right, in place of whatever scan that was
        being done for. Only where the training server is on this computer, and where
        COLMAP is to be found: without it a scan trains on the headset's poses as before."""
        if self.refining is not None:
            self.refining.stop()
            self.refining = None
        import refine
        if wanted and not self.ssh_host and refine.colmap():
            # What COLMAP kept of the scans before goes: a walk's is a gigabyte, and
            # nothing is done with it once its scan is not the one in hand.
            if REFINE.is_dir():
                for old in REFINE.iterdir():
                    if old.name != scan_dir.name:
                        shutil.rmtree(old, ignore_errors=True)
            self.refining = Refining(scan_dir, self.calibration, latency_ms, self.upstream, until)
        return self.refining

    def _dir(self, scan_id: str) -> Path:
        safe = "".join(c for c in scan_id if c.isalnum() or c in "_-")
        if not safe:
            raise ValueError("bad scan id")
        return CAPTURES / safe

    def _numbers(self, scan_dir: Path) -> dict:
        """The numbers a scan's photos are kept under, and each one's moment: for each
        camera, {number: time}. Read from frames.jsonl when another scan is asked about."""
        lines = scan_dir / "frames.jsonl"
        if self.numbers[0] != scan_dir.name or not lines.exists():
            found = {"left": {}, "right": {}}
            if lines.exists():
                for line in lines.read_text().splitlines():
                    if line:
                        record = json.loads(line)
                        found[record["side"]][record["n"]] = record["t"]
            self.numbers = (scan_dir.name, found)
        return self.numbers[1]

    def _number(self, scan_dir: Path, side: str, n: int, t: float):
        """The number a photo sent as `n` is kept under, or None for one that has come
        already (the same camera, the same moment).

        Everything after this takes left_0012.jpg and right_0012.jpg for the two photos
        of one moment: they are held out together, share a pose's correction, and one is
        measured against the other for how far off things are. A sender that counts each
        camera's photos by itself keeps that true only until one camera has a photo the
        other has not: on a walk of 25 minutes with app 2.1 that happened 159 moments
        in, and every left photo from there on came under the number of the right photo
        of the moment before, a second earlier. So the number is the sender's only if it
        says the truth: a photo taken within TWIN_MS of one of the other camera goes
        under that one's number, and a photo whose number is already another moment's
        gets a number of its own.
        """
        numbers = self._numbers(scan_dir)
        mine, other = numbers[side], numbers["right" if side == "left" else "left"]
        if any(abs(when - t) < 0.0005 for when in mine.values()):
            return None
        twin = min(((abs(when - t), number) for number, when in other.items() if abs(when - t) <= TWIN_MS),
                   default=None)
        if twin is not None and twin[1] not in mine:
            return twin[1]
        if twin is None and n not in mine and n not in other:
            return n
        return max([n, *mine, *other]) + 1

    def add_frame(self, scan_id: str, side: str, n: int, t: float, width: int, height: int,
                  jpeg: bytes, intrinsics: dict | None = None, head: list | None = None,
                  lens: dict | None = None, noted: dict | None = None):
        # Everything about the photo is checked before anything of it is written: one
        # that is refused leaves no file, so the same photo sent again, corrected, is
        # not taken for one that was already received.
        if side not in ("left", "right"):
            raise ValueError("bad side")
        record = {"side": side, "n": n, "t": t, "width": width, "height": height,
                  **(intrinsics or {}), **(lens or {}), **(noted or {})}
        if head is not None:
            # The head at this photo's moment, as the headset tracked it: px, py, pz,
            # qx, qy, qz, qw, as a pose of the path is written.
            if len(head) != 7 or not all(math.isfinite(value) for value in head):
                raise ValueError("bad head pose")
            record["head"] = head
        scan_dir = self._dir(scan_id)
        (scan_dir / "frames").mkdir(parents=True, exist_ok=True)
        with self.lock:
            # The number it is kept under says which moment it is of (_number), so it is
            # the sender's only when that is true of it.
            kept = self._number(scan_dir, side, n, t)
            if kept is None:
                raise ValueError(f"photo {side}_{n:04d}.jpg was already received")
            if kept != n:
                record["n"], record["sent_as"] = kept, n
            path = scan_dir / "frames" / f"{side}_{kept:04d}.jpg"
            # The picture and its line in frames.jsonl are written as one: a picture
            # without a line would be a photo nothing knows of and none can replace.
            if path.exists():
                raise ValueError(f"photo {path.name} was already received")
            try:
                path.write_bytes(jpeg)
                with open(scan_dir / "frames.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError:
                path.unlink(missing_ok=True)
                raise
            self._numbers(scan_dir)[side][kept] = t
            # Its features are looked for while the rest of the scan is still coming.
            if self.refining is None or self.refining.scan_dir != scan_dir:
                self._refine(scan_dir, self.latency_ms)
            topup = self.topup
            if topup is not None and topup.scan_id == scan_dir.name:
                # A photo for the scan that is training: it waits for its piece of the path.
                topup.photo(record)
                return
            received = self.status.get("frames", 0) + 1 if self.status.get("id") == scan_id else 1
            self.status = {"id": scan_id, "state": "receiving", "frames": received}

    def add_path(self, scan_id: str, poses: list) -> dict:
        """A piece of the head's path, sent while the scan trains and photos are added."""
        topup = self.topup
        if topup is None or topup.scan_id != self._dir(scan_id).name:
            return {"open": False, "added": 0, "waiting": 0, "dropped": 0,
                    "reason": "this scan takes no more photos"}
        return topup.path(poses)

    def add_depth(self, scan_id: str, t: float, data: bytes):
        """One capture of the headset's depth sensor, taken with the photos of the
        moment `t`: float32 x, y, z triples, points in the room in WebXR's axes. Kept
        with the scan (depth.bin: the moment, how many points, the points), and given
        to the run in progress when the scan is training and takes more photos."""
        if not math.isfinite(t) or len(data) % 12 or not data:
            raise ValueError("bad depth capture")
        scan_dir = self._dir(scan_id)
        scan_dir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            with open(scan_dir / "depth.bin", "ab") as f:
                f.write(struct.pack("<dI", t, len(data) // 12) + data)
            topup = self.topup
        if topup is not None and topup.scan_id == scan_dir.name:
            topup.depth(t, depth_world(np.frombuffer(data, np.float32)))

    def finish(self, scan_id: str, poses: list, options: dict):
        scan_dir = self._dir(scan_id)
        (scan_dir / "poses.json").write_text(json.dumps(poses))
        (scan_dir / "options.json").write_text(json.dumps(options))
        threading.Thread(target=self._process, args=(scan_dir.name, options), daemon=True).start()

    def again(self, scan_id: str, options: dict):
        """Train a scan again from what was kept of it, the photos added while it
        trained included: all of them from the start, as a scan of that many photos
        would be (the scene `<id>-all`); or, with `"walk": true`, as it happened, the
        scan first and each later photo at the moment it was taken (`<id>-walk`).

        A walk can then be gone through again as often as wanted without anyone
        walking it, and what it comes to set beside what the same photos give when
        nothing is added along the way. `"train"` holds options for the training server
        that are passed on as they are; `"speed"` plays a walk faster than it was;
        `"later_latency_ms"` pairs the photos added with the head's path by another
        latency than the scan's own; `"track"` pairs every photo with the path, also
        those that came with the head at their own moment (head_of); `"depth": false`
        leaves what the scan's depth sensor measured out of it altogether, the first
        points and the photos added alike (build_workspace, TopUp)."""
        scan_dir = self._dir(scan_id)
        if not (scan_dir / "frames.jsonl").exists() or not (scan_dir / "poses.json").exists():
            raise ValueError(f"nothing is kept of a scan {scan_dir.name}")
        if self.ssh_host:
            raise ValueError("only where the training server reads this computer's files")
        threading.Thread(target=self._again, args=(scan_dir.name, options), daemon=True).start()

    def _again(self, scan_id: str, options: dict):
        walk = bool(options.get("walk"))
        name = f"{scan_id}-{'walk' if walk else 'all'}"
        try:
            self.topup = None
            scan_dir, out = CAPTURES / scan_id, SCENES / name
            latency = float(options.get("latency_ms", self.latency_ms))
            self._set(name, "building")
            # The scan was finished where the path it was sent with ends.
            finished = PoseHistory(json.loads((scan_dir / "poses.json").read_text())).last
            until = finished if walk else None
            later_latency = float(options.get("later_latency_ms", latency))
            track = bool(options.get("track"))
            summary = build_workspace(scan_dir, out, self.calibration, latency, until_ms=until,
                                      later=(finished, later_latency), track=track,
                                      depth=bool(options.get("depth", True)))
            start = {"scene": name, "max_steps": int(options.get("steps", self.steps)), "record": False}
            if "cap" in options:
                start["cap"] = max(10_000, min(int(options["cap"]), 1_000_000))
            if walk:
                start["grow"] = True
            start.update(options.get("train") or {})
            connection = http.client.HTTPConnection(*self.upstream, timeout=60)
            connection.request("POST", "/api/start", body=json.dumps(start))
            reply = json.loads(connection.getresponse().read())
            connection.close()
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "the training server refused the scene"))
            self._set(name, "training", frames=summary["frames"], **first_points(summary))
            # Its cameras put right from its pictures as on the day (`"refine": false`
            # leaves that out): from the photos the run has, and no others.
            refining = self._refine(scan_dir, latency, bool(options.get("refine", True)), until)
            if refining is not None:
                refining.watch = options.get("refine") == "watch"
                refining.scene = name
            if not walk:
                return
            topup = TopUp(name, scan_dir, out, self.calibration, later_latency, self.upstream,
                          track=track, depth=bool(options.get("depth", True)))
            self.topup = topup
            if refining is not None:
                refining.topup = topup
            records = [json.loads(line) for line in (scan_dir / "frames.jsonl").read_text().splitlines() if line]
            later = sorted((r for r in records if r["t"] - latency >= until), key=lambda r: (r["t"], r["side"]))
            speed = max(float(options.get("speed", 1.0)), 0.01)
            began, told = time.time(), time.time()
            for record in later:
                due = began + (record["t"] - until) / 1000.0 / speed
                while time.time() < due and self.topup is topup:
                    time.sleep(min(0.2, max(due - time.time(), 0.0)))
                    if time.time() - told >= 1.0:  # as the headset sends its path: every second
                        told = time.time()
                        topup.path([])
                if self.topup is not topup or not topup.open:
                    break
                topup.photo(record)
                if refining is not None:
                    refining.until = record["t"] - latency + 0.5
            if self.topup is topup:
                topup.path([])
            print(f"[scan {name}] walked again: {topup.report()}", flush=True)
        except Exception as error:
            traceback.print_exc()
            self._set(name, "error", message=str(error)[:300])

    def _set(self, scan_id, state, **extra):
        self.status = {"id": scan_id, "state": state, **extra}
        print(f"[scan {scan_id}] {state} {extra}", flush=True)

    def _process(self, scan_id: str, options: dict):
        try:
            # With no GPU machine the training server runs here and reads scenes/ itself.
            local = not self.ssh_host
            self.topup = None
            scan_dir = CAPTURES / scan_id
            out = SCENES / scan_id if local else CAPTURES / f"{scan_id}_colmap"
            self._set(scan_id, "building")
            summary = build_workspace(scan_dir, out, self.calibration,
                                      float(options.get("latency_ms", self.latency_ms)))
            if not local:
                self._set(scan_id, "uploading", frames=summary["frames"])
                remote = f"{self.remote_dir}/scenes/{scan_id}"
                subprocess.run(["ssh", "-o", "BatchMode=yes", self.ssh_host, f"mkdir -p {remote}"],
                               check=True, timeout=60)
                subprocess.run(["rsync", "-az", "--delete", f"{out}/", f"{self.ssh_host}:{remote}/"],
                               check=True, timeout=900)
            self._set(scan_id, "starting", frames=summary["frames"])
            start = {"scene": scan_id, "max_steps": int(options.get("steps", self.steps)),
                     "record": bool(options.get("record", False))}
            if "cap" in options:  # the most Gaussians: the headset app's settings give it
                start["cap"] = max(10_000, min(int(options["cap"]), 1_000_000))
            # More photos while it trains: only when the training server reads this
            # computer's own files, which is where the photos are put for it.
            grow = bool(options.get("topup")) and local
            if grow:
                start["grow"] = True
            body = json.dumps(start)
            connection = http.client.HTTPConnection(*self.upstream, timeout=60)
            connection.request("POST", "/api/start", body=body)
            reply = json.loads(connection.getresponse().read())
            connection.close()
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "the training server refused the scene"))
            if grow:
                self.topup = TopUp(scan_id, scan_dir, out, self.calibration,
                                   float(options.get("latency_ms", self.latency_ms)), self.upstream)
            self._set(scan_id, "training", frames=summary["frames"], **first_points(summary))
            # The features and matches of its photos have been found while they came:
            # now that there is a run to give them to, its cameras are worked out.
            refining = self.refining
            if refining is not None and refining.scan_dir == scan_dir and local:
                refining.latency_ms = float(options.get("latency_ms", self.latency_ms))
                refining.topup = self.topup
                refining.scene = scan_id
        except Exception as error:
            traceback.print_exc()
            self._set(scan_id, "error", message=str(error)[:300])
