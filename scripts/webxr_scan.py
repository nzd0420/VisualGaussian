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

    def __init__(self, calibration: dict, width: int, height: int, intrinsics: dict | None = None):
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
        t, r = calibration["translation"], calibration["rotation"]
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


def read_depth(scan_dir: Path) -> list:
    """Depth captures as (time, points [N, 3] in three.js room coordinates)."""
    path = scan_dir / "depth.bin"
    captures = []
    if path.exists():
        data = path.read_bytes()
        offset = 0
        while offset + 12 <= len(data):
            t, count = struct.unpack_from("<dI", data, offset)
            offset += 12
            points = np.frombuffer(data, np.float32, count * 3, offset).reshape(-1, 3)
            offset += count * 12
            captures.append((t, points.astype(np.float64)))
    return captures


def depth_points(captures: list, frames: list, lenses: dict, times: dict, images: Path,
                 voxel: float = 0.015, limit: int = 150000):
    """Starting points from the depth sensor, coloured by the photo taken at the same time.

    Each capture is projected into the left-camera photo nearest in time. Points that
    photo does not see stay grey. One point is kept per `voxel`-sized cell.
    """
    try:
        from PIL import Image
    except ImportError:
        Image = None
    left = [(times[name], name, cid, R, C) for name, cid, R, C in frames if name.startswith("left")]
    left = left or [(times[name], name, cid, R, C) for name, cid, R, C in frames]
    stamps = np.array([item[0] for item in left])
    xyz, rgb = [], []
    for t, points in captures:
        world = points @ FLIP.T  # three.js room -> COLMAP world
        colour = np.full(world.shape, 128, np.uint8)
        _, name, cid, R, C = left[int(np.argmin(np.abs(stamps - t)))]
        if Image is not None:
            lens = lenses[cid]
            cam = (world - C) @ R  # world -> camera
            z = np.where(cam[:, 2] > 0.1, cam[:, 2], np.nan)
            u = lens.fx * cam[:, 0] / z + lens.cx
            v = lens.fy * cam[:, 1] / z + lens.cy
            seen = (u >= 0) & (u < lens.width - 1) & (v >= 0) & (v < lens.height - 1)
            if seen.any():
                photo = np.asarray(Image.open(images / name).convert("RGB"))
                colour[seen] = photo[v[seen].astype(int), u[seen].astype(int)]
        xyz.append(world)
        rgb.append(colour)
    xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
    # Prefer coloured points when several fall in one cell.
    order = np.argsort((rgb == 128).all(axis=1), kind="stable")
    xyz, rgb = xyz[order], rgb[order]
    _, first = np.unique(np.floor(xyz / voxel).astype(np.int64), axis=0, return_index=True)
    if len(first) > limit:
        first = np.random.default_rng(0).choice(first, limit, replace=False)
    return xyz[first], rgb[first]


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


# How many points a scan without the depth sensor starts from.
FIRST_POINTS = 40000


def pair_points(frames: list, lenses: dict, images: Path, tried: int = 200000, far: float = 30.0,
                moments_most: int = 200):
    """Starting points from the headset's two cameras, in the colours of the photos.

    The two photos of a moment are taken 6 cm apart, and how far a thing is shows in
    how much it shifts between them (growth.pair_depths). Points of a grid over the
    left photo are put where they are measured to be, and those that cannot be
    measured (a bare wall) are left out: the Gaussians of the edges round a wall grow
    over it, as they do from the points of a photogrammetry, and a point put there by
    guess would only have to be trained away. What is too far off to say how far is
    put `far` metres off, the same as for a photo added later (the training server's
    `far_m`).

    About `tried` points are tried over all the moments, of which `moments_most` at
    most are looked at, evenly through the scan; a third of them are measured in a
    place with things in it, a fifth between bare walls. Returns positions and
    colours: none when the photos cannot be read here or no moment has both photos.
    """
    none = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    twins = {}
    for frame in frames:
        side, _, number = Path(frame[0]).stem.partition("_")
        twins.setdefault(number, {})[side] = frame
    moments = [pair for pair in twins.values() if "left" in pair and "right" in pair]
    if not moments:
        return none
    moments = [moments[int(i)] for i in np.linspace(0, len(moments) - 1, min(len(moments), moments_most))]
    across = int(np.clip(math.sqrt(tried / len(moments)), 8, 40))
    rng = np.random.default_rng(0)

    def matrix(lens):
        return np.array([[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]])

    def placed(R, C):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, C
        return pose

    xyz, rgb = [], []
    for pair in moments:
        (name, cid, R, C), (other_name, other_cid, other_R, other_C) = pair["left"], pair["right"]
        image, other = read_photo(images / name), read_photo(images / other_name)
        if image is None or other is None:
            continue
        tall, wide = image.shape[:2]
        cell = (wide - 24) / across, (tall - 24) / across
        columns, rows = np.meshgrid(12 + (np.arange(across) + 0.5) * cell[0],
                                    12 + (np.arange(across) + 0.5) * cell[1])
        columns = columns.ravel() + rng.uniform(-0.5, 0.5, across * across) * cell[0]
        rows = rows.ravel() + rng.uniform(-0.5, 0.5, across * across) * cell[1]
        K = matrix(lenses[cid])
        try:
            told = pair_depths(columns, rows, image, K, placed(R, C), other, matrix(lenses[other_cid]),
                               placed(other_R, other_C), 0.3, far, reach=6)
        except Exception:  # a scan is never lost to this: its points are put by guess
            traceback.print_exc()
            return none
        sure = borne_out(columns, rows, told, 8.0, 2.5 * max(cell))
        columns, rows, told = columns[sure], rows[sure], told[sure]
        rays = np.stack([(columns - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones(len(told))], axis=1)
        xyz.append((rays * told[:, None]) @ np.asarray(R).T + np.asarray(C))
        rgb.append(image[np.clip(np.rint(rows).astype(int), 0, tall - 1), np.clip(np.rint(columns).astype(int), 0, wide - 1)])
    if not xyz:
        return none
    return np.concatenate(xyz), np.concatenate(rgb).astype(np.uint8)


def build_workspace(scan_dir: Path, out: Path, calibration: dict, latency_ms: float,
                    window_ms: float = 200.0, copy_images: bool = True,
                    until_ms: float | None = None, later: tuple | None = None,
                    track: bool = False, pairs: bool = True) -> dict:
    """Pair every received frame with its camera pose and write the COLMAP workspace.
    With `until_ms`, only the frames taken before that moment: the scan as it was when
    it was finished, without the photos added after. `later` is (a moment, a latency):
    frames taken from that moment on are paired by that latency instead. `track` pairs
    every photo with the head's path, also one that came with its own head (head_of).

    The scan's first points, FIRST_POINTS of them, are where its two cameras measure
    things to be (pair_points), and where those are fewer the rest are anywhere along
    the view rays; without `pairs`, or with next to none measured, all of them are."""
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
                                     sent_intrinsics(record))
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

    captures = read_depth(scan_dir)
    measured, points = 0, []
    if sum(len(points) for _, points in captures) >= 3000:
        points, colours = depth_points(captures, frames, lenses, times, scan_dir / "frames")
        seeded = "depth sensor"
    if len(points) < 3000:
        points, colours = pair_points(frames if pairs else [], lenses, scan_dir / "frames")
        seeded = "the two cameras"
        rng = np.random.default_rng(0)
        if len(points) < 3000:
            points, colours, seeded = np.zeros((0, 3)), np.zeros((0, 3), np.uint8), "random"
        elif len(points) > FIRST_POINTS:
            keep = rng.choice(len(points), FIRST_POINTS, replace=False)
            points, colours = points[keep], colours[keep]
        measured = len(points)
        if measured < FIRST_POINTS:
            # The rest, or all of them: along the view rays, where the cameras were
            # looking. A run grows from the number it starts with, and later photos
            # are given Gaussians in proportion to it, so a scan between bare walls,
            # where little can be measured, starts with as many as any other.
            pick = rng.integers(0, len(frames), FIRST_POINTS - measured)
            centres = np.stack([frames[i][3] for i in pick])
            forward = np.stack([frames[i][2][:, 2] for i in pick])
            side_step = np.stack([frames[i][2][:, 0] for i in pick]) * rng.uniform(-0.6, 0.6, (len(pick), 1))
            up_step = np.stack([frames[i][2][:, 1] for i in pick]) * rng.uniform(-0.6, 0.6, (len(pick), 1))
            depth = rng.uniform(0.3, 3.0, (len(pick), 1))
            points = np.concatenate([points, centres + (forward + side_step + up_step) * depth])
            colours = np.concatenate([colours, rng.integers(90, 170, (len(pick), 3)).astype(np.uint8)])
    write_colmap(out / "sparse" / "0", lenses, frames, points, colours)

    cams = np.stack([frame[3] for frame in frames])
    summary = {
        "source": "WebXR scan", "frames": len(frames), "dropped": dropped,
        "latency_ms": latency_ms, "points": int(len(points)), "points_from": seeded,
        "points_measured": int(measured),
        "depth_captures": len(captures),
        "coloured_points": int((colours != 128).any(axis=1).sum()),
        "camera_extent_m": np.round(cams.max(0) - cams.min(0), 2).tolist(),
        # The scene is already in the AR session's coordinates: nothing to line up.
        "anchored": True,
        "world": "COLMAP; y down (gravity), metres; three.js world times diag(1, -1, -1)",
    }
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
                            sent_intrinsics(record))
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
                 patience_s: float = 15.0, track: bool = False):
        self.scan_id, self.scan_dir, self.out = scan_id, scan_dir, out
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
                                     sent_intrinsics(record))
        return self.lenses[side]

    def report(self) -> dict:
        return {"open": self.open, "added": self.added, "waiting": len(self.waiting),
                "dropped": self.dropped, "reason": self.reason}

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
            lens = self._lens(record)
            R, C = lens.pose(*head)
            name = f"{record['side']}_{record['n']:04d}.jpg"
            ready.append({"name": name, "fx": lens.fx, "fy": lens.fy, "cx": lens.cx, "cy": lens.cy,
                          "R": R.reshape(-1).tolist(), "C": C.tolist()})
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
        self.lock = threading.Lock()

    def report(self) -> dict:
        """The scan's status, with how the photos added since it was finished are doing."""
        topup = self.topup
        if topup is not None and self.status.get("id") == topup.scan_id:
            return {**self.status, "topup": topup.report()}
        return self.status

    def _dir(self, scan_id: str) -> Path:
        safe = "".join(c for c in scan_id if c.isalnum() or c in "_-")
        if not safe:
            raise ValueError("bad scan id")
        return CAPTURES / safe

    def add_frame(self, scan_id: str, side: str, n: int, t: float, width: int, height: int,
                  jpeg: bytes, intrinsics: dict | None = None, head: list | None = None):
        # Everything about the photo is checked before anything of it is written: one
        # that is refused leaves no file, so the same photo sent again, corrected, is
        # not taken for one that was already received.
        if side not in ("left", "right"):
            raise ValueError("bad side")
        record = {"side": side, "n": n, "t": t, "width": width, "height": height,
                  **(intrinsics or {})}
        if head is not None:
            # The head at this photo's moment, as the headset tracked it: px, py, pz,
            # qx, qy, qz, qw, as a pose of the path is written.
            if len(head) != 7 or not all(math.isfinite(value) for value in head):
                raise ValueError("bad head pose")
            record["head"] = head
        scan_dir = self._dir(scan_id)
        (scan_dir / "frames").mkdir(parents=True, exist_ok=True)
        path = scan_dir / "frames" / f"{side}_{n:04d}.jpg"
        with self.lock:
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
        """One depth capture: float32 x, y, z triples in three.js room coordinates."""
        scan_dir = self._dir(scan_id)
        scan_dir.mkdir(parents=True, exist_ok=True)
        count = len(data) // 12
        with self.lock:
            with open(scan_dir / "depth.bin", "ab") as f:
                f.write(struct.pack("<dI", t, count) + data[: count * 12])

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
        those that came with the head at their own moment (head_of); `"pairs": false`
        starts the scan from points put by guess, not measured (build_workspace)."""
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
                                      pairs=bool(options.get("pairs", True)))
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
            self._set(name, "training", frames=summary["frames"])
            if not walk:
                return
            topup = TopUp(name, scan_dir, out, self.calibration, later_latency, self.upstream,
                          track=track)
            self.topup = topup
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
            self._set(scan_id, "training", frames=summary["frames"])
        except Exception as error:
            traceback.print_exc()
            self._set(scan_id, "error", message=str(error)[:300])
