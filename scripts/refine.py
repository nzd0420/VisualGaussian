#!/usr/bin/env python3
"""A scan's cameras put right from its pictures, by COLMAP, while the scan trains.

A headset says where each photo was taken, to a third of a degree and half a centimetre
or so, and its two cameras sit a little otherwise than its calibration says. The
pictures know better. This takes the headset's poses as a start and lets COLMAP correct
them: features in every photo, matches between photos taken near each other (which the
poses say, so nothing is searched for), points triangulated from the poses as given,
then a bundle adjustment in which the two cameras are one rig: each moment has one pose,
and how the right camera sits beside the left is one more unknown for the whole scan.

Nothing here waits for anything. Features and matches are found as the photos come in;
what is left when the scan is finished is the triangulation and the adjustment, a few
seconds for a scan of a hundred moments. The training starts on the headset's poses as
before and is given the corrected ones when they are ready (live_server: /api/poses).

What a run takes from this is not COLMAP's cameras as they stand. Laid on the headset's
as one piece, they are centimetres from them over a walk of some minutes: the headset's
idea of where it is shifts as it is walked about, and COLMAP's shape of a long walk is
its own, and other again each time the walk is worked out with more photos. And a run
that learns a correction for each moment has, for the cameras it has trained on a
while, something better than any pose from outside: where its own scene shows the photo
best. So the run keeps the cameras it has settled, and takes from COLMAP how each of the
others sits against those taken about it (live_server: _repose; growth.among): the
cameras that are new, and those held out to measure with. Tried the other way four
times over, every camera taking COLMAP's pose however laid on the headset's, the scene
of a walk of 1501 photos came out no sharper for it (27.6 to 27.8 dB with each held-out
photo first lined up; 27.7 with COLMAP working beside the run and giving it nothing),
while the held-out photos measured 0.2 to 0.7 dB better from where they were said to be.
The scene is left where the headset has it: that is where it is drawn, and where the
photos still to come are placed.

Measured on a Quest 3's scans, given to the trainer again at four times their pace
(December 2026, COLMAP 4.2.1 without a GPU, on 16 of 32 processors). A scan of 242
photos: 63 s of COLMAP in all, each camera 5 mm and 0.3 degrees from where the headset
had it among its neighbours (medians), the right camera 0.08 degrees from its
calibration; held-out photos, from where they are said to be taken, 26.4 dB against
23.7, and 30.4 either way with each first lined up to the scene. The same scan with the
headset's poses made a degree and 2 cm worse at random: 23.9 against 21.3, and 29.5
against 27.3. A walk of 1501 photos: 25.4 against 24.8, and 27.9 against 28.1. So on
this headset it puts the cameras right and leaves the scene as sharp as the run's own
learning made it; on one that tracks worse the scene is the better for it.

COLMAP is looked for in DARKROOM_COLMAP, then beside Darkroom Backend's own tools
(%LOCALAPPDATA%/Darkroom/tools/colmap), then on the PATH. Without it nothing is
corrected and everything else goes on as it did.

    python scripts/refine.py captures/scan-004006          # once, and say what it did
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TWIN_MS = 5.0       # the two cameras' photos of one moment are had this near each other
NEAR = 16           # photos near a photo that it is matched with
BESIDE = 5          # and those taken just before and after it
FEW = 0.6           # a correction that places fewer of the photos than this is not used
# A camera is left where the headset put it when the pictures say it is turned more than
# this from there, or this much further off than the cameras taken just before and after
# it are (a headset drifts over a walk, and all of them by as much: that is no error of
# one camera's), or this far off at all. The first two are four times what is usual in
# the scan, where that is more.
FAR_DEG, FAR_M, LOST_M = 3.0, 0.06, 1.0
# The photos "taken about" one (Drift): those of the left camera within this many seconds
# of it, and never fewer than this many.
ABOUT, ABOUT_S = 12, 0.0


def colmap() -> str:
    """Where COLMAP is, or nothing."""
    named = os.environ.get("DARKROOM_COLMAP", "")
    if named and Path(named).is_file():
        return named
    home = Path(os.environ.get("DARKROOM_HOME") or Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Darkroom")
    for place in (home / "tools" / "colmap" / "bin" / "colmap.exe", home / "tools" / "colmap" / "bin" / "colmap"):
        if place.is_file():
            return str(place)
    return shutil.which("colmap") or ""


def aside(process) -> list:
    """Keep a process to the upper half of the computer's processors, and say which. The
    training has the rest to itself: its own work between steps, taking photos in and
    measuring distances in them, is what a run waits on. (On a processor with fast and
    slow cores the slow ones are numbered last, and are the ones COLMAP gets.)"""
    count = os.cpu_count() or 1
    if count < 4:
        return []
    cpus = list(range(count // 2, min(count, 64)))
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.windll.kernel32
            kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
            kernel.SetProcessAffinityMask.restype = wintypes.BOOL
            if not kernel.SetProcessAffinityMask(int(process._handle), sum(1 << cpu for cpu in cpus)):
                return []
        elif hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(process.pid, cpus)
        else:
            return []
    except (OSError, AttributeError, ValueError):
        return []  # as it was: on every processor
    return cpus


def qvec(R: np.ndarray) -> np.ndarray:
    """A rotation as COLMAP writes one: w, x, y, z."""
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


def rotation(q) -> np.ndarray:
    """And back: w, x, y, z to a matrix."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def small_turn(R: np.ndarray) -> np.ndarray:
    """A small rotation as an axis times an angle, in radians."""
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0


def turn_of(w: np.ndarray) -> np.ndarray:
    """The rotation that an axis times an angle is."""
    angle_ = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if angle_ < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(angle_) / angle_ * K + (1.0 - np.cos(angle_)) / angle_ ** 2 * K @ K


class Drift:
    """What the pictures' cameras and the headset's have between them that is common to
    the photos taken at about one time: a turn, a shift and a little of size.

    Over a walk the two part company. A headset's own idea of where it is shifts as it
    is walked about, by centimetres over minutes, and COLMAP's whole shape of a long
    walk is its own, a little larger here and smaller there. On a walk of 25 minutes
    the two, laid one on the other as well as may be, were 2 to 3 cm apart at the median
    and 4 to 5 for the worst tenth (December 2026). Neither is to be had as the truth. With this much taken out of
    what the pictures say (local), what is left is what they say of one photo against
    those taken about it: the headset's error of that one pose, and of the moment it
    was for. That is what a scan's report gives as how far the headset was out.

    About a moment it is the average, over the photos taken nearest it in time, of the
    turn from the headset's camera to the pictures', with the size and the shift that put
    the headset's camera positions on the pictures'.
    """

    def __init__(self, photos: list, poses: dict, most: int = ABOUT, within_s: float = ABOUT_S):
        # By the left camera's photos: the right camera's have in them, besides, how
        # that camera sits in the head, which is no drift and is seen to elsewhere.
        rows = sorted(((t, R, C, *poses[name]) for name, side, R, C, t in photos
                       if name in poses and side == "left"), key=lambda row: row[0])
        self.most, self.within_ms = most, within_s * 1000.0
        self.t = np.array([row[0] for row in rows])
        self.turn = np.array([small_turn(row[3] @ row[1].T) for row in rows]).reshape(-1, 3)
        self.given = np.array([row[2] for row in rows]).reshape(-1, 3)
        self.found = np.array([row[4] for row in rows]).reshape(-1, 3)

    def about(self, t: float):
        """The turn, the size and the two middles (the headset's, the pictures') about a
        moment, or None with too few photos to say."""
        if len(self.t) < 4:
            return None
        order = np.argsort(np.abs(self.t - t))
        near = order[:max(self.most, int((np.abs(self.t - t) <= self.within_ms).sum()))]
        turn = turn_of(self.turn[near].mean(axis=0))
        middle, found = self.given[near].mean(axis=0), self.found[near].mean(axis=0)
        spread = self.given[near] - middle
        size = 1.0
        if (spread ** 2).sum() > len(near) * 0.03 ** 2:  # photos from one spot say nothing of size
            size = float((((self.found[near] - found) @ turn) * spread).sum() / (spread ** 2).sum())
            size = min(max(size, 0.95), 1.05)
        return turn, size, middle, found

    def at(self, t: float, R: np.ndarray, C: np.ndarray):
        """Where the pictures would have a camera that the headset put at R, C at t."""
        about = self.about(t)
        if about is None:
            return R, C
        turn, size, middle, found = about
        return turn @ R, size * turn @ (C - middle) + found

    def back(self, t: float, R: np.ndarray, C: np.ndarray):
        """And the other way: a camera the pictures put at R, C, as it is among the
        headset's."""
        about = self.about(t)
        if about is None:
            return R, C
        turn, size, middle, found = about
        return turn.T @ R, turn.T @ (C - found) / size + middle


def local(photos: list, poses: dict, most: int = ABOUT, within_s: float = ABOUT_S) -> dict:
    """The pictures' cameras ({name: (R, C)}) with what they have in common with those
    taken about them taken out (Drift): each as it is among the headset's own."""
    drift = Drift(photos, poses, most, within_s)
    return {name: drift.back(t, *poses[name]) for name, _, _, _, t in photos if name in poses}


def similarity(source: np.ndarray, target: np.ndarray):
    """Scale, rotation and shift that put source points on target ones, least squares."""
    ms, mt = source.mean(0), target.mean(0)
    a, b = source - ms, target - mt
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = float((S * np.diag(D)).sum() / max((a ** 2).sum(), 1e-18))
    return scale, R, mt - scale * R @ ms


def moments_of(photos: list) -> list:
    """The photos that are two of one moment: (left, right) for each, by their times.
    `photos` are (name, side, R, C, t); a photo without its twin is in none."""
    lefts = sorted((p for p in photos if p[1] == "left"), key=lambda p: p[4])
    rights = sorted((p for p in photos if p[1] == "right"), key=lambda p: p[4])
    times = np.array([p[4] for p in rights])
    found, used = [], set()
    for left in lefts:
        if not len(times):
            break
        k = int(np.abs(times - left[4]).argmin())
        if k not in used and abs(times[k] - left[4]) <= TWIN_MS:
            found.append((left, rights[k]))
            used.add(k)
    return found


class Refine:
    """One scan's correction, kept up as its photos come in.

    `work` is a folder of its own. `lenses` are the two cameras, {"left": lens, "right":
    lens}, each with width, height, fx, fy, cx, cy; `seat` is how the right camera sits
    beside the left as calibrated: a rotation and a translation taking a point in the
    left camera's coordinates to the right camera's.
    """

    def __init__(self, work: Path, images: Path, lenses: dict, seat: tuple, program: str = ""):
        self.work, self.images, self.lenses, self.seat = Path(work), Path(images), lenses, seat
        self.program = program or colmap()
        self.kept: dict = {}      # a moment's left photo -> the name its two pictures have for COLMAP
        self.cameras: dict = {}   # "left", "right" -> the camera COLMAP has for that side's pictures
        self.matched: set = set() # pairs of COLMAP names that have been matched
        self.took: dict = {}
        if self.work.exists():
            shutil.rmtree(self.work)
        for side in ("left", "right"):
            (self.work / "images" / side).mkdir(parents=True)
        (self.work / "rig.json").write_text(json.dumps([{"cameras": [
            {"image_prefix": "left/", "ref_sensor": True},
            {"image_prefix": "right/", "cam_from_rig_rotation": [float(v) for v in qvec(seat[0])],
             "cam_from_rig_translation": [float(v) for v in seat[1]]}]}]))

    def _run(self, step: str, *args):
        began = time.time()
        # Behind the training: COLMAP takes every core it is given, and a run that is
        # waiting on the processor for its photos and its measuring trains more slowly
        # (a walk of 1501 photos at 23 steps a second where it had 28). So it runs at a
        # lower priority, and on half the processors (aside).
        quietly = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)
                   | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)}
        if os.name != "nt" and hasattr(os, "nice"):
            quietly = {"preexec_fn": lambda: os.nice(10)}
        process = subprocess.Popen([self.program, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, errors="replace",
                                   env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, **quietly)
        aside(process)
        said = "".join(process.communicate())
        self.took[step] = self.took.get(step, 0.0) + time.time() - began
        if process.returncode != 0:
            tail = " | ".join(said.strip().splitlines()[-3:])
            raise RuntimeError(f"colmap {args[0]} failed: {tail[-400:]}")

    def prepare(self, photos: list) -> int:
        """Features of the photos not seen before, and matches between each and those
        near it. Returns how many moments are in hand. Safe to call again and again as
        photos arrive: what was done is not done twice."""
        moments = moments_of(photos)
        new = [pair for pair in moments if pair[0][0] not in self.kept]
        names = {}  # the new moments' names, kept once their features are found
        for left, right in new:
            name = names[left[0]] = f"{len(self.kept) + len(names):05d}.jpg"
            for side, photo in (("left", left), ("right", right)):
                # Under the name COLMAP is to know it by: the same file where the disk
                # allows that, a copy where it does not.
                target = self.work / "images" / side / name
                if target.exists():
                    continue  # from a try that failed further on
                try:
                    os.link(self.images / photo[0], target)
                except OSError:
                    shutil.copyfile(self.images / photo[0], target)
        database = self.work / "database.db"
        for side in ("left", "right") if new else ():
            # Each camera's new pictures, as that one camera's: with its own numbers the
            # first time, which COLMAP is not to guess, and as the camera it has made
            # for them after that (asked again, it would make another every time).
            listed = self.work / f"new_{side}.txt"
            listed.write_text("".join(f"{side}/{names[left[0]]}\n" for left, _ in new))
            lens = self.lenses[side]
            camera = (["--ImageReader.existing_camera_id", self.cameras[side]] if side in self.cameras else
                      ["--ImageReader.single_camera", 1, "--ImageReader.camera_model", "PINHOLE",
                       "--ImageReader.camera_params", f"{lens.fx},{lens.fy},{lens.cx},{lens.cy}"])
            self._run("features", "feature_extractor", "--database_path", database,
                      "--image_path", self.work / "images", "--image_list_path", listed,
                      *camera, "--FeatureExtraction.use_gpu", 0)
            if side not in self.cameras:
                db = sqlite3.connect(database)
                self.cameras[side], = db.execute(
                    "SELECT camera_id FROM images WHERE name = ?", (f"{side}/{names[new[0][0][0]]}",)).fetchone()
                db.close()
        # Only now are they in hand: after a failure above, the same photos are new again
        # the next time, and COLMAP passes over the pictures it has features for.
        self.kept.update(names)
        # Each picture with those the headset says were taken near it and looking the
        # same way, and with those taken just before and after.
        order = [(f"{side}/{self.kept[left[0]]}", photo) for left, right in moments
                 for side, photo in (("left", left), ("right", right))]
        if len(order) < 4:
            return len(moments)
        centres = np.stack([photo[3] for _, photo in order])
        forward = np.stack([photo[2][:, 2] for _, photo in order])
        pairs = set()  # those not matched yet: the new photos' and, after a failure, the last try's
        for i, (name, _) in enumerate(order):
            apart = np.linalg.norm(centres - centres[i], axis=1)
            facing = np.degrees(np.arccos(np.clip(forward @ forward[i], -1, 1)))
            near = [j for j in np.argsort(apart) if j != i and facing[j] < 60.0][:NEAR]
            for j in [*near, *range(max(0, i - BESIDE), min(len(order), i + BESIDE + 1))]:
                pair = (min(name, order[j][0]), max(name, order[j][0]))
                if j != i and pair not in self.matched:
                    pairs.add(pair)
        if pairs:
            (self.work / "pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
            self._run("matching", "matches_importer", "--database_path", database,
                      "--match_list_path", self.work / "pairs.txt", "--match_type", "pairs",
                      "--FeatureMatching.use_gpu", 0)
            self.matched |= pairs
        return len(moments)

    def solve(self, photos: list, held: dict | None = None) -> dict | None:
        """The cameras as the pictures put them, for the photos given (prepare has been
        called with them), in the coordinates the photos' own poses are in, or None
        when too little of the scan could be placed. "whole" is {name: (R, C)} as
        COLMAP has them, laid on the headset's as one piece, which is what a run is
        given; "poses" the same with what each has in common with those taken about it
        taken out (local): each camera as it is among the headset's own, which says how
        far out the headset had that one photo.

        `held` are the cameras an earlier answer gave, {name: (R, C)}: what the working
        out starts from, where there are any.
        """
        moments = [pair for pair in moments_of(photos) if pair[0][0] in self.kept]
        if len(moments) < 8:
            return None
        held = held or {}
        # On a copy of what has been found so far. The two cameras are made one rig in
        # the copy alone: COLMAP's rig_configurator does that once for a database, and
        # falls over when asked again after photos have been added to it.
        database = self.work / "solving.db"
        shutil.copyfile(self.work / "database.db", database)
        db = sqlite3.connect(database)
        ids = {name.replace("\\", "/"): (iid, cid) for iid, name, cid in db.execute("SELECT image_id, name, camera_id FROM images")}
        db.close()
        start, rigged, solved, text = (self.work / name for name in ("start", "start_rig", "solved", "solved_txt"))
        for folder in (start, rigged, solved, text):
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir()
        cameras = {}
        with open(start / "images.txt", "w") as f:
            for left, right in moments:
                for side, (name, _, R, C, t) in (("left", left), ("right", right)):
                    stored = f"{side}/{self.kept[left[0]]}"
                    if stored not in ids:
                        continue
                    # To start from: where it was put the last time, or where the headset put it.
                    R, C = held.get(name, (R, C))
                    iid, cid = ids[stored]
                    cameras[cid] = self.lenses[side]
                    f.write(f"{iid} {' '.join(repr(float(v)) for v in qvec(R.T))} "
                            f"{' '.join(repr(float(v)) for v in -R.T @ C)} {cid} {stored}\n\n")
        with open(start / "cameras.txt", "w") as f:
            for cid, lens in cameras.items():
                f.write(f"{cid} PINHOLE {lens.width} {lens.height} {lens.fx} {lens.fy} {lens.cx} {lens.cy}\n")
        (start / "points3D.txt").write_text("")
        self._run("rig", "rig_configurator", "--database_path", database, "--rig_config_path", self.work / "rig.json",
                  "--input_path", start, "--output_path", rigged)
        self._run("triangulation", "point_triangulator", "--database_path", database,
                  "--image_path", self.work / "images", "--input_path", rigged, "--output_path", solved,
                  "--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_extra_params", 0,
                  "--Mapper.ba_refine_sensor_from_rig", 0, "--Mapper.fix_existing_frames", 1)
        self._run("adjustment", "bundle_adjuster", "--input_path", solved, "--output_path", solved,
                  "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_extra_params", 0,
                  "--BundleAdjustment.refine_sensor_from_rig", 1)

        def read():
            """COLMAP's answer as it stands in `solved`, laid on the headset's cameras."""
            self._run("reading", "model_converter", "--input_path", solved, "--output_path", text, "--output_type", "TXT")
            found, seen = {}, {}
            lines = [line for line in (text / "images.txt").read_text().splitlines() if not line.startswith("#")]
            for head, points in zip(lines[::2], lines[1::2]):
                parts = head.split()
                R_wc, t = rotation([float(v) for v in parts[1:5]]), np.array([float(v) for v in parts[5:8]])
                stored = parts[9].replace("\\", "/")
                found[stored] = (R_wc.T, -R_wc.T @ t)
                seen[stored] = len(points.split()) // 3 - points.count(" -1")
            seat = None
            for line in (text / "rigs.txt").read_text().splitlines():
                if not line.startswith("#") and len(line.split()) >= 13:
                    seat = [float(v) for v in line.split()[-7:]]
            # Back on the headset's coordinates, which are the room's: the adjustment is
            # free to put its whole answer anywhere and at any size.
            given, placed, names = [], [], []
            for left, right in moments:
                for side, photo in (("left", left), ("right", right)):
                    stored = f"{side}/{self.kept[left[0]]}"
                    if stored in found and seen.get(stored, 0) >= 30:
                        given.append(photo[3])
                        placed.append(found[stored][1])
                        names.append((photo, stored))
            if len(names) < 8:
                return None
            given, placed = np.stack(given), np.stack(placed)
            keep = np.ones(len(names), bool)
            for _ in range(4):  # without the cameras that sit worst
                scale, turn, shift = similarity(placed[keep], given[keep])
                left_over = np.linalg.norm((scale * placed @ turn.T + shift) - given, axis=1)
                keep = left_over <= max(3.0 * np.median(left_over), 1e-4)
            centres = scale * placed @ turn.T + shift
            off = centres - given  # each camera from where the headset put it
            # Each against the photos of the five moments either side of it, and its turn.
            beside = np.array([np.linalg.norm(off[k] - np.median(off[max(0, k - 10):k + 11], axis=0))
                               for k in range(len(names))])
            round_ = np.array([angle(photo[2].T @ (turn @ found[stored][0])) for photo, stored in names])
            return found, seat, names, scale, turn, centres, off, beside, round_

        answer = read()
        if answer is not None and len(answer[2]) < 0.9 * 2 * len(moments) and float(np.median(answer[8])) > 0.6:
            # Where the headset is far out (its cameras are turned by more than half a
            # degree from where it put them, ours by a third) the points were made from
            # poses too poor to make many, and photos are left without. Now that the
            # cameras are better known the points are made again from those, and the
            # cameras adjusted once more.
            again = self.work / "solved_again"
            if again.exists():
                shutil.rmtree(again)
            again.mkdir()
            self._run("triangulation", "point_triangulator", "--database_path", database,
                      "--image_path", self.work / "images", "--input_path", solved, "--output_path", again,
                      "--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_extra_params", 0,
                      "--Mapper.ba_refine_sensor_from_rig", 0, "--Mapper.fix_existing_frames", 1)
            self._run("adjustment", "bundle_adjuster", "--input_path", again, "--output_path", solved,
                      "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_extra_params", 0,
                      "--BundleAdjustment.refine_sensor_from_rig", 1)
            answer = read()
        if answer is None or len(answer[2]) < FEW * 2 * len(moments):
            return None
        found, seat, names, scale, turn, centres, off, beside, round_ = answer
        # What is far is told by the scan itself as well: a headset that is out by more
        # than ours has cameras that are all further from where it put them.
        far_m, far_deg = max(FAR_M, 4.0 * float(np.median(beside))), max(FAR_DEG, 4.0 * float(np.median(round_)))
        whole, apart = {}, []
        for k, (photo, stored) in enumerate(names):
            if beside[k] > far_m or np.linalg.norm(off[k]) > LOST_M or round_[k] > far_deg:
                continue  # not believed: the photo stays where it was
            whole[photo[0]] = (turn @ found[stored][0], centres[k])
            apart.append(np.linalg.norm(off[k]) * 1000.0)
        if len(whole) < FEW * 2 * len(moments):
            return None
        poses = local(photos, whole)
        was = {photo[0]: photo for photo, _ in names}
        moved = [np.linalg.norm(C - was[name][3]) * 1000.0 for name, (_, C) in poses.items()]
        turned = [angle(was[name][2].T @ R) for name, (R, _) in poses.items()]
        result = {"poses": poses, "whole": whole, "photos": 2 * len(moments), "placed": len(poses), "scale": round(scale, 4),
                  # How far each camera is put from where the headset had it, and turned;
                  "moved_mm": [round(float(np.median(moved)), 1), round(float(np.percentile(moved, 90)), 1)],
                  "turned_deg": [round(float(np.median(turned)), 2), round(float(np.percentile(turned, 90)), 2)],
                  # and how far COLMAP's whole shape of the scan is from the headset's, which is not used.
                  "apart_mm": [round(float(np.median(apart)), 1), round(float(np.percentile(apart, 90)), 1)],
                  "took": {step: round(seconds, 1) for step, seconds in self.took.items()}}
        if seat is not None:
            # How the right camera sits beside the left, against the calibration: as a
            # turn and a move of the right camera in its own axes (live_server.seated).
            now, was = rotation(seat[:4]), self.seat[0]
            result["seat"] = [*(-small_turn(now @ was.T)).tolist(),
                              *(-(np.array(seat[4:]) * scale - np.asarray(self.seat[1]))).tolist()]
            result["seat_deg"] = [round(float(np.degrees(v)), 3) for v in result["seat"][:3]]
        return result


def scan_photos(scan_dir: Path, calibration: dict, latency_ms: float = 0.0, until_ms: float | None = None,
                track: bool = False):
    """A kept scan's photos as Refine takes them, and its two cameras: every photo that
    has a pose (the head it brought, or the head's path at its moment; with `track`,
    the path's for every photo, as when the moments the photos came with are known to
    be out and the heads they brought were asked for at those)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import webxr_scan as ws
    history = ws.PoseHistory(ws.read_poses(scan_dir)) if (scan_dir / "poses.json").exists() else ws.PoseHistory()
    lenses, photos = {}, []
    lines = (scan_dir / "frames.jsonl").read_text().splitlines() if (scan_dir / "frames.jsonl").exists() else []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            pass  # a line that is still being written: the photo is there the next time
    for record in sorted(records, key=lambda r: (r["t"], r["side"])):
        side = record["side"]
        if side not in lenses:
            lenses[side] = ws.Lens(calibration[side], record["width"], record["height"],
                                   ws.sent_intrinsics(record), ws.sent_pose(record))
        if until_ms is not None and record["t"] - latency_ms >= until_ms:
            continue
        head = ws.head_of(record, history, record["t"] - latency_ms, 200.0, track)
        if head is None:
            continue
        R, C = lenses[side].pose(*head)
        photos.append((f"{side}_{record['n']:04d}.jpg", side, R, C, record["t"]))
    return photos, lenses


def moment_offset(scan_dir: Path, lenses: dict, photos: list, poses: dict, shift_ms: float = 0.0,
                  own: bool = False) -> dict | None:
    """How much later than its given moment a photo was really taken, in milliseconds
    (earlier, if negative), for the scan as a whole: from the cameras the pictures gave.

    A photo's moment is what the sender made of the camera's own clock, and the head's
    path is on the headset's. Where the head was turning, a photo given a moment that
    is out by a little has a pose that is out by that little times how fast the head
    turned, about the axis it turned on; and the pose the pictures gave shows it. So for
    each photo: the turn from the path's pose at its moment to the pose that was found,
    and how the head was turning then, by the path. The offset is what fits them all,
    by least squares, the photos that fit it worst left out. Says how sure it is
    (a standard error) and from how many photos; None when the head hardly turned or
    the path is not there. `shift_ms` moves every photo's moment first, to try this on
    a scan whose answer is known. With `own`, the pose each photo was given (the head it
    brought, where it brought one) is what the found pose is set against, in place of
    the path's at its moment: how far out in time the poses a run trains on are.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import webxr_scan as ws
    if not (scan_dir / "poses.json").exists():
        return None
    history = ws.PoseHistory(ws.read_poses(scan_dir))
    turns, rates = [], []
    for name, side, given, _, t in photos:
        if name not in poses:
            continue
        t = t + shift_ms
        heads = [history.at(t + d, 200.0) for d in (-15.0, 0.0, 15.0)]
        if any(head is None for head in heads):
            continue
        before, at, after = (lenses[side].pose(*head)[0] for head in heads)
        rate = small_turn(before.T @ after) / 30.0  # radians a millisecond, in the camera's axes
        turns.append(small_turn((given if own else at).T @ poses[name][0]))
        rates.append(rate)
    if len(turns) < 20:
        return None
    turns, rates = np.array(turns), np.array(rates)
    keep = np.ones(len(turns), bool)
    for _ in range(4):
        power = float((rates[keep] ** 2).sum())
        if power < 1e-12:
            return None
        offset = float((turns[keep] * rates[keep]).sum() / power)
        left_over = np.linalg.norm(turns - offset * rates, axis=1)
        keep = left_over <= max(3.0 * np.median(left_over), 1e-6)
    spread = float(np.sqrt(((turns[keep] - offset * rates[keep]) ** 2).sum() / max(3 * keep.sum() - 1, 1) / power))
    speed = float(np.degrees(np.median(np.linalg.norm(rates, axis=1))) * 1000.0)
    if speed < 3.0:
        return None  # the head hardly turned: nothing to tell an offset by
    # What is left of the turns that the head's turning can account for at all (those
    # about the axis it turned on), with the offset taken off: how well the moments fit.
    along = (turns * rates).sum(axis=1) / np.maximum(np.linalg.norm(rates, axis=1), 1e-12)
    fitted = along - offset * np.linalg.norm(rates, axis=1)
    return {"later_ms": round(offset, 1), "sure_to_ms": round(spread, 1), "photos": int(keep.sum()),
            "turning_deg_s": round(speed, 1),
            "left_over_deg": round(float(np.degrees(np.sqrt((fitted[keep] ** 2).mean()))), 4)}


def seat_of(lenses: dict) -> tuple:
    """How the right camera sits beside the left, as the two lenses are calibrated."""
    Rl, Cl = lenses["left"].pose(np.eye(3), np.zeros(3))
    Rr, Cr = lenses["right"].pose(np.eye(3), np.zeros(3))
    return Rr.T @ Rl, Rr.T @ (Cl - Cr)


def main():
    scan_dir = Path(sys.argv[1])
    calibration = json.loads(Path(__file__).with_name("quest_cameras.json").read_text())
    photos, lenses = scan_photos(scan_dir, calibration)
    if not colmap():
        sys.exit("COLMAP was not found (DARKROOM_COLMAP, Darkroom Backend's tools, or the PATH)")
    work = scan_dir.parent / f"{scan_dir.name}_refine"
    refine = Refine(work, scan_dir / "frames", lenses, seat_of(lenses))
    print(f"{scan_dir.name}: {len(photos)} photos, {refine.prepare(photos)} moments")
    result = refine.solve(photos)
    if result is None:
        sys.exit("too little of the scan could be placed")
    print(json.dumps({key: value for key, value in result.items() if key not in ("poses", "whole")}, indent=1))


if __name__ == "__main__":
    main()
