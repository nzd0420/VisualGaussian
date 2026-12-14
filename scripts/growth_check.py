#!/usr/bin/env python3
"""Check the parts of "a scene that grows while it trains" that need no GPU.

    python3 scripts/growth_check.py

What is checked, on any computer with numpy:

  server/growth.py      the run's length and learning rate, which photo is trained on
                        next, which photos are held out, a new photo's camera in the
                        scene's coordinates, where new Gaussians are put, and which
                        Gaussians a headset is sent when a scene has more than it draws
  scripts/webxr_scan.py what the headset's depth sensor measured is kept with the scan,
                        found in the photos it was taken with, and starts the scan and
                        goes on with the photos added; a head path that arrives in pieces gives the same poses as one
                        that arrives whole; photos sent after a scan was finished wait
                        for their piece of the path, get the pose the scan itself would
                        have given them, and are handed to the training server (played
                        here by a stand-in that only notes what it is sent)
  scripts/dashboard.py  what the headset is taken to be doing from the requests it sends,
  scripts/dev_proxy.py  that the backend's own page is opened once by a key and no more,
                        and that what the page itself asks is not taken for the headset

What is not: the training itself (server/live_server.py), which needs the GPU. For that,
scripts/synthetic_scan.py --rooms 2 against a running server.
"""
import json
import math
import random
import shutil
import struct
import sys
import tempfile
import threading
import time
import types
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "scripts"))

import dashboard  # noqa: E402
import dev_proxy  # noqa: E402
import webxr_scan  # noqa: E402
from growth import (MomentSplit, Schedule, Shortlist, ViewSampler, borne_out, pair_depths, photo_share,  # noqa: E402
                    place_camera, rows_left, seed_points, seeds_now, split_views, transform_scale,
                    unsensed, view_need)
from webxr_scan import Lens, PoseHistory, Scans  # noqa: E402

checks = 0


def check(condition, what: str):
    global checks
    if not condition:
        sys.exit(f"FAILED: {what}")
    checks += 1


def close(a, b, tolerance=1e-9) -> bool:
    return bool(np.allclose(a, b, rtol=0, atol=tolerance))


# ------------------------------------------------------------------------ schedule


def schedule():
    # With no more photos: what the trainer did before, an ExponentialLR with
    # gamma = 0.01 ** (1 / max_steps), and Gaussians moved for the first 85%.
    plain = Schedule(3000)
    gamma = 0.01 ** (1.0 / 3000)
    check(all(close(plain.factor(step), gamma ** step, 1e-12) for step in range(0, 3001, 7)),
          "a run without more photos keeps the learning rate it had")
    check(plain.total == 3000 and plain.refine_stop == int(3000 * 0.85), "and its length")

    # Photos half way: longer by 30 steps each, the rate back up to 30%, then down to 1%.
    run = Schedule(3000)
    before = run.factor(2000)
    run.extend(2000, 100)
    check(run.total == 6000, "100 photos make a run 3000 steps longer")
    check(before < 0.3 and close(run.factor(2000), 0.3), "the rate is put back to 30%")
    rates = [run.factor(step) for step in range(2000, 6001)]
    check(all(a >= b for a, b in zip(rates, rates[1:])) and close(rates[-1], 0.01),
          "and falls to 1% by the new end")
    check(2000 < run.refine_stop == 2000 + int(4000 * 0.85), "Gaussians are moved again for 85% of the rest")

    # Photos early, while the rate is still above 30%: it is not raised, nor dropped.
    early = Schedule(3000)
    rate = early.factor(300)
    early.extend(300, 10)
    check(close(early.factor(300), rate) and early.total == 3300, "an early photo leaves the rate alone")

    # Photos that keep coming keep the rate at 30% or more.
    steady = Schedule(3000)
    lowest = 1.0
    for step in range(1500, 9000, 40):
        if step < steady.total:
            steady.extend(step, 2)
            lowest = min(lowest, steady.factor(step))
    check(lowest >= 0.3 - 1e-9, "while photos keep coming the rate stays at 30% or more")

    # A finished run taken up again by a few photos: at least 500 more steps.
    ended = Schedule(3000)
    check(close(ended.factor(3000), 0.01), "a finished run is at 1%")
    ended.extend(3000, 4)
    check(ended.total == 3500 and close(ended.factor(3000), 0.3) and close(ended.factor(3500), 0.01),
          "a finished run is taken up again for at least 500 steps")
    check(ended.refine_stop > 3000, "with Gaussians moved again")
    ended.extend(3000, 0)
    check(ended.total == 3500, "held-out photos alone change nothing")


# ------------------------------------------------------------------------- sampler


def sampler():
    def shuffles(seed):
        source = random.Random(seed)
        return lambda n: source.sample(range(n), n)

    # Without more photos: the order the trainer used before.
    train = [3, 5, 6, 9, 11, 12, 14]
    views = ViewSampler(train, shuffles(1))
    shuffle, order, expected = shuffles(1), [], []
    for _ in range(40):
        if not order:
            order = [train[j] for j in shuffle(len(train))]
        expected.append(order.pop())
    check([views.next() for _ in range(40)] == expected, "without more photos the order is as before")

    # With more: each new photo gets its own steps, on every other step, and no more.
    views = ViewSampler(list(range(20)), shuffles(2), visits=15)
    for _ in range(11):
        views.next()
    new = [20, 21, 22, 23]
    views.add(new)
    picked = [views.next() for _ in range(400)]
    owed = len(new) * 15
    first = picked[: 2 * owed]
    check(all(p in new for p in first[0::2]) or all(p in new for p in first[1::2]),
          "a new photo is trained on every other step")
    other = first[1::2] if first[0] in new else first[0::2]
    check(len(set(other)) > 12, "and the photos that were there the rest of the time")
    late = picked[2 * owed + 24:]
    share = sum(p in new for p in late) / len(late)
    check(abs(share - len(new) / 24) < 0.06, "afterwards a new photo is one among all")
    check(set(picked) == set(range(24)), "no photo is left out")

    # With a preference: a share of the steps go to the photo that is named, the rest
    # round as before, and a new photo's own steps come first as they did.
    named = []

    def worst(among):
        named.append(list(among))
        return 7

    views = ViewSampler(list(range(10)), shuffles(3), visits=4, prefer=0.25, choose=worst)
    picked = [views.next() for _ in range(400)]
    turns = [p for k, p in enumerate(picked) if (k + 1) % 4 != 0]
    check(picked[3::4] == [7] * 100 and len(named) == 100 and named[0] == list(range(10)),
          "a quarter of the steps are the photo named among those trained on")
    check(all(turns[k:k + 10].count(p) == 1 for k in range(0, 300, 10) for p in range(10)),
          "and every photo still has its turn in the rest")
    views.add([10])
    picked = [views.next() for _ in range(8)]
    check(picked.count(10) == 4 and (picked[0::2] == [10] * 4 or picked[1::2] == [10] * 4),
          "a new photo's own steps are not taken from it")
    views = ViewSampler(list(range(10)), shuffles(3), prefer=0.25, choose=lambda among: None)
    check(sorted(views.next() for _ in range(10)) == list(range(10)), "with none named, every photo in turn")


# --------------------------------------------------------------------------- split


def split():
    names = sorted(f"{side}_{n:04d}.jpg" for side in ("left", "right") for n in range(57))
    train, held = split_views(names)
    twin = {names[i].split("_")[1] for i in held}
    check(all((name.split("_")[1] in twin) == (i in held) for i, name in enumerate(names)),
          "the two photos of a moment are held out together")
    check(len(twin) == math.ceil(57 / 8), "every eighth moment is held out")

    # A scan of 40 moments, then 60 more as they are taken: the same photos are held out
    # as when all 100 are given at once.
    scan = sorted(f"{side}_{n:04d}.jpg" for side in ("left", "right") for n in range(40))
    later = [f"{side}_{n:04d}.jpg" for n in range(40, 100) for side in ("left", "right")]
    rule = MomentSplit(scan)
    one_by_one = {name for name in later if rule.held(name)}
    everything = sorted(scan + later)
    _, held = split_views(everything)
    check(one_by_one == {everything[i] for i in held} - set(scan),
          "photos that come one by one are held out as if they had come together")
    check(rule.held("left_0040.jpg") == rule.held("left_0040.jpg"), "asking twice changes nothing")


# -------------------------------------------------------------------------- camera


def rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def camera():
    rng = np.random.default_rng(3)
    for _ in range(20):
        scale = rng.uniform(0.2, 3.0)
        transform = np.eye(4)
        transform[:3, :3] = scale * rotation(rng)
        transform[:3, 3] = rng.normal(size=3)
        R, C = rotation(rng), rng.normal(size=3) * 3
        placed = place_camera(transform, R, C)
        check(close(transform_scale(transform), scale), "the transform's scale is read off it")
        check(close(placed[:3, :3] @ placed[:3, :3].T, np.eye(3)), "the placed camera's rotation is one")
        check(close(placed[:3, 3], transform[:3, :3] @ C + transform[:3, 3]), "its centre is the old one, moved")
        # A point a metre-distance d in front of the camera is the same point of the scene
        # seen scale * d in front of the placed camera.
        in_camera = rng.normal(size=3) + np.array([0.0, 0.0, 4.0])
        in_scene = transform[:3, :3] @ (R @ in_camera + C) + transform[:3, 3]
        check(close(placed[:3, :3] @ (scale * in_camera) + placed[:3, 3], in_scene),
              "and it sees every point where the scan's cameras would")


# --------------------------------------------------------------------------- seeds


def seeds():
    rng = np.random.default_rng(5)
    height, width = 60, 80
    K = np.array([[70.0, 0.0, 40.0], [0.0, 70.0, 30.0], [0.0, 0.0, 1.0]])
    camtoworld = np.eye(4)
    camtoworld[:3, :3], camtoworld[:3, 3] = rotation(rng), [0.4, -1.2, 2.0]
    colours = rng.integers(0, 255, (height, width, 3)).astype(np.uint8)
    right = colours / 255.0  # a drawing that looks just like the photo

    # What a photo needs: all of it where nothing is drawn, and where the wrong thing is.
    alpha = np.ones((height, width))
    alpha[:, 50:] = 0.1  # the right 30 columns show nothing yet
    need = view_need(alpha, right, colours)
    check(close(need[:, :50], 0.0, 1e-6) and close(need[:, 50:], 0.9, 1e-6), "need: nothing drawn there")
    wrong = right.copy()
    wrong[:20] = 1.0 - wrong[:20]  # the top 20 rows are drawn, as something else
    seen = view_need(np.ones((height, width)), wrong, colours)
    check(seen[:20].mean() > 0.9 and close(seen[20:], 0.0, 1e-6),
          "need: something drawn that is not what the photo shows")
    check(close(view_need(np.ones((height, width)), right, colours), 0.0, 1e-6), "need: none where it is right")

    def where(points):
        in_camera = (points - camtoworld[:3, 3]) @ camtoworld[:3, :3]
        u = in_camera[:, 0] / in_camera[:, 2] * K[0, 0] + K[0, 2]
        v = in_camera[:, 1] / in_camera[:, 2] * K[1, 1] + K[1, 2]
        return in_camera, u, v

    need = np.zeros((height, width))
    need[:, 50:] = 1.0
    depth = np.full((height, width), 2.5)
    points, rgb, sizes = seed_points(need, depth, colours, K, camtoworld, 0.6, 6.0, 600, rng)
    check(len(points) == round(600 * 30 / 80), "Gaussians in proportion to the need")
    in_camera, u, v = where(points)
    check((u >= 50 - 1e-4).all() and (u <= 80 + 1e-4).all() and (v >= -1e-4).all() and (v <= 60 + 1e-4).all(),
          "every one of them on a ray through where they are needed")
    check((in_camera[:, 2] >= 0.6 - 1e-4).all() and (in_camera[:, 2] <= 6.0 + 1e-4).all(),
          "between the nearest and the farthest distance")
    check(in_camera[:, 2].std() > 1.0, "at any distance, where what is drawn is no guide")
    row = np.clip(np.floor(v + 1e-6).astype(int), 0, height - 1)
    column = np.clip(np.floor(u + 1e-6).astype(int), 0, width - 1)
    check(np.abs(rgb - colours[row, column] / 255.0).max() < 1e-6, "in the photo's colour there")
    apart = math.sqrt(height * width * (30 / 80) / len(points))
    check(close(sizes, in_camera[:, 2] * apart / 70.0 / 3.0, 1e-5), "a third of the gap to its neighbours across")

    # A little need everywhere, of something nearly right: more is put where that is.
    points, _, _ = seed_points(np.full((height, width), 0.3), depth, colours, K, camtoworld, 0.6, 6.0, 600, rng)
    check(len(points) == round(600 * 0.3), "a photo that needs a little gets a little")
    check((np.abs(where(points)[0][:, 2] - 2.5) <= 0.25 + 1e-6).all(), "at about the distance of what is drawn")
    points, _, _ = seed_points(np.full((height, width), 0.05), depth, colours, K, camtoworld, 0.6, 6.0, 600, rng)
    check(len(points) == round(600 * 0.2), "but never under a fifth: it is a view from somewhere new")

    thin = np.zeros((height, width))
    thin[:, :1] = 1.0  # 1.25% of the photo
    check(len(seed_points(thin, depth, colours, K, camtoworld, 0.6, 6.0, 600, rng)[0]) == 0,
          "a sliver at the edge gets none")
    check(len(seed_points(np.ones((height, width)), depth, colours, K, camtoworld, 0.6, 6.0, 600, rng)[0]) == 600,
          "a photo of a new room gets them all")
    check(len(seed_points(np.ones((height, width)), depth, colours, K, camtoworld, 0.6, 6.0, 0, rng)[0]) == 0,
          "and none when the scene is full")

    # Distances from the two cameras' photos of one moment: a wall with a pattern on it
    # 2 m off, seen by two cameras 6.4 cm apart, is 16 pixels across in the other photo.
    side, focal, gap, wall = 240, 500.0, 0.064, 2.0
    pattern = rng.uniform(0, 255, (side // 4, side // 4 + 8, 1)).repeat(4, axis=0).repeat(4, axis=1)
    pattern = np.repeat(pattern, 3, axis=2)
    shift = int(round(focal * gap / wall))
    one, other = pattern[:, :side], pattern[:, shift:shift + side]
    lens = np.array([[focal, 0.0, side / 2], [0.0, focal, side / 2], [0.0, 0.0, 1.0]])
    here, there = np.eye(4), np.eye(4)
    there[0, 3] = gap  # the other camera is to the right: things show further left in it
    us, vs = [a.ravel() for a in np.meshgrid(np.linspace(20, side - 21, 12), np.linspace(20, side - 21, 12))]
    far = pair_depths(us, vs, one, lens, here, other, lens, there, 0.3, 8.0)
    check(np.isfinite(far).mean() > 0.9, "a patterned wall is measured nearly everywhere")
    check(np.nanmax(np.abs(far - wall)) < 0.1, "and at the distance it is, to 10 cm")
    bare = np.full((side, side, 3), 128.0)
    check(not np.isfinite(pair_depths(us, vs, bare, lens, here, bare, lens, there, 0.3, 8.0)).any(),
          "a bare wall is not measured at all")
    sure = np.isfinite(far)
    put = seed_points(np.ones((side, side)), np.zeros((side, side)), one, lens, here, 0.3, 4.0, 500, rng,
                      told=(us[sure], vs[sure], far[sure]))
    check(len(put[0]) == 500 and np.abs(put[0][:, 2] - wall).max() < 0.25,
          "Gaussians for a photo are put at the distances measured, not anywhere along the ray")

    # The same wall 16 m off is 2 pixels across in the other photo, and is still measured:
    # to half a pixel of shift, which that far off is from 12.8 m to 21.3 m.
    distant = pair_depths(us, vs, one, lens, here, pattern[:, 2:2 + side], lens, there, 0.3, 30.0)
    check(np.isfinite(distant).mean() > 0.9 and np.nanmin(distant) > 12.7 and np.nanmax(distant) < 21.4,
          "a wall 16 m off is measured, as well as two pixels of shift can tell")
    # A hill on the horizon is in the same place in both photos. That it is far off is
    # known, how far is not: it is said to be as far as is asked for, and no nearer.
    horizon = pair_depths(us, vs, one, lens, here, one, lens, there, 0.3, 30.0)
    check(np.isfinite(horizon).mean() > 0.9 and close(horizon[np.isfinite(horizon)], 30.0),
          "what does not shift at all is far off: as far as the farthest distance told")
    capped = pair_depths(us, vs, one, lens, here, pattern[:, 2:2 + side], lens, there, 0.3, 8.0)
    check(np.isfinite(capped).mean() > 0.9 and close(capped[np.isfinite(capped)], 8.0),
          "and nothing is told farther than that")
    # The cameras' calibration a pixel out, the wrong way: still far off, not unknown.
    beyond = pair_depths(us, vs, pattern[:, 1:1 + side], lens, here, one, lens, there, 0.3, 30.0)
    check(np.isfinite(beyond).mean() > 0.9 and close(beyond[np.isfinite(beyond)], 30.0),
          "nor is a thing lost that shifts a pixel the wrong way")
    check(not np.isfinite(pair_depths(us, vs, bare, lens, here, bare, lens, there, 0.3, 30.0)).any(),
          "a bare wall is still not measured: nothing is known of it")
    # A far thing is believed where its neighbours are far too: a grid of points 10
    # pixels apart, a far hill over the top rows of it, and one far point alone below.
    grid_u, grid_v = [a.ravel().astype(float) for a in np.meshgrid(np.arange(10) * 10, np.arange(10) * 10)]
    seen = np.where(grid_v < 30, 30.0, 2.0)
    alone = 75  # row 7, column 5: a glint on the floor
    seen[alone] = 30.0
    seen[[81, 82]] = np.nan  # and two points of a bare patch, not measured at all
    believed = borne_out(grid_u, grid_v, seen, 8.0, 25.0)
    check(believed[grid_v < 30].all(), "a far thing as wide as the photo is believed, to its edge")
    check(not believed[alone], "a far point alone among near ones is not")
    check(believed[(grid_v >= 30) & np.isfinite(seen) & (np.arange(100) != alone)].all(), "every near point is believed as it is")
    check(not believed[[81, 82]].any(), "and what was not measured stays so")
    check(borne_out(grid_u, grid_v, np.full(100, 2.0), 8.0, 25.0).all(), "a photo with nothing far in it loses nothing")
    # A bare door beside the far end of a corridor: measured points down the left edge
    # of the photo are 3 m off, those down the middle 20 m off, and nothing between.
    edge_v = np.linspace(5, side - 5, 12)
    door = (np.concatenate([np.full(12, 10.0), np.full(12, 120.0)]), np.concatenate([edge_v, edge_v]),
            np.concatenate([np.full(12, 3.0), np.full(12, 20.0)]))
    need = np.zeros((side, side))
    need[:, 20:230] = 1.0
    plain = seed_points(need, np.zeros((side, side)), one, lens, here, 0.3, 4.0, 2000, rng, told=door)
    cared = seed_points(need, np.zeros((side, side)), one, lens, here, 0.3, 4.0, 2000, rng, told=door, beyond=8.0)
    def column(points):
        return points[:, 0] / points[:, 2] * focal + side / 2
    between = (column(cared[0]) > 70) & (column(cared[0]) < 80)  # nearer the far points, by a little
    check((plain[0][(column(plain[0]) > 70) & (column(plain[0]) < 80), 2] > 15).all(),
          "left to the nearest point alone, the door goes down the corridor")
    check(between.any() and (cared[0][between, 2] < 4).all(),
          "a pixel between a near point and a far one hardly nearer is taken for the near one")
    beside = (column(cared[0]) > 100) & (column(cared[0]) < 200)
    check(beside.any() and (cared[0][beside, 2] > 15).all(), "what is right beside the far points stays far")
    told_far = np.isfinite(horizon)
    put = seed_points(np.ones((side, side)), np.zeros((side, side)), one, lens, here, 0.3, 4.0, 500, rng,
                      told=(us[told_far], vs[told_far], horizon[told_far]))
    check(len(put[0]) == 500 and put[0][:, 2].min() > 27.0,
          "Gaussians for the horizon are put far off, not within reach of the hand")

    # The same wall, photographed by both cameras at one moment and measured by the
    # headset's depth sensor (webxr_scan.sensor_points, depth_check).
    folder = Path(tempfile.mkdtemp(prefix="growth-check-"))
    try:
        for name, picture in (("left_0000.png", one), ("right_0000.png", other)):
            (folder / name).write_bytes(png(picture))
        if webxr_scan.read_photo(folder / "left_0000.png") is not None:  # with something to read photos by
            glass = types.SimpleNamespace(fx=focal, fy=focal, cx=side / 2, cy=side / 2)
            moment = [("left_0000.png", 1, np.eye(3), np.zeros(3)), ("right_0000.png", 2, np.eye(3), np.array([gap, 0.0, 0.0]))]
            # The depth sensor measured the same wall: its points are found in the photo,
            # take its colours, and agree with what the two cameras measure there.
            glass.width = glass.height = side
            on_wall = np.column_stack([rng.uniform(-0.35, 0.35, 300), rng.uniform(-0.35, 0.35, 300), np.full(300, wall)])
            captures, times = [(0.0, on_wall.astype(np.float32))], {"left_0000.png": 0.0, "right_0000.png": 0.0}
            points, shades = webxr_scan.sensor_points(captures, moment, {1: glass, 2: glass}, times, folder)
            u = np.rint(points[:, 0] / points[:, 2] * focal + side / 2).astype(int)
            v = np.rint(points[:, 1] / points[:, 2] * focal + side / 2).astype(int)
            check(200 < len(points) <= 300 and close(points[:, 2], wall, 1e-5) and (shades == one[v, u].astype(np.uint8)).all(),
                  "the depth sensor's points start a scan where they are, one to a 3 cm cell, in the photo's colours")
            check(len(webxr_scan.sensor_points(captures, moment, {1: glass, 2: glass}, times, folder, reach=1.5)[0]) == 0,
                  "but not those past the sensor's reach")
            agree = webxr_scan.depth_check(captures, moment, {1: glass, 2: glass}, times, folder)
            check(list(agree) == ["under 2 m"] and agree["under 2 m"]["points"] > 100
                  and abs(agree["under 2 m"]["cameras_over_sensor"] - 1.0) < 0.05
                  and agree["under 2 m"]["within_15pc"] > 0.95,
                  f"the sensor and the two cameras agree on a wall both measure: {agree}")
            nearer = [(0.0, (on_wall * 0.6).astype(np.float32))]  # a sensor that reads 40% short
            wrong = webxr_scan.depth_check(nearer, moment, {1: glass, 2: glass}, times, folder)["under 2 m"]
            check(wrong["within_15pc"] < 0.05 and abs(wrong["cameras_over_sensor"] - 1 / 0.6) < 0.1,
                  f"and a sensor that is out is seen to be: {wrong}")
        (folder / "left_0000.png").write_bytes(b"not a photo")
        check(webxr_scan.read_photo(folder / "left_0000.png") is None, "what is not a photo is not read as one")
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    # As dense where the wearer went later as where the scan was made.
    check(photo_share(300_000, 200) == 3000.0, "a photo is owed what a scan's has, twice over")
    check(photo_share(300_000, 30, 3.0, 4000) == 4000, "but no more than is set, after a scan of a few photos")
    check(seeds_now(3000.0, 300_000, 300_000) == 3000, "all of it at once in a run full grown")
    check(seeds_now(3000.0, 60_000, 300_000) == 600, "a fifth of it in a run a fifth grown")
    # Photos pour in while the run is a fifth grown; then every part grows alike to the cap.
    count, cap = 60_000, 300_000
    for _ in range(100):
        started = seeds_now(3000.0, count, cap)
        count, cap = count + started, cap + 3000
    new_part = (count - 60_000) * cap / count
    check(abs(new_part - 100 * 3000) < 0.01 * 100 * 3000, "the new part ends as dense as it is owed")
    check(abs(60_000 * cap / count - 300_000) < 0.01 * 300_000, "and the scanned part as dense as before")

    # Gaussians that have faded out are taken out of the scene.
    alive = np.random.default_rng(5).uniform(size=1000) > 0.3
    rows, count = rows_left(alive), int(alive.sum())
    check(len(rows) == count and len(set(rows.tolist())) == count and alive[rows].all(),
          "every Gaussian left is kept once, and none that was taken out")
    stay = rows == np.arange(count)
    check(stay.sum() == alive[:count].sum() and (rows[~stay] >= count).all(),
          "one among the first rows keeps its row; the gaps are filled from further down")
    check((np.diff(rows[~stay]) > 0).all(), "in order")
    check(rows_left(np.ones(10, bool)) is None, "none taken out: nothing to do")
    check(rows_left(np.zeros(10, bool)) is None, "all faded: the scene is left as it is")
    check(rows_left(np.r_[np.ones(7, bool), np.zeros(3, bool)]).tolist() == list(range(7)),
          "taken out at the end: the rest stay where they are")


def shortlist():
    """A headset is sent the Gaussians that matter most, each in a row of its own."""
    rng = np.random.default_rng(11)
    sent = Shortlist()
    check(sent.pick(rng.uniform(size=500), 500) is None and sent.pick(rng.uniform(size=500), 0) is None,
          "a scene that fits, or no most set: all of it is sent")
    matters = rng.uniform(size=2000)
    slots = sent.pick(matters, 600)
    best = set(np.argsort(matters)[-600:].tolist())
    check(len(slots) == 600 and set(slots.tolist()) == best, "the first time: exactly the ones that matter most")
    own = np.array([row in best for row in range(600)])
    check((slots[own] == np.arange(600)[own]).all(), "one among the first rows is sent in the row it has")
    check((np.diff(slots[~own]) > 0).all() and (slots[~own] >= 600).all(), "the gaps filled from further down, in order")

    # Near the line they do not change places: one keeps its slot until it matters
    # less than half as much as the least that would be let in.
    least = np.sort(matters)[-600]
    wobble = matters * rng.uniform(0.9, 1.1, size=2000)
    again = sent.pick(wobble, 600)
    check((again == slots).all(), "a tenth more or less: nobody changes places")
    faded = matters.copy()
    gone = slots[rng.choice(600, 50, replace=False)]
    faded[gone] = least * 0.3
    after = sent.pick(faded, 600)
    changed = after != slots
    check(set(slots[changed].tolist()) == set(gone.tolist()), "the ones that faded give up their slots, and only they")
    check(len(set(after.tolist())) == 600 and not set(after.tolist()) & set(gone.tolist()),
          "each slot has a Gaussian of its own, and none that just gave one up")
    rest = np.setdiff1d(np.arange(2000), slots)
    check(set(after[changed].tolist()) == set(rest[np.argsort(faded[rest])[-50:]].tolist()),
          "they go to the ones that matter most of those left out")

    # A scene that grows, fades and is tidied for a long while. Every Gaussian has a
    # name here; a viewer that adds up the differences must always hold the same
    # Gaussian in a row until that one gives the row up.
    sent, most = Shortlist(), 300
    names = np.arange(200)
    matters = rng.uniform(0.2, 1.0, size=200)
    newest, held, kept_rows, changes, steady = 200, None, 0, 0, True
    for step in range(400):
        if step % 3 == 0:  # some are added at the end
            more = int(rng.integers(5, 40))
            names = np.r_[names, np.arange(newest, newest + more)]
            matters = np.r_[matters, rng.uniform(0.2, 1.0, size=more)]
            newest += more
        matters = matters * rng.uniform(0.93, 1.06, size=len(matters))
        if step % 7 == 6:  # the faded are taken out, and the last rows fill the holes
            rows = rows_left(matters > 0.12)
            if rows is not None:
                sent.moved(rows, len(matters))
                names, matters = names[rows], matters[rows]
        slots = sent.pick(matters, most)
        if slots is None:
            held = None
            continue
        least = np.sort(matters)[-most]
        steady &= len(set(slots.tolist())) == most and slots.min() >= 0 and slots.max() < len(matters)
        steady &= bool((matters[slots] >= least * Shortlist.HOLD).all())
        now = names[slots]
        if held is not None:
            same = now == held
            kept_rows += int(same.sum())
            changes += int((~same).sum())
            # one that left its row did so because it was taken out or no longer mattered
            left = held[~same]
            where = {int(name): k for k, name in enumerate(names)}
            steady &= all(int(name) not in where or matters[where[int(name)]] < least for name in left)
            steady &= not set(left.tolist()) & set(now.tolist())
        held = now
    check(steady, "400 frames of a scene that grows and is tidied: every slot a Gaussian of its own that still matters")
    check(changes > 0 and changes < 0.05 * (changes + kept_rows),
          "and from one frame to the next fewer than one row in twenty changes hands")


def png(picture: np.ndarray) -> bytes:
    """A picture [h, w, 3] in 0..255 as a PNG file, with nothing but zlib."""
    rows = np.asarray(picture).astype(np.uint8)
    height, width = rows.shape[:2]
    raw = b"".join(b"\x00" + row.tobytes() for row in rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------------------- path


def head(t_ms: float):
    """A head walking and turning, three.js axes."""
    a = t_ms / 4000.0
    half = -a / 2
    return [0.4 * a, 1.6 + 0.05 * math.sin(3 * a), -0.8 * a], [0.0, math.sin(half), 0.0, math.cos(half)]


def path_rows(start_ms: float, end_ms: float) -> list:
    rows = []
    for t in np.arange(start_ms, end_ms, 1000.0 / 90):
        p, q = head(float(t))
        rows.append([float(t), *p, *q])
    return rows


def history():
    rows = path_rows(0.0, 9000.0)
    whole = PoseHistory(rows)
    pieces = PoseHistory(rows[:200])
    for start in range(200, len(rows), 90):
        pieces.extend(rows[start:start + 90])
    jumbled = PoseHistory(rows[400:])
    jumbled.extend(rows[:400])
    jumbled.extend(rows[380:420])  # a piece sent twice
    for t in np.linspace(50.0, 8900.0, 97):
        a, b, c = whole.at(t), pieces.at(t), jumbled.at(t)
        check(close(a[0], b[0]) and close(a[1], b[1]), "a path in pieces gives the poses of a whole one")
        check(close(a[0], c[0], 1e-6) and close(a[1], c[1], 1e-6), "and so does one out of order")
    check(pieces.at(9500.0) is None and pieces.last == rows[-1][0], "past its end there is no pose yet")
    check(PoseHistory().at(10.0) is None, "nor with no path at all")


class Upstream:
    """Stands in for the training server: notes what it is sent, answers as told."""

    def __init__(self):
        self.started, self.views = [], []
        self.answer = {"ok": True}
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/start":
                    upstream.started.append(body)
                    reply = {"ok": True}
                else:
                    upstream.views.append(body)
                    reply = {"added": len(body.get("views", [])), **upstream.answer}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = ("127.0.0.1", self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def topup(folder: Path):
    """A scan of ten moments is finished; six more moments follow, then the path."""
    webxr_scan.CAPTURES, webxr_scan.SCENES = folder / "captures", folder / "scenes"
    upstream = Upstream()
    scans = Scans(*upstream.address, ssh_host="", remote_dir="")
    scan_id = "scan-check"
    intrinsics = {"left": {"fx": 868.0, "fy": 869.5, "cx": 644.3, "cy": 477.1},
                  "right": {"fx": 866.2, "fy": 867.9, "cx": 636.8, "cy": 482.6}}

    def send(n: int):
        for side in ("left", "right"):
            scans.add_frame(scan_id, side, n, n * 450.0, 1280, 960, f"{side} {n}".encode(), intrinsics[side])

    frames = webxr_scan.CAPTURES / scan_id / "frames"
    for head in ([0.0] * 6, [0.0, 1.5, 0.0, 0.0, 0.0, float("nan"), 1.0]):
        try:
            scans.add_frame(scan_id, "left", 0, 0.0, 1280, 960, b"left 0", intrinsics["left"], head)
            check(False, "a photo with a bad head pose is refused")
        except ValueError:
            pass
    check(not (frames / "left_0000.jpg").exists() and not (frames.parent / "frames.jsonl").exists()
          and scans.report() == {"state": "idle"}, "a refused photo leaves nothing behind")
    for n in range(10):
        send(n)  # with it the photo that was refused, now as it should be
    check(scans.report() == {"id": scan_id, "state": "receiving", "frames": 20}, "a scan's photos are counted")
    check((frames / "left_0000.jpg").read_bytes() == b"left 0", "the refused photo, sent again, is taken")
    try:
        scans.add_frame(scan_id, "left", 0, 0.0, 1280, 960, b"again", intrinsics["left"])
        check(False, "a photo sent twice is refused the second time")
    except ValueError:
        check((frames / "left_0000.jpg").read_bytes() == b"left 0", "a photo sent twice is kept as it first came")
    scans.finish(scan_id, path_rows(-200.0, 10 * 450.0), {"steps": 3000, "topup": True})
    deadline = time.time() + 20
    while scans.status.get("state") not in ("training", "error") and time.time() < deadline:
        time.sleep(0.05)
    check(scans.status.get("state") == "training", f"the scan is built and started: {scans.status}")
    check(upstream.started == [{"scene": scan_id, "max_steps": 3000, "record": False, "grow": True}],
          "and the run is asked to take more photos")
    check(scans.report()["topup"] == {"open": True, "added": 0, "waiting": 0, "dropped": 0, "reason": "", "with_depth": 0},
          "which the scan's status says")

    # Six more moments. Their photos come before the path does: they wait.
    for n in range(10, 16):
        send(n)
    check(scans.report()["state"] == "training" and scans.report()["topup"]["waiting"] == 12,
          "photos after the scan wait for the path, and the scan stays 'training'")
    check(not upstream.views, "nothing is passed on without a pose")

    # The path arrives in pieces of a second. Each piece releases the photos it reaches.
    end = 10 * 450.0
    passed = []
    while end < 16 * 450.0 + 400.0:
        found = scans.add_path(scan_id, path_rows(end, end + 1000.0))
        end += 1000.0
        passed.append(found["added"])
    # (What is reported is how many have been passed on so far.)
    check(0 < passed[0] < 12 and passed == sorted(passed) and passed[-1] == 12 and found["waiting"] == 0,
          f"each piece of path releases the photos it reaches: {passed}")
    views = [view for body in upstream.views for view in body["views"]]
    check(all(body["scene"] == scan_id for body in upstream.views) and len(views) == 12,
          "they are passed on for the scan that is training")

    # Each has the pose the scan would have given it, had it been part of the scan.
    whole = PoseHistory(path_rows(-200.0, 20 * 450.0))
    for view in views:
        side, n = view["name"][:-4].split("_")
        lens = Lens(scans.calibration[side], 1280, 960, intrinsics[side])
        R, C = lens.pose(*whole.at(int(n) * 450.0 - scans.latency_ms))
        check(close(np.array(view["R"]).reshape(3, 3), R, 1e-6) and close(view["C"], C, 1e-6),
              "a photo's pose is what the scan would have given it")
        check((view["fx"], view["cy"]) == (intrinsics[side]["fx"], intrinsics[side]["cy"]),
              "with its lens's intrinsics")
        copy = webxr_scan.SCENES / scan_id / "more" / view["name"]
        check(copy.read_bytes() == f"{side} {int(n)}".encode(), "and its file is where the trainer reads it")

    # Kept with the scan too: building the workspace again takes all sixteen moments.
    summary = webxr_scan.build_workspace(webxr_scan.CAPTURES / scan_id, folder / "again",
                                         scans.calibration, scans.latency_ms)
    check(summary["frames"] == 32 and summary["dropped"] == 0, "the scan built again has every photo")
    check(summary["lens_pose"] == "calibration file", "a scan sent without lens poses uses the calibration file")
    check(summary["points_from"] == "random" and summary["points"] == 40000 and summary["points_sensed"] == 0,
          "and, having brought no depth, its first points by guess")
    # A photo taken where the path has a gap is dropped; one the path never reaches waits.
    send(30)
    scans.add_path(scan_id, path_rows(30 * 450.0 + 300.0, 30 * 450.0 + 900.0))
    report = scans.report()["topup"]
    check(report["dropped"] == 2 and report["added"] == 12, f"a photo in a gap of the path is dropped: {report}")
    send(40)
    check(scans.add_path(scan_id, [])["waiting"] == 2, "a photo ahead of the path waits")

    # The run can hold no more: the top-up closes, and says why.
    upstream.answer = {"ok": True, "full": True}
    found = scans.add_path(scan_id, path_rows(40 * 450.0 - 300.0, 40 * 450.0 + 300.0))
    check(not found["open"] and found["added"] == 14 and "all the photos" in found["reason"],
          f"a full run closes the top-up: {found}")
    send(41)
    scans.add_path(scan_id, path_rows(41 * 450.0 - 300.0, 41 * 450.0 + 300.0))
    check(len([v for body in upstream.views for v in body["views"]]) == 14, "after which nothing more is passed on")

    # A scan that did not ask for it is as before: no top-up, no 'grow'.
    other = "scan-plain"
    for n in range(10):
        for side in ("left", "right"):
            scans.add_frame(other, side, n, n * 450.0, 1280, 960, b"x", intrinsics[side])
    scans.finish(other, path_rows(-200.0, 10 * 450.0), {"steps": 2000})
    deadline = time.time() + 20
    while (scans.status.get("id") != other or scans.status.get("state") not in ("training", "error")) \
            and time.time() < deadline:
        time.sleep(0.05)
    check(upstream.started[-1] == {"scene": other, "max_steps": 2000, "record": False},
          "a scan that asks for nothing new is started as before")
    check("topup" not in scans.report() and not scans.add_path(other, [])["open"],
          "and takes no more photos")
    upstream.server.shutdown()


def sensor(folder: Path):
    """A scan that brings what the headset's depth sensor measured: at every moment, a
    wall 2 m in front of the left camera."""
    grid_u, grid_v = [a.ravel() for a in np.meshgrid(np.linspace(12, 628, 40), np.linspace(12, 628, 40))]
    left = unsensed(grid_u, grid_v, np.array([100.0, 300.0]), np.array([100.0, 300.0]), 16.0)
    check(left.sum() == 1600 - 7 and not left[(np.abs(grid_u - 100) < 10) & (np.abs(grid_v - 100) < 10)].any(),
          "the two cameras are left the points of a photo the depth sensor says nothing near")
    check(unsensed(grid_u, grid_v, np.zeros(0), np.zeros(0), 16.0).all(), "which is all of them with no depth")

    webxr_scan.CAPTURES, webxr_scan.SCENES = folder / "captures", folder / "scenes"
    upstream = Upstream()
    scans = Scans(*upstream.address, ssh_host="", remote_dir="")
    scan_id = "scan-depth"
    intrinsics = {"left": {"fx": 868.0, "fy": 869.5, "cx": 644.3, "cy": 477.1},
                  "right": {"fx": 866.2, "fy": 867.9, "cx": 636.8, "cy": 482.6}}
    whole = PoseHistory(path_rows(-200.0, 20 * 450.0))
    lens = Lens(scans.calibration["left"], 1280, 960, intrinsics["left"])
    rng = np.random.default_rng(5)

    def camera_at(n: int):
        return lens.pose(*whole.at(n * 450.0 - scans.latency_ms))

    def wall(n: int):
        """600 points of the wall as the headset sends them, and as the camera sees them."""
        R, C = camera_at(n)
        seen = np.column_stack([rng.uniform(-0.8, 0.8, 600), rng.uniform(-0.6, 0.6, 600), np.full(600, 2.0)])
        return ((C + seen @ R.T) @ webxr_scan.FLIP).astype(np.float32).tobytes(), seen

    def send(n: int, depth: bool = True):
        for side in ("left", "right"):
            scans.add_frame(scan_id, side, n, n * 450.0, 1280, 960, f"{side} {n}".encode(), intrinsics[side])
        if depth:
            data, seen = wall(n)
            scans.add_depth(scan_id, n * 450.0, data)
            return seen

    for bad in (b"", b"12345"):
        try:
            scans.add_depth(scan_id, 0.0, bad)
            check(False, "a depth capture that is not points is refused")
        except ValueError:
            pass
    seen = [send(n) for n in range(10)]
    scan_dir = webxr_scan.CAPTURES / scan_id
    scans.add_depth(scan_id, 3 * 450.0, wall(3)[0])  # one sent twice, a try that seemed lost
    captures = webxr_scan.read_depth(scan_dir)
    check([t for t, _ in captures] == [n * 450.0 for n in range(10)] and all(len(points) == 600 for _, points in captures),
          "depth captures are kept with the scan, each once")
    check(len(webxr_scan.read_depth(scan_dir, 4 * 450.0)) == 4, "up to a moment, those from before it")
    check(webxr_scan.capture_near(captures, 450.0 + 100.0) is captures[1][1]
          and webxr_scan.capture_near(captures, 30 * 450.0) is None and webxr_scan.capture_near([], 0.0) is None,
          "a photo's capture is the one taken with it, and none if none was")
    R, C = camera_at(3)
    u, v, z, which = webxr_scan.depth_in_photo(captures[3][1], lens, R, C, 4.0)
    check(len(z) == 600 and close(z, 2.0, 1e-4) and close(u, lens.fx * seen[3][:, 0] / 2.0 + lens.cx, 0.05)
          and close(v, lens.fy * seen[3][:, 1] / 2.0 + lens.cy, 0.05),
          "its points are where they are in the photo, as far off as they are")
    check(len(webxr_scan.depth_in_photo(captures[3][1], lens, R, C, 1.5)[2]) == 0,
          "and none is taken from past the sensor's reach")

    scans.finish(scan_id, path_rows(-200.0, 10 * 450.0), {"steps": 3000, "topup": True})
    deadline = time.time() + 20
    while scans.status.get("state") not in ("training", "error") and time.time() < deadline:
        time.sleep(0.05)
    check(scans.status.get("state") == "training", f"a scan with depth is built and started: {scans.status}")
    summary = json.loads((webxr_scan.SCENES / scan_id / "quest_capture.json").read_text())
    check(summary["points_from"] == "depth sensor" and summary["points"] == 40000 and summary["depth_captures"] == 10
          and 3000 < summary["points_sensed"] <= 6000,
          f"its first points are where the sensor measured the wall, and guesses for the rest: {summary}")

    # Four more moments, each with its depth: the photos are passed on with how far off
    # things are in them.
    seen += [send(n) for n in range(10, 14)]
    found = scans.add_path(scan_id, path_rows(10 * 450.0, 14 * 450.0 + 400.0))
    views = {view["name"]: view for body in upstream.views for view in body["views"]}
    check(found["added"] == 8 and found["with_depth"] == 8 and len(views) == 8, f"photos added bring their depth: {found}")
    for n in range(10, 14):
        told = np.array(views[f"left_{n:04d}.jpg"]["depth"]).reshape(-1, 3)
        check(len(told) == 600 and close(told[:, 2], 2.0, 2e-3)
              and close(told[:, 0], lens.fx * seen[n][:, 0] / 2.0 + lens.cx, 0.1),
              "as columns, rows and distances in the photo")
        check(len(views[f"right_{n:04d}.jpg"]["depth"]) > 1500, "the other camera's photo too")

    # A photo whose capture has not come yet waits a moment for it, and goes without it
    # if it never comes.
    send(14, depth=False)
    found = scans.add_path(scan_id, path_rows(14 * 450.0 + 400.0, 15 * 450.0))
    check(found["added"] == 8 and found["waiting"] == 2, f"a photo waits for its depth: {found}")
    scans.add_depth(scan_id, 14 * 450.0, wall(14)[0])
    found = scans.add_path(scan_id, [])
    check(found["added"] == 10 and found["with_depth"] == 10 and found["waiting"] == 0, f"and goes when it has come: {found}")
    send(15, depth=False)
    scans.add_path(scan_id, path_rows(15 * 450.0, 16 * 450.0))
    scans.topup.waiting = [(record, came - 3.0) for record, came in scans.topup.waiting]  # three seconds on
    found = scans.add_path(scan_id, [])
    check(found["added"] == 12 and found["with_depth"] == 10, f"or, with none coming, without: {found}")
    last = [view for body in upstream.views for view in body["views"]][-1]
    check("depth" not in last, "a photo with no capture near it brings no distances")

    # Built again without the sensor: as a scan that brought no depth.
    summary = webxr_scan.build_workspace(scan_dir, folder / "without", scans.calibration, scans.latency_ms, depth=False)
    check(summary["points_from"] == "random" and summary["points_sensed"] == 0 and summary["depth_captures"] == 0,
          "a scan built again with its depth left out starts by guess")
    summary = webxr_scan.build_workspace(scan_dir, folder / "scan-only", scans.calibration, scans.latency_ms,
                                         until_ms=10 * 450.0 - 100.0)
    check(summary["frames"] == 20 and summary["depth_captures"] == 10, "and the scan as it was finished has its own ten captures")
    with open(scan_dir / "depth.bin", "ab") as f:  # the last capture cut short, by a lost connection
        f.write(struct.pack("<dI", 99.0, 600) + b"\0" * 100)
    check(len(webxr_scan.read_depth(scan_dir)) == 15, "a capture cut short is left out")
    upstream.server.shutdown()


def lens_pose(folder: Path):
    """Where a camera sits in the head: the headset's own numbers, when it sends them."""
    webxr_scan.CAPTURES, webxr_scan.SCENES = folder / "captures-lens", folder / "scenes-lens"
    scans = Scans("127.0.0.1", 9, ssh_host="", remote_dir="")
    intrinsics = {"fx": 868.0, "fy": 869.5, "cx": 644.3, "cy": 477.1}
    filed = scans.calibration["left"]
    for bad in (([0.0, 0.0], filed["rotation"]), (filed["translation"], [0.0, 0.0, 0.0, 0.5]),
                ([0.3, 0.0, 0.0], filed["rotation"]), ([float("nan"), 0.0, 0.0], filed["rotation"]),
                (filed["translation"], [1.0, 0.0, 0.0])):
        try:
            webxr_scan.checked_pose(*bad)
            check(False, "a lens pose that cannot be one is refused")
        except ValueError:
            check(True, "a lens pose that cannot be one is refused")
    same = webxr_scan.checked_pose([str(value) for value in filed["translation"]],
                                   [str(value) for value in filed["rotation"]])
    plain, sent = Lens(filed, 1280, 960, intrinsics), Lens(filed, 1280, 960, intrinsics, same)
    check(close(plain.R_head, sent.R_head, 1e-12) and close(plain.t_head, sent.t_head, 1e-12),
          "the numbers of the calibration file, sent by a headset, give the same camera")
    check(plain.pose_from == "calibration file" and sent.pose_from == "headset", "and each says where its pose is from")
    # Another headset: its camera 3 mm further out and turned two degrees more.
    half = math.radians(2.0) / 2
    turn = np.array([0.0, math.sin(half), 0.0, math.cos(half)])
    x, y, z, w = filed["rotation"]
    a, b, c, d = turn
    turned = [w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d,
              w * d - x * a - y * b - z * c]
    moved = [filed["translation"][0] - 0.003, *filed["translation"][1:]]
    other = Lens(filed, 1280, 960, intrinsics, webxr_scan.checked_pose(moved, turned))
    head = (np.eye(3), np.array([0.2, 1.5, -0.4]))
    (R0, C0), (R1, C1) = plain.pose(*head), other.pose(*head)
    check(close(np.linalg.norm(C1 - C0), 0.003, 1e-9), "another headset's camera is where that headset says")
    angle = math.degrees(math.acos(min(1.0, (np.trace(R0.T @ R1) - 1) / 2)))
    check(close(angle, 2.0, 1e-6), "and looks where it says")
    scans.add_frame("scan-lens", "left", 0, 0.0, 1280, 960, b"x", intrinsics, None, same)
    scans.add_frame("scan-lens", "left", 1, 450.0, 1280, 960, b"x", intrinsics)
    records = [json.loads(line) for line in
               (webxr_scan.CAPTURES / "scan-lens" / "frames.jsonl").read_text().splitlines()]
    check(webxr_scan.sent_pose(records[0]) == same and webxr_scan.sent_pose(records[1]) is None,
          "a photo is kept with the lens pose it came with, or with none")
    check(webxr_scan.first_points({"points_from": "random", "lens_pose": "headset"})["lens_pose"] == "headset",
          "and the scan's status says which was used")


def numbering(folder: Path):
    """A sender that counts each camera's photos by itself, as app 2.1 did: three moments
    as they should come, then the right camera has a photo the left has not, and from
    there on every right photo comes under a number one higher than its twin's."""
    webxr_scan.CAPTURES, webxr_scan.SCENES = folder / "numbering" / "captures", folder / "numbering" / "scenes"
    scans = Scans("127.0.0.1", 9, ssh_host="", remote_dir="")
    scan_id = "scan-numbers"
    intrinsics = {"fx": 868.0, "fy": 869.5, "cx": 644.3, "cy": 477.1}

    def send(side: str, n: int, t: float):
        scans.add_frame(scan_id, side, n, t, 1280, 960, f"{side} {t}".encode(), intrinsics)

    for n in range(3):
        send("left", n, n * 450.0)
        send("right", n, n * 450.0 + 1.0)
    send("right", 3, 3 * 450.0 + 1.0)  # the right camera alone
    for n in range(3, 7):
        send("left", n, (n + 1) * 450.0)
        send("right", n + 1, (n + 1) * 450.0 + 1.0)
    scan = webxr_scan.CAPTURES / scan_id
    records = [json.loads(line) for line in (scan / "frames.jsonl").read_text().splitlines()]
    under = {}
    for record in records:
        under.setdefault(record["n"], []).append(record)
    pairs = [both for both in under.values() if len(both) == 2]
    alone = [one[0] for one in under.values() if len(one) == 1]
    check(len(records) == 15 and len(pairs) == 7 and all(abs(a["t"] - b["t"]) <= 5.0 and a["side"] != b["side"] for a, b in pairs),
          "the two photos kept under one number are the two of one moment")
    check(len(alone) == 1 and alone[0]["side"] == "right" and alone[0]["t"] == 3 * 450.0 + 1.0,
          "a photo without its twin has a number to itself")
    check(all((scan / "frames" / f"{r['side']}_{r['n']:04d}.jpg").read_bytes() == f"{r['side']} {r['t']}".encode()
              for r in records), "and each picture is under the number its line says")
    check(sum("sent_as" in r for r in records) > 0 and all(r.get("sent_as", r["n"]) is not None for r in records),
          "the number a photo came with is kept when it was given another")
    try:
        send("left", 6, 7 * 450.0)
        check(False, "a photo sent again is refused though its number was changed")
    except ValueError:
        check(len((scan / "frames.jsonl").read_text().splitlines()) == 15, "a photo sent again is refused though its number was changed")
    again = Scans("127.0.0.1", 9, ssh_host="", remote_dir="")  # the server started again in the middle of a scan
    again.add_frame(scan_id, "left", 7, 8 * 450.0, 1280, 960, b"left 3600.0", intrinsics)
    again.add_frame(scan_id, "right", 8, 8 * 450.0 + 1.0, 1280, 960, b"right 3601.0", intrinsics)
    last = [json.loads(line) for line in (scan / "frames.jsonl").read_text().splitlines()][-2:]
    check(last[0]["n"] == last[1]["n"] and last[0]["n"] not in under,
          "and so it is for photos that come after the server has been started again")


def page(folder: Path):
    """The backend's own page: what the headset is taken to be doing (dashboard.Headset),
    and how the page is opened and asked (dev_proxy: /login/once, /login?once=, /dash/state)."""
    import urllib.error
    import urllib.request
    check(dashboard.kind_of("/scan/frame?id=a&side=left") == "photo" and dashboard.kind_of("/api/stream?id=1") == "stream"
          and dashboard.kind_of("/scan/photo?id=a") == "" and dashboard.kind_of("/dashboard.html") == "",
          "which requests are a headset's is told by their paths")

    clock = [1000.0]
    headset = dashboard.Headset(now=lambda: clock[0])
    idle, receiving, training = {"state": "idle"}, {"state": "receiving"}, {"state": "training"}
    check(headset.doing(idle, "idle") == "away" and headset.report()["seen"] is None, "a headset never heard from is away")
    headset.note("/api/status")
    check(headset.doing(idle, "idle") == "idle", "one that asks how things are is there, and idle")
    headset.note("/scan/frame?id=scan-a&side=left&n=0")
    headset.photo("scan-a", 450.0, [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0])
    check(headset.doing(receiving, "idle") == "scanning" and headset.report()["photos"] == 1, "one that sends photos is scanning")
    clock[0] += 8.0
    headset.note("/scan/status")
    check(headset.doing(receiving, "idle") == "paused", "with no photo for some seconds the scan is paused")
    for state in ("building", "starting"):
        check(headset.doing({"state": state}, "loading") == "handed", f"a finished scan that is {state} is handed over")
    headset.note("/scan/frame?id=scan-a&side=left&n=1")
    check(headset.doing(training, "training") == "walking", "photos sent while its scan trains: walking on")
    clock[0] += 8.0
    headset.note("/api/status")
    check(headset.doing(training, "training") == "idle", "no photos and no frames coming: idle")
    headset.stream(+1)
    check(headset.doing(training, "training") == "watching" and headset.doing(training, "done") == "watching",
          "with the scene's frames coming it is watching")
    headset.stream(-1)
    headset.stream(-1)
    check(headset.report()["streams"] == 0, "streams that close are not counted below none")
    clock[0] += 20.0
    check(headset.doing(training, "training") == "away" and headset.report()["seen"] == 20.0,
          "and nothing for a quarter of a minute: away")

    headset.path([[1000.0 + 14 * k, 0.1 * k, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0] for k in range(41)])
    poses = headset.report()["poses"]
    check(poses[0][0] == 450.0 and poses[-1][0] == 1560.0 and len(poses) == 12, "of a piece of the path every fourth pose is kept, and its last")
    check([row[0] for row in headset.report(after_ms=1504.0)["poses"]] == [1560.0], "the page is given the poses newer than those it has")
    headset.path([[600000.0, 0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]])
    headset.path([[20.0, 0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]])
    check([row[0] for row in headset.report(after_ms=600000.0)["poses"]] == [20.0],
          "a headset whose clock has started again starts the path again, for a page that has the old one too")
    headset.log(json.dumps({"at": 1, "lines": ["paired with https://computer.example.ts.net/x as told",
                                               "[darkroom] picture clock: 28 ms", "no answer from computer.example.ts.net:443"]}).encode())
    headset.log(b"not json")
    lines = [line for _, line in headset.report()["log"]]
    check(lines == ["paired with <address> as told", "picture clock: 28 ms", "no answer from <address>"],
          f"an address in the headset's log is not shown: {lines}")

    keys = dashboard.Once(life_s=30.0, now=lambda: clock[0])
    key = keys.make()
    check(keys.take(key) and not keys.take(key) and not keys.take("") and not keys.take("x"), "a key opens the page once")
    late = keys.make()
    clock[0] += 31.0
    check(not keys.take(late), "and not after half a minute")

    captures = folder / "captures"
    scan = captures / "scan-page"
    (scan / "frames").mkdir(parents=True)
    (scan / "frames.jsonl").write_text("".join(json.dumps({"side": side, "n": n, "t": 450.0 * n}) + "\n"
                                                for n in range(9) for side in ("left", "right")))
    check(dashboard.scan_folder(captures, "scan-page") == scan and dashboard.scan_folder(captures, "scan-page-walk") == scan
          and dashboard.scan_folder(captures, "scan-none") is None and dashboard.scan_folder(captures, "../x") is None,
          "a scan's photos are found under its name, also when it is trained again")
    found = dashboard.Photos().of(scan)
    check(found["count"] == 18 and len(found["latest"]) == 12 and found["latest"][-1]["name"] == "right_0008.jpg"
          and dashboard.Photos().of(None)["count"] == 0, "its newest photos are named, and how many there are")

    # The proxy itself, with an access token set and a training server that says nothing.
    webxr_scan.CAPTURES, webxr_scan.SCENES = captures, folder / "scenes"
    upstream = Upstream()
    scans = Scans(*upstream.address, ssh_host="", remote_dir="")
    secret = "a-token-for-the-check"
    seen = dashboard.Headset()
    server = ThreadingHTTPServer(("127.0.0.1", 0), dev_proxy.make_handler(
        *upstream.address, None, scans, dev_proxy.Mirror(), secret, seen))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    def ask(path, headers=None, data=None):
        request = urllib.request.Request(base + path, data=data, headers=headers or {})
        try:
            with urllib.request.build_opener(Stay).open(request, timeout=10) as reply:
                return reply.status, reply.headers, reply.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read()

    bearer = {"Authorization": "Bearer " + secret}
    check(ask("/dash/state")[0] == 401 and ask("/login/once", data=b"")[0] == 401
          and ask("/dashboard.html")[0] == 401, "without the token nothing of the page is given")
    status, _, body = ask("/dash/state", {**bearer, "X-Darkroom-Page": "1"})
    state = json.loads(body)
    check(status == 200 and state["headset"]["doing"] == "away" and state["headset"]["seen"] is None
          and state["training"] == {"state": "offline"} and state["scan"] == {"state": "idle"},
          "the page is told all in one answer, and its own asking is not the headset's")
    ask("/scan/status", {**bearer, "User-Agent": "darkroom-backend"})
    check(seen.report()["seen"] is None, "nor is the asking of the program that started the servers")
    ask("/scan/status", bearer)
    state = json.loads(ask("/dash/state", {**bearer, "X-Darkroom-Page": "1"})[2])
    check(state["headset"]["doing"] == "idle" and state["headset"]["sent"]["poll"]["count"] == 1,
          "a headset that asks is seen")
    status, _, body = ask("/login/once", bearer, b"")
    key = json.loads(body)["key"]
    status, headers, _ = ask(f"/login?once={key}")
    cookie = headers.get("Set-Cookie", "")
    check(status == 303 and headers.get("Location") == "/dashboard.html" and cookie.startswith(f"{dev_proxy.COOKIE}={secret};")
          and "HttpOnly" in cookie and key != secret, "a key opens the page in a browser, which gets the cookie")
    check(ask(f"/login?once={key}")[0] == 401 and ask("/login?once=")[0] == 401 and ask("/login")[0] == 401,
          "the same key does not open it again, and no key opens nothing")
    status, _, body = ask("/dashboard.html", {"Cookie": cookie.split(";")[0]})
    check(status == 200 and b"dashboard.js" in body and ask("/dashboard", {"Cookie": cookie.split(";")[0]})[0] == 200,
          "with the cookie the page is served")
    server.shutdown()


def main():
    schedule()
    sampler()
    split()
    camera()
    seeds()
    shortlist()
    history()
    folder = Path(tempfile.mkdtemp(prefix="growth-check-"))
    try:
        topup(folder)
        numbering(folder)
        sensor(folder)
        lens_pose(folder)
        page(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"growth check: {checks} checks passed")


if __name__ == "__main__":
    main()
