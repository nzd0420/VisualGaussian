#!/usr/bin/env python3
"""Do the poses a scan's photos were given agree with what the pictures themselves say?

    python3 scripts/pose_check.py scan-142047 --latencies 15,0,30,45,60,80

For pairs of photos that see the same things, the turn between the two cameras is worked
out from matched features (an essential matrix, which needs no pose) and set beside the
turn their poses give. The poses are asked of the backend at several latencies (how long
before its timestamp a photo was taken), the scan's own photos and those added while it
trained each at their own: the latency at which they disagree least is the one the
photos were really taken with, and what is left is how far out the poses are.

On a real walk of December 2026 this showed the scan's photos within half a degree at 0
to 15 ms, and those added 1.6 degrees out at 15 ms and 0.9 at 45 to 60: their poses were
noted some 40 ms late, which is what made the scene come apart as it grew.

A scan made with app 1.8 (December 2026), whose photos bring the head with them, showed
them no nearer than the path gave (0.83 against 0.85 degrees between photos added, on
the same pairs), and with --apart what is left: two photos taken within 5 s of each other
are 0.6 degrees out, two taken 8 minutes apart 1.2, either way. That is the headset's own
drift over a walk, which no moment mends.

Needs numpy and opencv (with SIFT; 4.11 was used, 5.1's findEssentialMat fails on these). The backend's address and token are read from
scripts/local.env (BACKEND_URL, ACCESS_TOKEN) or the environment.
"""
import argparse, json, os, sys, tempfile, urllib.request
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("scan", help="the scan's id, e.g. scan-142047")
parser.add_argument("--latencies", default="15,0,30,45,60,80,100", help="in ms, the first is the one pairs are chosen by")
parser.add_argument("--pairs", type=int, default=40, help="pairs of each kind to try")
parser.add_argument("--track", action="store_true",
                    help="pair every photo with the head's path, also those that came with the head "
                         "at their own moment (app 1.8 on), which a latency does nothing to")
parser.add_argument("--apart", action="store_true",
                    help="group the pairs by how long apart the two photos were taken instead (at the "
                         "first latency): what grows with that is the headset's drift, not a photo's moment")
args = parser.parse_args()
env = Path(__file__).with_name("local.env")
if env.exists():
    for line in env.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() in ("BACKEND_URL", "ACCESS_TOKEN") and key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip().strip('"')
scan, lats, most = args.scan, [float(x) for x in args.latencies.split(",")], args.pairs
kept = Path(tempfile.gettempdir()) / "darkroom-pose-check" / scan
kept.mkdir(parents=True, exist_ok=True)

def fetch(path):
    request = urllib.request.Request(os.environ["BACKEND_URL"] + path, headers={"Authorization": "Bearer " + os.environ["ACCESS_TOKEN"]})
    for _ in range(5):
        try:
            return urllib.request.urlopen(request, timeout=60).read()
        except Exception:
            pass
    raise SystemExit("no answer")

sets = {L: json.loads(fetch(f"/scan/photos?id={scan}&latency_ms={L}" + ("&track=1" if args.track else "")))
        for L in lats}
base = sets[lats[0]]
names = [p["name"] for p in base["photos"]]
for L in lats:  # a latency can lose a photo at the ends: keep those all have
    have = {p["name"] for p in sets[L]["photos"]}
    names = [n for n in names if n in have]
f = 512 / np.tan(np.radians(base["fov"]) / 2)
K = np.array([[f, 0, 512], [0, f, 512], [0, 0, 1.0]])

def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
FLIP = np.diag([1.0, -1.0, -1.0])
poses = {}
for L in lats:
    by = {p["name"]: p for p in sets[L]["photos"]}
    poses[L] = ([rot(by[n]["q"]) @ FLIP for n in names], [np.array(by[n]["p"]) for n in names])
# The scan's own photos end where its path does (GET /scan/poses is that path).
ended = max(row[0] for row in json.loads(fetch(f"/scan/poses?id={scan}")))
times = {p["name"]: p["t"] for p in base["photos"]}
added = [times[n] - lats[0] >= ended for n in names]
print(f"{len(names)} photos of the left camera: {added.count(False)} of the scan, {added.count(True)} added while it trained", flush=True)

def image(name):
    path = str(kept / name)
    if not os.path.exists(path):
        open(path, "wb").write(fetch(f"/scan/photo?id={scan}&name={name}"))
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

sift = cv2.SIFT_create(3000); cache = {}
def features(i):
    if i not in cache:
        cache[i] = sift.detectAndCompute(image(names[i]), None)
    return cache[i]

def seen(i, j):
    (ka, da), (kb, db) = features(i), features(j)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 60:
        return None
    a = np.float32([ka[m.queryIdx].pt for m in good]); b = np.float32([kb[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    inl, Re, te, mask = cv2.recoverPose(E, a, b, K, mask=mask)
    return Re if inl >= 50 else None

R0, C0 = poses[lats[0]]
rng = np.random.default_rng(1)
if args.apart:
    spans = [(0, 5), (5, 20), (20, 60), (60, 180), (180, 480), (480, 1e9)]
    near = {span: [] for span in spans}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            apart = np.linalg.norm(C0[i] - C0[j]); facing = np.degrees(np.arccos(np.clip(R0[i][:, 2] @ R0[j][:, 2], -1, 1)))
            if 0.1 < apart < 1.0 and facing < 30 and j - i > 3:
                seconds = abs(times[names[j]] - times[names[i]]) / 1000
                near[next(span for span in spans if span[0] <= seconds < span[1])].append((i, j))
    print("taken how long apart: pairs matched, then the median degrees poses and pictures disagree by (and three quarters within)")
    for span, some in near.items():
        out = []
        for k in rng.permutation(len(some))[: most * 3]:
            i, j = some[k]
            Re = seen(i, j)
            if Re is not None:
                out.append(float(np.degrees(np.arccos(np.clip((np.trace(Re @ (R0[j].T @ R0[i]).T) - 1) / 2, -1, 1)))))
            if len(out) >= most:
                break
        label = f"{span[0]:g} to {span[1]:g} s" if span[1] < 1e9 else f"over {span[0]:g} s"
        print(f"  {label}: {len(out)} of {len(some)}" + (f", {np.median(out):.2f} ({np.percentile(out, 75):.2f})" if out else ""), flush=True)
    sys.exit(0)
pairs = {"scan-scan": [], "scan-added": [], "added-added": []}
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        apart = np.linalg.norm(C0[i] - C0[j]); facing = np.degrees(np.arccos(np.clip(R0[i][:, 2] @ R0[j][:, 2], -1, 1)))
        if 0.1 < apart < 1.0 and facing < 30 and j - i > 3:
            pairs["scan-scan" if not added[j] else "added-added" if added[i] else "scan-added"].append((i, j))
found = {}
for kind, some in pairs.items():
    got = []
    for k in rng.permutation(len(some))[: most * 3]:
        i, j = some[k]
        Re = seen(i, j)
        if Re is not None:
            got.append((i, j, Re))
        if len(got) >= most:
            break
    found[kind] = got
    print(f"{kind}: {len(got)} pairs matched of {len(some)}", flush=True)

def angle(Ra):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra) - 1) / 2, -1, 1))))
def off(kind, Ls, La):
    out = []
    for i, j, Re in found[kind]:
        Ri = poses[La if added[i] else Ls][0][i]; Rj = poses[La if added[j] else Ls][0][j]
        out.append(angle(Re @ (Rj.T @ Ri).T))
    return np.array(out)
print("the scan's own photos, by latency:  " + "  ".join(f"{L:g} ms: {np.median(off('scan-scan', L, L)):.2f}" for L in lats))
best = min(lats, key=lambda L: np.median(off("scan-scan", L, L)))
print(f"(median degrees by which poses and pictures disagree; the scan at its best, {best:g} ms, from here on)")
for kind in ("added-added", "scan-added"):
    print(f"{kind}, by the latency of the photos added:  " + "  ".join(f"{L:g} ms: {np.median(off(kind, best, L)):.2f}" for L in lats))
    print(f"   three quarters of the pairs within:  " + "  ".join(f"{L:g}: {np.percentile(off(kind, best, L), 75):.2f}" for L in lats))
