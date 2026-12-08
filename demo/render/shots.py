#!/usr/bin/env python3
"""Shots of a scan and its training for a demo video, drawn on this computer.

    python demo/render/shots.py scan-235837 --shots scan,pipeline,form,sharpen,grow,toggle
    python demo/render/shots.py scan-235837 --shots grow --stills 8     # a sheet of 8 frames, to choose a view by
    python demo/render/shots.py scan-013253 --cover 100,300,1000,3000 --at 30 --size 3000x2000   # a still, see below

Each shot is written to demo/out/<scan>/<nn>-<name>.mp4. What a shot shows, where its
camera goes and how the training step advances over it is its function below; the
frames are drawn by shots.html in a headless Chrome with the viewer's own renderer, one
at a time, each only once its Gaussians are sorted for the camera.

    scan      the scan as its wearer saw it: its own photos one after another, and the
              markers of those taken before
    pipeline  the wearer looks on: the room goes dark, the first Gaussians appear and move
    form      the scan's look around the room again, while noise becomes the room
    sharpen   another stretch of it, past furniture getting sharper
    grow      walking on out of the scanned room: fog ahead at first, then the hallway and
              the kitchen coming up along the way
    toggle    walking past where photos were taken: the photos and the reconstruction in turn

All are seen from the left camera as the head carried it: the head's recorded path
(GET /scan/poses?id=<scan>&all=1), or the photos' own poses where photos are shown. The
training is not in step with the walking: a shot goes through thousands of steps in the
seconds the head took to turn. `grow` starts in step, at the step the training had
reached when the head was there, and runs ahead from that.

--cover writes demo/out/<scan>/cover.png instead: one view, from where photo --at was
taken (held level, turned --turn degrees to the left), cut into upright strips, each strip
the training at one of the steps given and the widest, on the right, at its last step,
with the steps written under them and --title over them. It needs only walk.lspl.

It reads, in demo/renders/<scan>/ (not tracked):

    photos.json   GET /scan/photos?id=<scan>            the left camera's photos, with poses
    path.json     GET /scan/poses?id=<scan>             the scan's own head path (where it ends)
    head.json     GET /scan/poses?id=<scan>&all=1       the head's path, the walk after the scan included
    photos/       GET /scan/photo?id=<scan>&name=...    the photos themselves
    form.lspl     a recording of the first steps, a frame every 10 steps
    walk.lspl     a recording of the whole walk, a frame every 50 steps
    walk.json     GET /api/status when that run was done (how many photos it had at which step)

The recordings are GET /api/recording/<name> of runs started with "record": true (see
README.md, "Train a scan again"). Needs numpy, opencv, playwright (it drives the Chrome
installed on this computer) and imageio-ffmpeg.
"""
import argparse, base64, functools, http.server, json, math, subprocess, sys, threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("scan")
parser.add_argument("--shots", default="scan,pipeline,form,sharpen,grow,toggle")
parser.add_argument("--size", default="1920x1080")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--stills", type=int, default=0, help="write a sheet of this many frames of each shot instead of a video")
parser.add_argument("--at", default="", help="toggle: the photos to start from, by their place in the walk (e.g. 204,330); "
                                             "grow: the moments to start at, in seconds after the scan began; "
                                             "cover: the photo to stand at")
parser.add_argument("--cover", default="", help="write cover.png instead of shots: one view at these steps and the last, in strips (e.g. 100,300,1000,3000)")
parser.add_argument("--turn", type=float, default=0.0, help="cover: turn the view this many degrees to the left of the photo's")
parser.add_argument("--tilt", type=float, default=0.0, help="cover: and this many degrees up from level")
parser.add_argument("--title", default="Darkroom|From random blobs to a place you can stand in", help="cover: the name and the line under it, with | between")
parser.add_argument("--window", action="store_true", help="show the browser's window (if it draws nothing without one)")
args = parser.parse_args()
WIDTH, HEIGHT = (int(v) for v in args.size.split("x"))
FPS = args.fps
DATA = ROOT / "demo" / "renders" / args.scan
OUT = ROOT / "demo" / "out" / args.scan
OUT.mkdir(parents=True, exist_ok=True)

found = json.loads((DATA / "photos.json").read_text())
PHOTOS, LENS = found["photos"], found["fov"]
ENDED = max(row[0] for row in json.loads((DATA / "path.json").read_text()))
for photo in PHOTOS:
    photo["added"] = photo["t"] >= ENDED
SCAN = sum(not photo["added"] for photo in PHOTOS)  # they come first: the list is in the order taken
P = np.array([photo["p"] for photo in PHOTOS])
Q = np.array([photo["q"] for photo in PHOTOS])
FORM, WALK = f"/demo/renders/{args.scan}/form.lspl", f"/demo/renders/{args.scan}/walk.lspl"
TAKEN = np.array([photo["t"] for photo in PHOTOS], float)
HEAD = np.array(sorted(json.loads((DATA / "head.json").read_text()), key=lambda row: row[0]), float)[:, :8]
START = HEAD[0, 0]  # shots name moments in seconds from here: the first pose of the scan

# ------------------------------------------------------------------ small geometry

def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)

def quat(R):
    """A rotation matrix as (x, y, z, w)."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    out = np.zeros(4); out[i] = s / 4; out[j] = (R[j, i] + R[i, j]) / s; out[k] = (R[k, i] + R[i, k]) / s
    out[3] = (R[k, j] - R[j, k]) / s
    return out

def matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])

def slerp(a, b, k):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(a @ b)
    if d < 0: b, d = -b, -d
    if d > 0.9995: return unit(a + (b - a) * k)
    angle = math.acos(d)
    return (math.sin((1 - k) * angle) * a + math.sin(k * angle) * b) / math.sin(angle)

def ease(k):
    k = min(1.0, max(0.0, k))
    return k * k * (3 - 2 * k)

def ramp(t, start, end):
    """0 before `start` seconds, 1 after `end`, eased in between."""
    return ease((t - start) / (end - start))

def camera(p, q, fov):
    return {"p": [float(v) for v in p], "q": [float(v) for v in q], "fov": float(fov)}

def lens_on_head():
    """Where the left camera sits on the head: from the photos, whose poses are the head's
    at their moment with that lens on it."""
    turns, offsets = [], []
    for photo in PHOTOS:
        i = int(np.searchsorted(HEAD[:, 0], photo["t"]))
        if 0 < i < len(HEAD) and HEAD[i, 0] - HEAD[i - 1, 0] < 100:
            k = (photo["t"] - HEAD[i - 1, 0]) / (HEAD[i, 0] - HEAD[i - 1, 0])
            R = matrix(slerp(HEAD[i - 1, 4:8], HEAD[i, 4:8], k))
            turns.append(R.T @ matrix(photo["q"]))
            offsets.append(R.T @ (np.array(photo["p"]) - (HEAD[i - 1, 1:4] + (HEAD[i, 1:4] - HEAD[i - 1, 1:4]) * k)))
    U, _, Vt = np.linalg.svd(sum(turns))
    return U @ Vt, np.median(offsets, axis=0)

LENS_TURN, LENS_OFFSET = lens_on_head()

# The head's path has holes: a third of a second to a second and a half every few seconds
# of the scan, and several seconds now and then on the walk (the longest a minute, the
# headset set down). A shot goes along the path with every hole shortened to at most
# PAUSE seconds, crossed in a straight line, as walk_path.py does: `along` is seconds on
# that shortened path, and the path is laid out afresh every 10 ms of it.
PAUSE = 1.2
_real = (HEAD[:, 0] - START) / 1000
_along = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(_real), PAUSE))])
_grid = np.arange(0.0, _along[-1], 0.01)
_q = HEAD[:, 4:8].copy()
for _i in range(1, len(_q)):  # the same rotation has two signs: keep to one, so that they can be averaged
    if _q[_i] @ _q[_i - 1] < 0: _q[_i] = -_q[_i]
GRID_P = np.stack([np.interp(_grid, _along, HEAD[:, 1 + axis]) for axis in range(3)], axis=1)
GRID_Q = np.stack([np.interp(_grid, _along, _q[:, axis]) for axis in range(4)], axis=1)

def along(seconds):
    """Seconds after the scan began, as seconds along the shortened path."""
    return float(np.interp(seconds, _real, _along))

def moment(a):
    """And back: the moment the head was at that place on the path."""
    return float(np.interp(a, _along, _real))

def head_camera(a, fov, steady=0.3):
    """The left camera as the head carried it, `a` seconds along the path, averaged over
    `steady` seconds so that it reads as a walk and not as a tremor."""
    low = max(0, int((a - steady / 2) * 100)); high = min(len(_grid), max(low + 1, int((a + steady / 2) * 100) + 1))
    R = matrix(unit(GRID_Q[low:high].mean(axis=0)))
    return camera(GRID_P[low:high].mean(axis=0) + R @ LENS_OFFSET, quat(R @ LENS_TURN), fov)

def taken_by(seconds):
    """How many of the left camera's photos had been taken by then: the markers to show."""
    return float(np.interp(START + seconds * 1000, TAKEN, np.arange(1, len(TAKEN) + 1), left=0))

def step_then(seconds):
    """The step the walk's training had reached at that moment: the one at which it had as
    many photos as had been taken by then (its status lists both, every 500 steps)."""
    status = json.loads((DATA / "walk.json").read_text())
    steps = np.array([row[0] for row in status["checks"]], float)
    views = np.array([row[1] for row in status["checks"]], float)
    keep = np.concatenate([[True], np.diff(views) > 0])  # np.interp wants the photos rising
    return float(np.interp(2 * taken_by(seconds), views[keep], steps[keep]))

ROOM = P[:SCAN].mean(axis=0)  # the middle of where the scan was made from
ROOM[1] = 1.0
VFOV_OF_PHOTO = math.degrees(2 * math.atan(math.tan(math.radians(LENS) / 2) * HEIGHT / WIDTH))  # as wide as a photo

# ------------------------------------------------------------------ the shots

def scanning(at):
    """The scan as its wearer saw it, `at` photos in (a fraction is between two): the photo
    taken there, the next one coming over it, and the markers of those before."""
    i = min(int(at), SCAN - 2); k = min(1.0, at - i)
    return {"camera": camera(P[i] + (P[i + 1] - P[i]) * k, slerp(Q[i], Q[i + 1], k), VFOV_OF_PHOTO),
            "photos": [{"name": PHOTOS[i]["name"], "opacity": 1.0}, {"name": PHOTOS[i + 1]["name"], "opacity": ease((k - 0.55) / 0.45)}],
            "markers": {"shown": i + k, "size": 1.5, "fresh": 1.0}}

SCAN_FROM, SCAN_TO = 44, 52  # the stretch of the scan the first shot shows

def shot_scan(seconds=5.0):
    """Looking around the room as the scan went: its photos one after another, in their own
    rhythm (sped up), and a marker left where each was taken."""
    taken = np.array([photo["t"] for photo in PHOTOS[:SCAN]], float)
    frames = []
    for n in range(round(seconds * FPS)):
        moment = taken[SCAN_FROM] + (taken[SCAN_TO] - taken[SCAN_FROM]) * n / (seconds * FPS)
        frames.append(scanning(float(np.interp(moment, taken, np.arange(SCAN)))))
    return frames

PIPELINE_FROM = along((TAKEN[SCAN_TO] - START) / 1000)  # along the path: where the scan shot stops

def shot_pipeline(seconds=18.0):
    """The wearer goes on looking around, as the head went: the room goes dark, the markers
    stay, and the first Gaussians appear where it was and start to move."""
    frames = []
    for n in range(round(seconds * FPS)):
        t = n / FPS
        frames.append({"camera": head_camera(PIPELINE_FROM + t, VFOV_OF_PHOTO),
                       "photos": [{"name": PHOTOS[SCAN_TO]["name"], "opacity": 1 - ramp(t, 0.3, 1.8)}],
                       "markers": {"shown": taken_by(moment(PIPELINE_FROM + t)), "size": 1.5, "fresh": 1.0},
                       "url": FORM, "splats": ramp(t, 1.2, 3.5),
                       "step": 10 * round(60 * max(0.0, (t - 3.0) / (seconds - 3.0)) ** 1.4)})
    return frames

def retrace(first, last, seconds, steps, url, steady=0.4):
    """The scan's own look around the room again, from where photo `first` was taken to
    where `last` was, as the head went, while the training goes through `steps`."""
    start, end = along((TAKEN[first] - START) / 1000), along((TAKEN[last] - START) / 1000)
    frames = []
    for n in range(round(seconds * FPS)):
        k = n / (seconds * FPS - 1)
        frames.append({"camera": head_camera(start + (end - start) * k, VFOV_OF_PHOTO, steady),
                       "markers": {"shown": SCAN, "size": 1.5}, "url": url, "step": steps(k)})
    return frames

def shot_form(seconds=10.0):
    """Noise becomes the room, seen as the wearer looked around it during the scan: the
    same turn of the head the scan shot ends on, from the shelves to the bed and the desk."""
    return retrace(36, 52, seconds, lambda k: 10 * round(350 * k ** 1.6), FORM)

def shot_sharpen(seconds=5.0):
    """Another stretch of that look around, past the desk and the bed, as they get sharper."""
    return retrace(20, 28, seconds, lambda k: 50 * round((1500 + 10500 * k ** 0.8) / 50), WALK)

def shot_grow(seconds=8.0, start=101.5, speed=2.2, later=3000):
    """Walking on out of the scanned room, as the head went (sped up), while the scene comes
    up along the way. It starts as the training had it at that moment, the place ahead still
    fog, and runs ahead of the walk from there, to `later` steps on by the end: a place came
    up over the minute or two after it was walked through, not in the seconds this takes."""
    begin = along(start)
    frames = []
    for n in range(round(seconds * FPS)):
        k = n / (seconds * FPS - 1)
        a = begin + n / FPS * speed
        now = moment(a)
        frames.append({"camera": head_camera(a, VFOV_OF_PHOTO, steady=0.5),
                       "markers": {"shown": taken_by(now), "size": 1.5, "fresh": 1.5},
                       "url": WALK, "step": 50 * int((step_then(now) + later * k ** 1.3) / 50)})
    return frames

def shot_toggle(seconds=6.0, at=196, photos=8):
    """Walking past where photos were taken: the photos themselves, then the reconstruction
    from the same places, and back, as B switches them in the headset."""
    last = json.loads((DATA / "walk.json").read_text())["step"]
    frames = []
    for n in range(round(seconds * FPS)):
        t = n / FPS
        i = min(at + int(photos * t / seconds), len(PHOTOS) - 2); k = photos * t / seconds - (i - at)
        real = 1 - ramp(t, 1.3, 1.5) + ramp(t, 2.9, 3.1) - ramp(t, 4.1, 4.3)
        frames.append({"camera": camera(P[i] + (P[i + 1] - P[i]) * k, slerp(Q[i], Q[i + 1], k), VFOV_OF_PHOTO),
                       "url": WALK, "step": last,
                       "photos": [{"name": PHOTOS[i]["name"], "opacity": real},
                                  {"name": PHOTOS[i + 1]["name"], "opacity": real * ease((k - 0.55) / 0.45)}]})
    return frames

SHOTS = {"scan": (1, shot_scan), "pipeline": (2, shot_pipeline), "form": (3, shot_form),
         "sharpen": (4, shot_sharpen), "grow": (5, shot_grow), "toggle": (6, shot_toggle)}

# ------------------------------------------------------------------ the cover

def cover_camera(at, turn, tilt):
    """Where photo `at` was taken, facing the way it did, but level: its heading turned
    `turn` degrees to the left and raised `tilt` degrees from the horizon."""
    ahead = -matrix(Q[at])[:, 2]
    heading = math.atan2(ahead[0], ahead[2]) + math.radians(turn)
    rise = math.radians(tilt)
    z = -np.array([math.sin(heading) * math.cos(rise), math.sin(rise), math.cos(heading) * math.cos(rise)])
    x = unit(np.cross([0.0, 1.0, 0.0], z)); y = np.cross(z, x)
    return camera(P[at], quat(np.stack([x, y, z], axis=1)), VFOV_OF_PHOTO)

COVER_PAGE = """<!doctype html><meta charset="utf-8"><style>
  html, body { margin: 0; background: #000; }
  #cover { position: relative; width: 100vw; height: 100vh; overflow: hidden; color: #fff;
           font-family: -apple-system, "SF Pro Display", "Helvetica Neue", Arial, sans-serif; }
  .strip { position: absolute; top: 0; bottom: 0; background-size: 100vw 100vh; background-repeat: no-repeat; }
  .shade { position: absolute; inset: 0; background:
           linear-gradient(to bottom, rgba(0,0,0,.55) 0%, rgba(0,0,0,0) 26%),
           linear-gradient(to top, rgba(0,0,0,.82) 0%, rgba(0,0,0,.45) 12%, rgba(0,0,0,0) 30%); }
  .rule { position: absolute; top: calc(3.4vh + 11.6vw); bottom: 0; width: .1vw; margin-left: -.05vw; background: rgba(255,255,255,.92); }
  .step { position: absolute; bottom: 3.4vh; transform: translateX(-50%); text-align: center; text-shadow: 0 .1vw .6vw rgba(0,0,0,.7); }
  .step small { display: block; font-size: .8vw; font-weight: 600; letter-spacing: .22em; color: #7cf3c6; margin-bottom: .5vw; }
  .step b { font-size: 2.2vw; font-weight: 700; letter-spacing: .01em; }
  .words { position: absolute; left: 3vw; top: 3.4vh; text-shadow: 0 .1vw .8vw rgba(0,0,0,.75); }
  .name { font-size: 6.4vw; font-weight: 700; letter-spacing: -.025em; line-height: 1.08; }
  .line { font-size: 2.1vw; font-weight: 600; letter-spacing: -.005em; margin-top: .4vw; }
</style><div id="cover"></div><script>
  window.lay = ({ pictures, steps, edges, name, line }) => {
    const cover = document.getElementById("cover");
    const add = (kind, style, inside = "") => { const e = document.createElement("div"); e.className = kind; Object.assign(e.style, style); e.innerHTML = inside; cover.appendChild(e); };
    pictures.forEach((picture, i) => add("strip", { left: edges[i] * 100 + "vw", width: (edges[i + 1] - edges[i]) * 100 + "vw",
                                                    backgroundImage: `url(${picture})`, backgroundPosition: `${-edges[i] * 100}vw 0` }));
    add("shade", {});
    edges.slice(1, -1).forEach(edge => add("rule", { left: edge * 100 + "vw" }));
    steps.forEach((step, i) => add("step", { left: (edges[i] + edges[i + 1]) * 50 + "vw" }, `<small>STEP</small><b>${step.toLocaleString("en-US")}</b>`));
    add("words", {}, `<div class="name">${name}</div><div class="line">${line}</div>`);
  };
</script>"""

def write_cover(page, browser):
    """One view at a few steps of the training and its last, side by side."""
    steps = [int(v) for v in args.cover.split(",")]
    view = cover_camera(int(float(args.at or 0)), args.turn, args.tilt)
    pictures, drawn = [], []
    for step in steps + [10 ** 9]:  # and the last frame of the recording
        told = page.evaluate("frame => shots.draw(frame)", {"camera": view, "url": WALK, "step": step, "markers": {"shown": 0}})
        pictures.append(page.evaluate("shots.picture('image/png')"))
        drawn.append(told["step"])
        print(f"cover: step {told['step']}, {told['gaussians']:,} Gaussians", flush=True)
    narrow = 0.52 / len(steps)  # the last step has the right 48%
    name, _, line = args.title.partition("|")
    sheet = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
    sheet.set_content(COVER_PAGE)
    sheet.evaluate("told => lay(told)", {"pictures": pictures, "steps": drawn, "edges": [narrow * i for i in range(len(steps) + 1)] + [1.0],
                                         "name": name, "line": line})
    sheet.wait_for_timeout(300)
    sheet.screenshot(path=str(OUT / "cover.png"))
    print("cover written:", OUT / "cover.png", flush=True)

# ------------------------------------------------------------------ drawing them

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # the page drops a recording it has read enough of
        pass

def main():
    import imageio_ffmpeg
    from playwright.sync_api import sync_playwright
    server = Server(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="chrome", headless=not args.window,
                                       args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist",
                                             "--disable-background-timer-throttling", "--disable-renderer-backgrounding"])
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page.on("console", lambda message: print("  page:", message.text, file=sys.stderr) if message.type in ("error", "warning") else None)
        page.on("pageerror", lambda error: print("  page error:", error, file=sys.stderr))
        page.goto(f"{base}/demo/render/shots.html?w={WIDTH}&h={HEIGHT}")
        page.wait_for_function("window.shotsReady === true", timeout=60000)
        print("drawn by:", page.evaluate("shots.gpu()"), flush=True)
        page.evaluate("([base, photos, lens, cards]) => shots.setPhotos(base, photos, lens, cards)",
                      [f"/demo/renders/{args.scan}/photos", PHOTOS, LENS, SCAN])
        if args.cover:
            write_cover(page, browser)
        for name in [] if args.cover else args.shots.split(","):
            number, make = SHOTS[name]
            places = [float(v) for v in args.at.split(",")] if name in ("toggle", "grow") and args.at else [None]
            for place in places:
                frames = make() if place is None else make(at=int(place)) if name == "toggle" else make(start=place)
                label = f"{number:02d}-{name}" + (f"-{place:g}" if place is not None else "")
                if args.stills:
                    picked = [frames[round(i * (len(frames) - 1) / max(1, args.stills - 1))] for i in range(args.stills)]
                    tiles = []
                    for frame in picked:
                        told = page.evaluate("frame => shots.draw(frame)", frame)
                        data = base64.b64decode(page.evaluate("shots.picture('image/jpeg', 0.92)").split(",", 1)[1])
                        tile = cv2.resize(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), (WIDTH // 3, HEIGHT // 3), interpolation=cv2.INTER_AREA)
                        cv2.putText(tile, f"step {told['step']}  {told['gaussians']:,}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        tiles.append(tile)
                    cols = 2 if len(tiles) <= 4 else 3
                    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
                    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
                    cv2.imwrite(str(OUT / f"{label}-stills.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    print(label, "stills written", flush=True)
                    continue
                target = OUT / f"{label}.mp4"
                encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe",
                                            "-framerate", str(FPS), "-c:v", "png", "-i", "-", "-c:v", "libx264", "-preset", "slow",
                                            "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
                                           stdin=subprocess.PIPE)
                for n, frame in enumerate(frames):
                    told = page.evaluate("frame => shots.draw(frame)", frame)
                    encoder.stdin.write(base64.b64decode(page.evaluate("shots.picture()").split(",", 1)[1]))
                    if n % 30 == 0:
                        print(f"{label}: frame {n} of {len(frames)}, step {told['step']}, {told['gaussians']:,} Gaussians", flush=True)
                encoder.stdin.close()
                encoder.wait()
                print(label, "written:", target, flush=True)
        browser.close()

if __name__ == "__main__":
    main()
