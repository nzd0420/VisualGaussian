#!/usr/bin/env python3
"""Check the headset app's renderer and stream client on this computer, with no headset.

    python3 scripts/app_check.py                      # server from CLOUD_URL in local.env
    python3 scripts/app_check.py http://127.0.0.1:8090 --scene scan-synthetic-141444

Runs the Unity editor from the command line (app/Assets/Editor/StreamCapture.cs): it starts
a training run of a synthetic scan on the server, follows the frame stream as the app does,
and saves pictures of the Gaussians. Those are then compared with ray-traced pictures of
the same room from the same camera. A wall that agrees to about 20 dB after 3000 steps
means decoding, projection, sorting and the scene's placement are right; a mirrored or
misplaced scene scores under 12.

The server needs a scan made by scripts/synthetic_scan.py (the newest is used). The access
token comes from ACCESS_TOKEN, or is read over SSH from the instance in CLOUD_HOST.
Needs numpy, Pillow and the Unity editor the project was made with (macOS paths).
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_scan  # noqa: E402
from webxr_scan import ROOT, settings  # noqa: E402

SIZE, FIELD_OF_VIEW = 1024, 73.0  # as in StreamCapture.cs
WALL_ROWS = slice(300, 900)  # the scan's cameras never saw the ceiling


def access_token(env: dict) -> str:
    if env.get("ACCESS_TOKEN"):
        return env["ACCESS_TOKEN"]
    if not env.get("CLOUD_HOST"):
        return ""
    folder = env.get("CLOUD_DIR") or "/root/autodl-tmp/darkroom"
    found = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-p", env.get("CLOUD_PORT") or "22", env["CLOUD_HOST"],
         f"grep '^ACCESS_TOKEN=' {folder}/scripts/local.env | cut -d= -f2"],
        capture_output=True, text=True, timeout=60)
    return found.stdout.strip()


def unity_editor() -> Path:
    version = (ROOT / "app/ProjectSettings/ProjectVersion.txt").read_text().split()[1]
    places = [Path(f"/Applications/Unity/Hub/Editor/{version}/Unity.app/Contents/MacOS/Unity"),
              Path(f"C:/Program Files/Unity/Hub/Editor/{version}/Editor/Unity.exe")]
    for editor in places:
        if editor.exists():
            return editor
    sys.exit(f"Unity {version} not found at " + " or ".join(str(place) for place in places))


def ray_traced(yaw_degrees: float) -> np.ndarray:
    """The room from (0, 1.6, 0) in Unity's world, turned `yaw` to the right."""
    focal = SIZE / 2 / math.tan(math.radians(FIELD_OF_VIEW) / 2)
    lens = SimpleNamespace(width=SIZE, height=SIZE, fx=focal, fy=focal, cx=SIZE / 2, cy=SIZE / 2)
    flip = np.diag([1.0, -1.0, 1.0])  # Unity <-> the capture world
    yaw = math.radians(yaw_degrees)
    unity = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    jpeg = synthetic_scan.photo(lens, flip @ unity @ flip, flip @ np.array([0.0, 1.6, 0.0]))
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * math.log10(255 ** 2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def main():
    env = {**settings(), **{k: v for k, v in os.environ.items() if k.startswith(("CLOUD_", "ACCESS_"))}}
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("server", nargs="?", default=env.get("CLOUD_URL", ""),
                        help="the backend's address (default: CLOUD_URL in scripts/local.env)")
    parser.add_argument("--scene", default="", help="a scan made by synthetic_scan.py")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", default="", help="folder for the pictures (default: a temporary one)")
    args = parser.parse_args()
    if not args.server:
        sys.exit("No server: give its address, or set CLOUD_URL in scripts/local.env")
    token = access_token(env)
    if not args.scene:
        request = urllib.request.Request(args.server.rstrip("/") + "/api/status")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        scenes = json.load(urllib.request.urlopen(request, timeout=60)).get("scenes", [])
        synthetic = sorted(name for name in scenes if name.startswith("scan-synthetic-"))
        if not synthetic:
            sys.exit("The server has no synthetic scan: run scripts/synthetic_scan.py against it first")
        args.scene = synthetic[-1]
    out = Path(args.out or tempfile.mkdtemp(prefix="darkroom-app-check-"))
    out.mkdir(parents=True, exist_ok=True)

    print(f"Unity: following a {args.steps}-step run of {args.scene} on {args.server}", flush=True)
    done = subprocess.run(
        [str(unity_editor()), "-batchmode", "-projectPath", str(ROOT / "app"),
         "-executeMethod", "Darkroom.EditorTools.StreamCapture.Run", "-logFile", str(out / "unity.log")],
        env={**os.environ, "DARKROOM_URL": args.server, "DARKROOM_TOKEN": token,
             "DARKROOM_OUT": str(out), "DARKROOM_SCENE": args.scene, "DARKROOM_STEPS": str(args.steps)})
    summary_file = out / "capture.json"
    if not summary_file.exists():
        sys.exit(f"Unity exited with {done.returncode} and wrote no pictures; see {out / 'unity.log'}")
    summary = json.loads(summary_file.read_text())
    print(f"stream: {summary['frames']} frames, {summary['megabytes']} MB in {summary['seconds']} s; "
          f"slowest decode {summary['worst_decode_ms']} ms")
    print(f"scene: {summary['gaussians']} Gaussians at step {summary['last_step']}; "
          f"{summary['in_view']} in view, sorted in {summary['sort_ms']} ms")
    # A saving that must not change the picture: the same frame drawn with and without it.
    changed = summary["culling_changed_pixels"]
    print(f"leaving out the {summary['not_culled'] - summary['in_view']} Gaussians out of view "
          f"changes {changed} pixels")
    layered = summary["layer_changed_pixels"]
    print(f"drawing them on a picture of their own first, as the headset does, changes {layered} pixels")
    worst = math.inf
    for name, yaw in (("final_front", 0.0), ("final_side", 90.0)):
        shot = np.asarray(Image.open(out / f"{name}.png").convert("RGB"))
        truth = ray_traced(yaw)
        Image.fromarray(np.concatenate([shot, truth], axis=1)).save(out / f"{name}_compared.jpg", quality=90)
        wall = psnr(shot[WALL_ROWS], truth[WALL_ROWS])
        mirrored = psnr(shot[WALL_ROWS, ::-1], truth[WALL_ROWS])
        worst = min(worst, wall)
        print(f"{name}: wall PSNR {wall:.1f} dB against the ray-traced picture "
              f"(mirrored it would be {mirrored:.1f})")
    print(f"pictures in {out}")
    if not summary["finished"] or worst < 15 or changed or layered:
        sys.exit("FAILED: " + ("the run did not finish" if not summary["finished"]
                                else "the pictures do not match the room" if worst < 15
                                else "a saving that should be invisible changed the picture"))
    print("OK")


if __name__ == "__main__":
    main()
