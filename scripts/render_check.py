#!/usr/bin/env python3
"""Check on this computer that the two ways the headset app can draw a scene give the same picture.

    python scripts/render_check.py recording.lspl --scan captures/scan-... [--unity path/to/Unity]

Takes the last frame of a recording (a run recorded with "record": true, or frames kept from
/api/stream), writes it out as the app would receive it with a few of the scan's camera
positions to look from, and runs the Unity editor on it (app/Assets/Editor/RenderCheck.cs).
The editor draws each view twice, both eyes side by side: with every corner of every quad
working out where its Gaussian falls, and with a compute shader working that out once for each
Gaussian and eye. It then draws a picture a fifth of the Gaussians at a time, as the headset does
over several frames when a scene is more than it draws in one, and shows it to an eye that has
turned since: that must be the picture drawn at once, and what the turned eye would have had
drawn for itself (a little softer, for being read off another picture). The two round differently, and a pixel on the very edge of a quad can fall
inside it one way and outside the other (about a pixel in a thousand, by a few levels of 255),
so it fails if more than five in a thousand differ, or any by more than 24 levels. What it does
not tell is how much
faster the second way is: that is a matter for the headset's own measurement (Settings,
"Measure the drawing cost").

Needs numpy and the Unity editor the project was made with.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UNITY = r"C:\Program Files\Unity\Hub\Editor\6000.7.0f1\Editor\Unity.exe"


def last_frame(path: Path):
    """A recording's introduction, and the rows and header of its last frame."""
    data = path.read_bytes()
    at, intro, header, rows = 0, None, None, np.zeros((0, 16), np.uint8)
    while at + 8 <= len(data) and data[at:at + 4] == b"LSPL":
        size = struct.unpack_from("<I", data, at + 4)[0]
        head = json.loads(data[at + 8:at + 8 + size])
        at += 8 + size
        body = data[at:at + head.get("bytes", 0)]
        at += head.get("bytes", 0)
        if head.get("type") == "intro":
            intro = head
        elif body:
            count = head["gaussians"]
            delta = np.frombuffer(zlib.decompress(body), np.uint8).reshape(16, count).T
            base = np.zeros((count, 16), np.uint8)
            if not head.get("reset"):
                shared = min(count, len(rows))
                base[:shared] = rows[:shared]
            rows, header = base + delta, head
    if intro is None or header is None:
        raise SystemExit(f"{path}: not a recording with a frame in it")
    return intro, header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--views", type=Path, required=True,
                        help="a JSON list of views to look from, each [x, y, z, ahead x, ahead y, ahead z] in the scene's coordinates")
    parser.add_argument("--width", type=int, default=840, help="one eye's picture (840 by 880 is a Quest 3 at 50%%)")
    parser.add_argument("--height", type=int, default=880)
    parser.add_argument("--fov", type=float, default=100.0)
    parser.add_argument("--unity", default=os.environ.get("UNITY", UNITY))
    parser.add_argument("--out", type=Path, default=None, help="where the pictures and the report go")
    args = parser.parse_args()

    intro, header, rows = last_frame(args.recording)
    out = (args.out or Path(tempfile.mkdtemp(prefix="darkroom-render-check-"))).resolve()  # the editor runs elsewhere
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.bin").write_bytes(rows.tobytes())
    views = json.loads(args.views.read_text())
    meta = {"to_world": [float(v) for row in intro["scene"]["to_world"] for v in row],
            "fixed_point": [float(v) for v in header.get("centres") or []],
            "views": [float(v) for view in views for v in view],
            "width": args.width, "height": args.height, "fov": args.fov}
    (out / "meta.json").write_text(json.dumps(meta))
    env = dict(os.environ, DARKROOM_MODEL=str(out), DARKROOM_OUT=str(out))
    log = out / "unity.log"
    done = subprocess.run([args.unity, "-batchmode", "-projectPath", str(ROOT / "app"), "-executeMethod",
                           "Darkroom.EditorTools.RenderCheck.Run", "-logFile", str(log)], env=env)
    report = out / "render_check.json"
    if not report.exists():
        lines = [line for line in log.read_text(errors="replace").splitlines() if "error" in line.lower() or "[check]" in line]
        raise SystemExit("the editor did not finish the check:\n" + "\n".join(lines[-15:]))
    found = json.loads(report.read_text())
    for k, view in enumerate(found["views"]):
        print(f"view {k}: {view['drawn']:,} of {found['gaussians']:,} Gaussians drawn, {view['covered']:,} of {view['pixels']:,} pixels covered, "
              f"{view['differing']:,} differ" + (f" (by {view['by_at_most']} levels at the most)" if view["differing"] else ""))
    print("the same picture both ways, but for rounding" if found["same"] else "THE TWO WAYS DIFFER")
    for k, view in enumerate(found.get("turned", [])):
        print(f"view {k}: drawn in {view['frames']} parts, {view['parts_differing']:,} pixels differ from drawn at once"
              f" (by {view['parts_by_at_most']} levels at the most); shown to an eye that has turned since, "
              f"{view['turned_db']} dB from that eye's own picture, {view['turned_covered'] * 100:.1f}% of it covered")
    print("all as it should be" if done.returncode == 0 else "SOMETHING IS WRONG", "| pictures in", out)
    sys.exit(0 if done.returncode == 0 else 1)


if __name__ == "__main__":
    main()
