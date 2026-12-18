#!/usr/bin/env python3
"""Find the camera-to-pose time offset of a scan kept in captures/.

    python3 scripts/calibrate_scan.py scan-134759
    python3 scripts/calibrate_scan.py scan-094815 --offsets -40,-20,0,20,40,60,80 --steps 2000

A photo's timestamp and the head pose history are on slightly different clocks, and the
camera adds its own delay. This rebuilds one recorded scan with several candidate offsets,
trains each briefly, and reports the PSNR over every held-out view. The best offset goes
where a scan is received, Scans(latency_ms=...) in webxr_scan.py, or where it is sent,
LatencyMs in the app's Scanner.cs. An offset only shows where the head was turning: a
scan made standing still gives the same PSNR for all of them. --swap also tries the two
lens calibrations swapped.

Run it on the computer that trains: it writes each candidate into scenes/ and asks the
training server there (port 8765; CAL_API names another). The training server is taken
up for as long as it runs.
"""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from webxr_scan import CAPTURES, SCENES, build_workspace  # noqa: E402

API = os.environ.get("CAL_API", "http://127.0.0.1:8765")


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(API + path, data=data, method="POST" if data else "GET")
    return json.load(urllib.request.urlopen(request, timeout=60))


def train(name: str, steps: int) -> dict:
    """Train a scene to the end; its status then, or {} if it did not get there."""
    call("/api/start", {"scene": name, "max_steps": steps, "record": False})
    while True:
        time.sleep(2)
        status = call("/api/status")
        if status["state"] in ("done", "error", "stopped"):
            return status if status["state"] == "done" else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scan", help="a scan in captures/, by its name")
    parser.add_argument("--offsets", default="-20,10,40,70,100,130",
                        help="candidate offsets in milliseconds, comma-separated")
    parser.add_argument("--steps", type=int, default=1200, help="training steps for each")
    parser.add_argument("--swap", action="store_true", help="also try the lenses swapped")
    args = parser.parse_args()
    offsets = [float(value) for value in args.offsets.split(",")]
    scan_dir = CAPTURES / args.scan
    calibration = json.loads(Path(__file__).with_name("quest_cameras.json").read_text())
    swapped = {**calibration, "left": calibration["right"], "right": calibration["left"]}
    results = []
    for label, lenses in (("as given", calibration), ("swapped", swapped))[: 2 if args.swap else 1]:
        for offset in offsets:
            tag = ("s" if label == "swapped" else "g") + f"{int(offset):+d}".replace("+", "p").replace("-", "m")
            name = f"cal-{args.scan}-{tag}"
            out = SCENES / name
            summary = build_workspace(scan_dir, out, lenses, offset, track=True)
            status = train(name, args.steps)
            # Every held-out view when the server reports it; two of them on an older one.
            final = status.get("final") or {}
            psnr = final.get("psnr") or (status["history"][-1]["psnr"] if status else float("nan"))
            results.append({"lenses": label, "offset_ms": offset, "frames": summary["frames"],
                            "psnr": psnr, "views": final.get("views", 2), "steps": args.steps})
            print(f"{label:9s} offset {offset:+5.0f} ms  frames {summary['frames']:3d}  "
                  f"PSNR {psnr:5.2f} dB over {final.get('views', 2)} held-out views", flush=True)
            shutil.rmtree(out, ignore_errors=True)
    best = max(results, key=lambda r: r["psnr"])
    print(f"best: lenses {best['lenses']}, offset {best['offset_ms']:+.0f} ms, PSNR {best['psnr']:.2f} dB")
    record = CAPTURES / "_cal" / f"{args.scan}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(results, indent=1))
    print(f"all of it in {record}")
    call("/api/reset", {})  # the last candidate's scene is gone: show nothing


if __name__ == "__main__":
    main()
