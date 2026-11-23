#!/usr/bin/env python3
"""Run everything on this computer: the training server on its own GPU, and the viewer.

For when there is no separate GPU machine. Start it with the Python environment that has
torch and gsplat (see "Run it on one computer" in the README):

    python scripts/run_local.py     # viewer on https://<this computer>:8090, training on :8765

The viewer is served over HTTPS on the local network, so a headset on the same Wi-Fi opens
it with no cable (past a one-time warning about the self-signed certificate). With
--usb it is plain http://localhost:8090 instead, for `adb reverse tcp:8090 tcp:8090`.

On a cloud GPU instance, --public serves plain HTTP on port 6006 for the provider's
gateway to publish as HTTPS, and requires the access token (see scripts/dev_proxy.py).

Scans made in the viewer are written to scenes/ and trained from there, with no upload.
Recorded runs go straight to recordings/, where the viewer plays them back from.
Ctrl-C stops both.
"""
import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=0,
                        help="viewer port (default 8090, or 6006 with --public)")
    parser.add_argument("--usb", action="store_true",
                        help="serve http://localhost only, for a headset on a cable")
    parser.add_argument("--public", action="store_true",
                        help="serve the internet from a cloud GPU instance whose gateway adds "
                             "HTTPS: plain HTTP on every address, access token required")
    parser.add_argument("--train-port", type=int, default=8765)
    parser.add_argument("--gsplat-examples", default=str(ROOT / "third_party" / "gsplat" / "examples"),
                        help="gsplat's examples/ folder, for its COLMAP parser")
    parser.add_argument("--scene", action="append", default=[], metavar="NAME=DIR",
                        help="another COLMAP workspace to offer; repeatable")
    args = parser.parse_args()
    args.port = args.port or (6006 if args.public else 8090)
    if not (Path(args.gsplat_examples) / "datasets" / "colmap.py").is_file():
        sys.exit(f"gsplat examples not found at {args.gsplat_examples} (see the README)")
    for name in ("scenes", "recordings", "logs"):
        (ROOT / name).mkdir(exist_ok=True)

    log = open(ROOT / "logs" / "server.log", "ab")
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "server" / "live_server.py"), "--port", str(args.train_port),
         "--scenes-dir", str(ROOT / "scenes"), "--runs", str(ROOT / "recordings"),
         "--gsplat-examples", args.gsplat_examples,
         *[part for scene in args.scene for part in ("--scene", scene)]],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 120  # importing torch and gsplat takes a while
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.train_port}/api/status", timeout=2)
                break
            except OSError:
                if server.poll() is not None or time.time() > deadline:
                    sys.exit("The training server did not start; see logs/server.log")
                time.sleep(1)
        print(f"Training server on :{args.train_port} (log: logs/server.log)", flush=True)
        # No SSH host: the viewer's scans are trained here instead of being uploaded.
        network = (["--public"] if args.public else [] if args.usb
                   else ["--host", "0.0.0.0", "--https"])
        subprocess.run([sys.executable, str(ROOT / "scripts" / "dev_proxy.py"), *network,
                        "--port", str(args.port), "--upstream", f"127.0.0.1:{args.train_port}",
                        "--ssh-host", ""], cwd=ROOT)
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    main()
