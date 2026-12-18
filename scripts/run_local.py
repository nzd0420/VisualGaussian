#!/usr/bin/env python3
"""Run the backend on this computer: the training server, and the server in front of it.

Start it with the Python environment that has torch and gsplat (see "Run it" in the
README):

    python scripts/run_local.py            # http://localhost:8090, training on :8765
    python scripts/run_local.py --public   # port 6006 on every address, token required

Without --public only this computer itself is served: enough for the Unity editor, and
for a check such as scripts/synthetic_scan.py. --public is for a headset: plain HTTP on
port 6006, for Tailscale Funnel or a cloud instance's gateway to publish as HTTPS, and
every request must carry the access token (see scripts/dev_proxy.py).

Scans are written to scenes/ and trained from there; recorded runs go to recordings/.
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
                        help="the port scans arrive on (default 8090, or 6006 with --public)")
    parser.add_argument("--public", action="store_true",
                        help="serve a headset through something that adds HTTPS (Tailscale Funnel, "
                             "a cloud instance's gateway): plain HTTP on every address, access "
                             "token required")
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
        subprocess.run([sys.executable, str(ROOT / "scripts" / "dev_proxy.py"),
                        *(["--public"] if args.public else []),
                        "--port", str(args.port), "--upstream", f"127.0.0.1:{args.train_port}"],
                       cwd=ROOT)
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    main()
