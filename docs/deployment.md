# Keeping a backend running

English | [简体中文](deployment.zh-CN.md)

The README's "Run it" starts the two servers on a computer with a GPU. This is how they
are left running there, where a headset on any network reaches them: with the Windows
program, or by hand.

## The quick way on Windows: Darkroom Backend

`darkroom-backend.exe` does what the next section does by hand. It is built from
`launcher/darkroom_backend.py` by `.github/workflows/backend-exe.yml` (PyInstaller, on
GitHub's Windows machine), with the server's code inside it; a version tag's release
carries it. On a computer with an NVIDIA card and a current driver, double-click it:

1. **A folder, and the environment, once.** The first time, it asks where to keep its
   files, offering `%LOCALAPPDATA%\Darkroom`: everything goes in that one folder, the
   environment, the scans it receives, the scenes, the logs and the access token. There it
   makes a Python 3.10 environment with PyTorch 2.4.1 for CUDA 12.4, gsplat 1.5.3 and the
   other packages of the README: 3 GB to download, 6 GB on disk. An environment already
   in the folder is used as it is. It fetches [uv](https://github.com/astral-sh/uv) from
   its GitHub releases to install them, PyTorch from download.pytorch.org, and gsplat's
   wheel and examples folder and pycolmap from GitHub. Nothing is compiled, and nothing
   else on the computer is changed but `settings.json` in `%LOCALAPPDATA%\Darkroom`,
   which says which folder and which language: deleting the folder removes the rest.
2. **The servers.** It starts `scripts/always_on.py run --no-update` from its own copy of
   the code: both servers, started again when they stop, Windows kept awake. The access
   token is made on the first start and stays in that folder. The window's close button
   asks which is meant: closing, which stops the servers, or minimizing to the tray, where
   the program goes on running with its icon by the clock (press the icon for the window;
   its menu quits).
3. **Tailscale.** The window's "Tailscale setup" lists the four steps (install, sign in
   with an account of your own, turn Funnel on for port 6006, the address answering from
   outside), ticks each as it is done, and turns Funnel on at a button. The address is
   yours, and stays the same across restarts.
4. **Pairing.** "Pair a headset" shows the QR code with that address and the token. The
   headset app, which is the same for every computer, reads it through its camera.
5. **The dashboard.** "Open the dashboard" opens the backend's own page in your browser:
   what the headset is doing, the scene as it trains, drawn in three dimensions with
   where each photo was taken, and the training's figures. The window asks the server
   for a key that is good once and sends the browser there with it, so the page opens
   without the token being typed and the token is in no address. The page is on this
   computer (`http://127.0.0.1:6006/dashboard.html`); through the public address it asks
   for the token like everything else. It draws on the same graphics card that trains,
   so it draws only when there is something new, a frame a second at the most.
6. **Settings.** Starting with Windows at every login; the language, one of ten, English
   until another is picked; another folder to keep everything in, where an environment
   that is there is used and one is made otherwise (nothing is moved but the access
   token, so a headset stays paired, and what is in the old folder stays in it); and
   deleting what has piled up, the scans and scenes or the cache and logs.

It does not update itself: a new version is a new exe, which keeps the environment and
everything scanned. A backend already running on port 6006 that is not its own is left
alone, and the window says so: stop that one first (`python scripts/always_on.py uninstall`
if it was installed to start at login).

The workflow builds the exe and tries its first-run setup on GitHub's Windows machine,
which has no NVIDIA card: the environment is made and gsplat's compiled part loads in
it. The 2.1 exe has been run on one computer with an NVIDIA card
(an RTX 4060 laptop, 12 December 2026), where a headset paired with it by the QR code and
a walk of 25 minutes trained.

## On one computer, always on, from any network

A computer with an NVIDIA GPU, set up as in the README, can be left running, with the
headset reaching it on any Wi-Fi at one fixed HTTPS address. [Tailscale Funnel](https://tailscale.com/kb/1223/funnel)
publishes a local port at `https://<computer name>.<tailnet>.ts.net`, with a certificate
the headset trusts. Install Tailscale, sign in, and start the servers:

```bash
python scripts/run_local.py --public      # plain HTTP on port 6006, token required
```

```bash
tailscale funnel --bg 6006
```

The first time, `tailscale funnel` prints a link that turns Funnel on for your tailnet
and waits, without ending, until that has been done in a browser; it then goes on by
itself. `tailscale funnel status` then shows the address, which stays the same across restarts.
In Tailscale's settings, turn on Run unattended, so that it stays connected with no one
signed in to the app. When Windows asks whether Python may accept connections, cancel:
Funnel reaches the port from this computer, and the local network does not need to.

The training server stays on `127.0.0.1`; only the server in front of it is reachable, and every
request to it must carry an access token. The first run makes one and writes it to
`scripts/local.env` as `ACCESS_TOKEN`. A browser is asked for it once and keeps it in a
cookie; an app sends `Authorization: Bearer <token>`. It is one token for one user: there
is a single training run at a time, and whoever has the token sees every scan.

To keep it serving, set the power options never to sleep when plugged in and to do
nothing when the lid is closed, then, with the darkroom environment's `python.exe`:

```bash
python scripts/always_on.py install
```

This puts a file in your Startup folder that starts `scripts/always_on.py run`, minimized,
at every login. It ends whatever an earlier run left on ports 6006 and 8765, starts
`run_local.py --public`, checks both ports every 30 seconds, and starts it all again after
three failed checks in a row or as soon as it exits. While it runs, Windows does not go to
sleep when idle. Its log is `logs/always_on.log`; `python scripts/always_on.py uninstall`
removes it. It runs only while you are signed in: after a restart, sign in once.

It also keeps the code up to date. Once a minute it asks GitHub whether the branch checked
out there has moved on. If it has, and no scan is arriving and no scene is training (a
finished one is left on show for ten minutes), it takes the new commits, fast-forward
only, and starts the backend again on them: pushing to that branch is all it takes to
change what the computer runs. A copy with commits or conflicting changes of its own is
left as it is, and the log says so. `always_on.py run --no-update` leaves the code alone.

`python3 scripts/synthetic_scan.py <address>` checks a running server without a headset:
it sends a ray-traced scan through the same upload, conversion, training and frame-stream
path, and reports what came back. On the RTX 4060 Laptop GPU, through the Funnel address
(40 photos, 1500 steps), it trained at 42 steps a second in about 0.6 GB of GPU memory,
to 15.4 dB on the held-out views; all 76 frames arrived as they were made, a median
0.44 s apart.
