# Darkroom

English | [简体中文](README.zh-CN.md)

Scan the room you are standing in with a Meta Quest, then watch a 3D Gaussian Splatting
reconstruction of it take shape around you, in place and at real size.

You pull the trigger and look around. The headset photographs through its passthrough
cameras and remembers where your head was for each photo. A GPU server starts training,
and every 20 steps the Gaussians are sent back to the headset: a cloud of blurry blobs
appears where the real table, chairs and walls are, and sharpens into them. The real room
fades to black, so what you are standing in is only what the model has learned so far.
Press B and the real room is back, in the same place, to compare.

Everything on the headset is one web page. There is no app to install and no cable.

Made by Yann and Zidong at [Immerse the Bay 2026](https://immersethebay.org/), Stanford
XR's hackathon, in 36 hours.

## Why

3D Gaussian Splatting is usually a black box: you upload photos, wait, and get a scene.
The optimisation itself is the interesting part. Tens of thousands of blurry blobs drift,
split and sharpen until they agree with every photo at once. Darkroom puts that process
at room scale, around the person who scanned it, while it happens.

## How it works

```text
Quest browser (WebXR page)  ──►  a computer: scripts/dev_proxy.py  ──SSH──►  GPU machine: server/live_server.py
  scans, shows the result        builds the training scene,                 trains with gsplat,
                                 forwards /api                              streams the Gaussians
```

**Scanning.** Inside the AR session the page reads both passthrough cameras with
`getUserMedia` (1728×1728, 30 frames per second) and takes a photo with each of them
every half second or so. Every AR frame it also records the head pose, about 90 times a
second. Photos are skipped while the head turns fast or while tracking is paused.

**From photos to a training scene, without COLMAP.** `scripts/webxr_scan.py` gives each
photo its camera pose: the head pose interpolated to the photo's timestamp, combined with
that camera's lens position and intrinsics, which the headset itself reports
(`scripts/quest_cameras.json`). The result is written as a COLMAP workspace and uploaded.
No structure-from-motion step runs at any point.

**In place, with nothing to line up.** The poses come from the same AR session that later
displays the result, so the trained Gaussians are already in the viewer's coordinates.
They appear where the real things are, at real size.

**Training.** `server/live_server.py` runs a compact [gsplat](https://github.com/nerfstudio-project/gsplat)
training loop. The MCMC densification strategy keeps the number of Gaussians under a cap
(300,000 by default), which is what a standalone headset can render.

**Streaming.** Every 20 steps the server packs all Gaussians on the GPU into the
16-byte-per-Gaussian layout that the [Spark](https://sparkjs.dev/) renderer uses
internally, so the viewer uploads it without parsing. What goes over the wire is the
difference from the previous frame, column by column and deflated: about a third of the
raw size.

**Staying live on a slow link.** The viewer acknowledges each frame it has drawn. The
server lets about one second of frames be in flight and adapts that window to the link,
so a slow connection shows fewer, newer frames instead of falling behind the training.

[docs/pipeline.md](docs/pipeline.md) goes through each stage in detail.

## In the headset

| Control | What it does |
|---|---|
| Trigger | Start a scan; pull again to finish and train |
| B / Y | Switch between the real room and the reconstruction, with a fade through black |
| A / X | Switch between room scale and a table-top hologram |
| Thumbstick press | Reset: stop training, clear everything, ready for a new scan |
| Grip | Move the hologram, or slide a room-scale scene that needs lining up by hand |
| Both grips | Resize the hologram, or turn that scene |

A scene scanned in the current AR session is already where the real room is, so the
grips do not move it: it cannot be knocked out of line by accident.

While scanning, a readout in front of the eyes counts the photos and small markers show
where each one was taken. When the first frame of the reconstruction arrives the real
room is hidden, and from then on the two are never shown on top of each other. The room
is hidden by a black sphere around the viewer, because three.js always clears to
transparent in an AR session.

The same page works in a desktop browser: orbit with the mouse, or follow the path that
was walked during the scan in first person.

To watch what the headset shows from the computer, open `http://localhost:8090/mirror.html`
there (or follow "headset view" on the page). While it is open, the headset draws the
scene from where its left passthrough camera is, over that camera's picture, and sends it
about 8 times a second as a 512-pixel JPEG. The two line up as they do in the headset:
the real room where it is visible, the reconstruction where it is shown. With no mirror
page open the headset draws and sends nothing extra.

## Measured

Training on an RTX 3080 Ti. The GPU machine was on another continent, on a link of roughly
1.2 MB/s.

| | |
|---|---|
| Scan | 75 s of walking gives about 105 photos; 2 lacked a head pose |
| From finishing a scan to the first Gaussians | roughly half a minute, mostly upload (not timed precisely) |
| Training speed | 50 to 100 steps per second, depending on the Gaussian count |
| A scan of 138 photos, 15,000 steps | 26.1 dB PSNR on views held out from training |
| A walked room scan (about 4.7 × 2.5 m) | 23.6 dB after 10,000 steps; 18.9 dB after 1,500 |
| Frame size on the wire | 30–43% of the raw frame |
| Live updates, first 1000 steps | 5 per second (every 20 steps) |
| Live updates, later | 1.5–2 per second, limited by the link |

The delay between a photo's timestamp and the head pose it belongs to was measured with
`scripts/calibrate_scan.py`: held-out PSNR is flat for an offset of 0 to 30 ms and falls
beyond that (17.8 dB at 60 ms, 16.9 dB at 120 ms, against 18.9 dB at 0).

## Run it

Three machines are involved: the headset, a computer next to you, and a machine with an
NVIDIA GPU that the computer can reach over SSH.

**On the GPU machine**, make a project folder that contains

- `activate.sh`, a script that activates a Python environment with PyTorch, gsplat 1.5
  and `fused-ssim`;
- `gsplat/examples`, gsplat's examples folder (for its COLMAP parser).

**On the computer**, say where that is:

```bash
cp scripts/local.env.example scripts/local.env     # then set GPU_HOST and GPU_DIR in it
```

`scripts/local.env` is not tracked. Then, in three terminals:

```bash
scripts/deploy.sh                # copy server/ to the GPU machine and start it
```

```bash
scripts/tunnel.sh                # local port 8765 -> the training server
```

```bash
python3 scripts/dev_proxy.py     # the viewer, on http://localhost:8090
```

**The headset** needs the page from a secure origin. Either connect it by USB, with
developer mode on:

```bash
adb reverse tcp:8090 tcp:8090
```

and open `http://localhost:8090` in the Quest browser, or run it untethered through a
public HTTPS tunnel:

```bash
cloudflared tunnel --url http://localhost:8090
```

and open the address it prints. Anyone who has that address can use the page, so close
the tunnel when you are done. On the page press **Enable scanning** and allow the camera,
then **Enter AR**.

The page asks for an `unbounded` reference space: the headset asks for no boundary and
keeps tracking however far you walk, so there is nothing to set up. A browser without it
gets `local-floor`, and then the boundary applies: set it to room scale and draw it
generously, because stepping outside pauses the AR session, and the photos taken during
the pause have no head pose.

`scripts/quest_cameras.json` holds the lens calibration of our headset. To read another
one's:

```bash
adb shell dumpsys media.camera
```

and copy `android.lens.intrinsicCalibration`, `poseTranslation` and `poseRotation` of
cameras 50 and 51 into it, with `width` and `height` set to the size those intrinsics
are for (`android.sensor.info.preCorrectionActiveArraySize`). A browser stream of another
aspect ratio, such as 4:3 from a square sensor, is taken to be its centre crop.

### On one computer

With an NVIDIA GPU in the computer itself, there is no GPU machine, SSH or tunnel: the
training server runs next to the viewer, and scans are trained from `scenes/` without an
upload. Tested on Windows 11 with an RTX 4060 Laptop GPU (8 GB). gsplat has prebuilt
Windows wheels for Python 3.10 and PyTorch 2.4, so nothing is compiled:

```bash
conda create -n darkroom python=3.10
conda activate darkroom
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl
pip install "numpy<2" opencv-python scikit-learn imageio tqdm pillow git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
```

`fused-ssim` is optional: without it the server uses the same SSIM written in PyTorch.
Also `pip install cryptography`, for the certificate below. Then start both servers with

```bash
python scripts/run_local.py      # prints https://<this computer's address>:8090
```

The page is served over HTTPS on the local network with a self-signed certificate, made
on the first run and kept in `certs/`. With the headset on the same Wi-Fi, open the
printed address in the Quest browser, go past the warning about the certificate once
(Advanced, then proceed), and it is a secure page: WebXR and the passthrough cameras work
with no cable. Windows asks whether Python may accept connections; allow it. Anyone on
the same network can open the page too, including the photos of a scan.
`python scripts/run_local.py --usb` serves plain `http://localhost:8090` instead, for
`adb reverse tcp:8090 tcp:8090` over a cable.

### On one computer, always on, from any network

That computer can also take the cloud instance's place: left running, with the headset
reaching it on any Wi-Fi at one fixed HTTPS address. [Tailscale Funnel](https://tailscale.com/kb/1223/funnel)
publishes a local port at `https://<computer name>.<tailnet>.ts.net`, with a certificate
the Quest browser trusts. Install Tailscale, sign in, and start the servers as on a cloud
instance (see the next section):

```bash
python scripts/run_local.py --public      # plain HTTP on port 6006, token required
```

```bash
tailscale funnel --bg 6006
```

The first time, `tailscale funnel` prints a link that turns Funnel on for your tailnet;
`tailscale funnel status` then shows the address, which stays the same across restarts.
In Tailscale's settings, turn on Run unattended, so that it stays connected with no one
signed in to the app. As on a cloud instance, every request must carry the access token
(`ACCESS_TOKEN` in `scripts/local.env`, made on the first run). When Windows asks whether
Python may accept connections, cancel: Funnel reaches the port from this computer, and the
local network does not need to.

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

On the RTX 4060 Laptop GPU, `synthetic_scan.py` through the Funnel address (40 photos,
1500 steps) trained at 42 steps a second in about 0.6 GB of GPU memory, to 15.4 dB on the
held-out views; all 76 frames arrived as they were made, a median 0.44 s apart.

### On a cloud GPU instance, open to the internet

The same two servers, on a rented GPU instance whose provider publishes one of its ports
as an HTTPS address (on AutoDL: port 6006, under "custom service"):

```bash
python scripts/run_local.py --public      # plain HTTP on port 6006, for the gateway
```

From your own computer, with the instance's SSH address in `scripts/local.env`
(`CLOUD_HOST`, `CLOUD_PORT`), one script copies the project there, builds the Python
environment on the first run (`scripts/setup_cloud.sh`: it reuses the image's PyTorch and
compiles gsplat) and starts that command:

```bash
scripts/deploy_cloud.sh
```

The training server stays on `127.0.0.1`; only the viewer's server is reachable, and every
request to it must carry an access token. The first run makes one and writes it to
`scripts/local.env` as `ACCESS_TOKEN`. A browser is asked for it once and keeps it in a
cookie; an app sends `Authorization: Bearer <token>`. It is one token for one user: there
is still a single training run at a time, and whoever has the token sees every scan.

`python3 scripts/synthetic_scan.py <address>` checks a running server without a headset:
it sends a ray-traced scan through the same upload, conversion, training and frame-stream
path, and reports what came back.

Run this way on an AutoDL RTX 3080 Ti instance (west China), with the check above:

| | |
|---|---|
| Training, 80 photos, 3000 steps, checked on the instance itself | 22 s (116 steps a second); all 151 frames delivered |
| Through the gateway | token check, login page and the frame stream all work; frames arrive as they are made, not buffered |
| From a computer on another continent to that instance: round trip | 210–240 ms; a new HTTPS connection takes 0.65–0.9 s |
| Download from it | 1.2 MB/s over the gateway; 0.4 MB/s as live frames |
| Upload to it | 12–56 kB/s (the same computer uploads at 2.9 MB/s to a nearby server) |

The upload is what decides where the instance should be: a scan of 105 photos is about
18 MB, which at those rates takes between five and twenty-five minutes. Rent the GPU on
the same continent as the headset.

### Other ways to get a scene

Any undistorted COLMAP workspace (`images/` and `sparse/`) can be trained and watched:
put it in the `scenes` folder on the GPU machine, or name it in `EXTRA_SCENES`. Scenes
that were not scanned in the session are shown as a table-top hologram, or at room scale
and lined up by hand.

A scene can also be recorded with [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture)
on a Quest 3 or 3S and converted on a computer with Python, `numpy` and `opencv-python`:

```bash
scripts/pull_capture.sh                                   # newest recording -> captures/
```

```bash
python scripts/quest_to_colmap.py captures/20261114_153012 --check
```

The converter takes poses from the headset's tracking and starting points from its depth
maps, with no COLMAP run. At the end it compares the colour that the left and the right
camera see at the same 3D points; `--check` also draws the points onto a few frames.

### Recording and replay

Tick "Record each run and replay it when it finishes" on the page. The run is then
recorded on the GPU machine with all of its frames, copied to `recordings/` in the
background, and replayed from there at 15 frames per second. A replay needs no GPU
machine, so it works as an offline fallback. A 3000-step recording is 70 to 120 MB.

## Repository layout

```text
server/
  live_server.py        training loop, frame packing, stream, recorder, HTTP API (GPU machine)
viewer/
  index.html, main.js   the WebXR page: scanning, live view, replay, controls
  camtest.html          checks what a headset's browser offers: cameras in AR, depth
  vendor/               three.js r180 and Spark 2.4.0, so the headset needs no CDN
scripts/                what runs on the computer in between
  dev_proxy.py          serves the viewer, forwards /api, receives scans, serves recordings
  webxr_scan.py         photos and head poses -> COLMAP workspace -> upload -> start training
  quest_cameras.json    lens calibration of our Quest 3
  deploy.sh, tunnel.sh  start the server on the GPU machine; forward its port
  run_local.py          run the training server and the viewer together, on one computer
  always_on.py          keep run_local.py --public running on Windows: at login, after a crash
  deploy_cloud.sh       copy the project to a cloud GPU instance and start it there, public
  setup_cloud.sh        (run on that instance) build its Python environment
  synthetic_scan.py     send a ray-traced scan to a running server: a check with no headset
  app_check.py          run the headset app's renderer in the Unity editor against a server
  config.sh             shared settings, read from local.env (see local.env.example)
  calibrate_scan.py     measures the camera-to-pose time offset on a recorded scan
  pose_check.py         sets a scan's poses beside what its pictures say (feature matches)
  pull_capture.sh       copy an OpenQuestCapture recording off the headset
  quest_to_colmap.py    OpenQuestCapture recording -> COLMAP workspace
docs/
  pipeline.md           the pipeline, stage by stage
app/                    the headset app, a Unity project (in progress; see "The headset app")
  Assets/Darkroom/      Splats.shader, SplatCloud.cs: draw the streamed Gaussians, sorted
                        SplatLayer.cs, SplatComposite.shader: on a smaller picture of their
                        own, laid over the eye's
                        LsplStream.cs: the frame stream; DarkroomViewer.cs: ties them together
                        Scanner.cs: the scan (photos, the head's path, sending them)
                        Headset.cs: floor-level tracking, the Gaussians' size, no boundary;
                        Hud.cs: the status panel
                        Controls.cs: the buttons and the fade; Backdrop.shader: the black
                        Panel.cs, Panel.shader: a panel of text on a background
                        Menu.cs: the menu, the settings and the questions; Settings.cs
  Assets/Editor/        ProjectSetup.cs: set up for a Quest and build, from the command line
                        StreamCapture.cs: the command-line check behind app_check.py
                        PanelPreview.cs: a picture of the panels, without a headset
demo/                   how the demo video was made: storyboard, offline renders, the cut
```

`demo/` is not needed to run anything; see [demo/README.md](demo/README.md).

## The headset app

`app/` is a native app for the headset, to replace the web page there. It scans, and it
shows what is trained: it follows the same frame stream, decodes the same 16-byte
Gaussians and draws them with the projection Spark uses, sorted back to front by a Burst
job. With passthrough on, it shows either the real room or the reconstruction at real
size where it was scanned, never one over the other.

| Button | What it does |
|---|---|
| Trigger | Start a scan; pull again to finish it and start training |
| B / Y | Switch between the real room and the reconstruction, fading through black |
| Thumbstick press | Reset: stop training and forget the scene |
| A / X | Put the status panel away, and bring it back |
| Menu button (left controller) | Open and close the menu |

**Walking on.** Once the scan is training you can walk on, into a room it did not cover,
and press nothing. Once you have walked 0.15 m from the last photo, wherever your head
sees the place from somewhere with too few photos near it, the app takes one, at most a pair every 450 ms, and a small mark flashes at the
lower right of the view. Every photo there is, of the scan and since, counts for a view
as much as it is near it and looks the same way (nothing from 0.3 m off or turned 60
degrees), and they add up: so it is the density of photos that decides, about one every
0.15 m walked, which is what a scan walked slowly gives. Turning on the spot takes none: such photos show new views with nothing
to tell their distance by, and what is built from them hangs in the air. Each
goes to the server with the piece of the head's path around it; the server gives it its
pose in the scan's own coordinates and adds it to the run in progress. Where the photo
sees nothing built yet, or sees the wrong thing (the room behind a wall that is not built
yet), new Gaussians are started along its rays, at the distance the headset's two
cameras measure between them: the photo is compared with the one the other camera took
at the same moment, 6 cm to the side, and a bare wall takes the distance of the nearest
edge that can be measured. Every photo to train on makes the run 60
steps longer and is owed one and a half times as many Gaussians as a photo of the scan
has, and not more than 2,000: with 300,000 set and 240 photos to train on in the scan,
1,875 a photo. The Gaussians started for a photo move at 30% of the rate a run starts
with and settle from there; those that were there keep the rate they had come down to,
so what is built stays as still as in a run that takes no more photos, while the new
part takes shape. After the last photo the run goes on for half a plain run's length. The scene may come to four
times the number set; after that a new place takes the faintest Gaussians from the rest
of the scene, so however far you walk, the last place is as dense as the first. So the
scene grows where you go, while the first room keeps training. Looking round the
room already scanned takes almost nothing, and standing in one place takes nothing,
however much you look round: a place is photographed by walking in it. It works after the run has finished too: it is taken up again. "Add photos
as I walk on" in the menu turns it off and on, and the status panel counts the photos
added. A server from before this was written is noticed and simply not sent any.

No photo is taken, in a scan or after it, while the menu or a question is open, nor for a
second after it closes: the hand that points at it is up in front of the cameras, and
the controller would be in the photo and be built into the scene.

What the app says is on panels with a dark background, so that it reads against the real
room, the black and the Gaussians alike. The status panel shows what is going on and how
far it has got. The menu has everything the buttons do, the hologram on a table top in
front of you, a connection check, and the settings: training steps, the most Gaussians, the most photos in a scan, how sharp the
picture may be, whether to show frame rate and timings, and English or Chinese. The right
controller points a line at it and the trigger picks; with the line off every row the
trigger picks nothing.

Nothing that ends a task happens on one press, because a trigger is pulled by accident too
easily. Finishing a scan, starting one over a scene that is being trained or shown,
resetting, and leaving the app each ask first, on a panel that is answered like the menu
and no other way: point at "confirm" or "cancel" and pull the trigger. No button answers
it, so nothing pressed without looking can, and twelve seconds without an answer is a
no. While a scan is being sent the trigger does nothing.

The app checks the connection before anything else and keeps checking: it tells apart no
network at all, a server that does not answer, and a refused access token, says which on
the status panel with what to do about it, and will not start a scan without a server to
send it to.

Tried on a Quest 3: the buttons switch as described and the real room shows through. With
passthrough on and the reconstruction showing, 180,000 of 300,000 Gaussians in view, it
holds 72 frames a second with 8.8 ms of GPU time a frame (10.0 at most). Moving and
resizing the hologram with the grips, which the web viewer has, is not there yet.

**Scanning** sends the server what the web viewer sends, so the server turns it into a
training scene the same way: photos from both passthrough cameras, about one from each
every 450 ms (none while the head turns faster than 40 degrees a second, and none of a
view that is photographed already: standing still takes nothing until the head has moved
0.1 m or turned 10 degrees), and the head's
pose on every frame. Unity's OpenXR Meta package gives the pictures, their intrinsics and
their timestamps but no camera pose, which is why the pose again comes from the head's
path and the lens positions in `scripts/quest_cameras.json`. The app sends each photo's
intrinsics with it; the head poses go out in WebXR's axes, with z flipped from Unity's.
Photos are taken whatever the link is doing and sent behind, each tried up to eight times
with a pause after a failure, so a link that is down for a while loses nothing. Of the
head's path only the poses around each photo are sent: every pose of a ten-minute scan was
several megabytes, minutes on a slow link during which nothing seemed to happen. If the
cameras give no new picture for two and a half seconds, as after the headset has slept,
they are started again. A wire pyramid is left where each photo was taken, pointing the
way the head looked. **Held on the room.** The headset's coordinates are its own, and it moves them: when it
recognises a place it mapped another day, or joins two of its maps (walking through a
door is when), every position it reports turns and shifts at once. A scene drawn at fixed
coordinates then stands askew in the room from one frame to the next, and photos taken
after that are in other coordinates than the scan they join. So when a scan starts the
app makes a spatial anchor there (`Room.cs`), which the headset keeps on the same spot of
the real room. Head poses are sent, and the scene is drawn, relative to that anchor. The
log says when the coordinates moved and by how much. A scene trained before the app was
last started has no anchor, and goes by the headset's coordinates as before. One anchor
holds what is near it, and a scene may go on for tens of metres: so another is made
wherever the wearer is 3 m from all there are (48 at most), each noted with where it is
relative to the first, and the room is taken from the one nearest the head.

The status panel floats low in the view, in front of the eyes, and A or X puts it away
and brings it back; starting a scan brings it back. It is not on a controller, since a
hand raised to read it would be in the photos.

The first scans made with it, outdoors on a Quest 3: 60 photos in 31 seconds, then 106 in
63. The second, trained for 7000 steps, reaches 17.2 dB over its 14 held-out views. A
later one of 399 photos, trained for 15,000 steps, reaches 29.8 dB over 50.

The time between a head pose being noted and the moment it is for was measured on that
scan with `scripts/calibrate_scan.py`, which rebuilds it with each candidate offset and
trains each for 5000 steps:

| Offset | -20 ms | 0 | 15 | 30 | 45 | 60 | 80 |
|---|---|---|---|---|---|---|---|
| Held-out PSNR, dB | 14.67 | 15.38 | 15.95 | 16.05 | 15.68 | 15.08 | 14.06 |

A parabola through these peaks near 26 ms and is within 0.2 dB of its top from 12 to
42 ms; the app uses 27. Training each candidate for only 2000 steps gives the same shape
but a flat top from 0 to 45 ms: a blurry model cannot tell good poses from fair ones. The
head was turning at 34 degrees a second at the median photo of that scan, mostly one way;
an offset shows only where the turning changes, so a scan made looking back and forth
would pin it down more tightly. One thing is still borrowed: the lens positions are those
of another Quest 3, and this one reports its own a millimetre and a twentieth of a degree
away.

That offset is not one number, though. A pose read in a frame is the head predicted for
when the frame reaches the eyes, and how far ahead that is depends on how long frames
take: 27 ms on a scan, when only the room is shown, and some 40 ms more once a scene of
several hundred thousand Gaussians is drawn. Photos added while the scene trained were
therefore given the head of 40 ms later. `scripts/pose_check.py` shows it without
training anything: for pairs of photos that see the same things it works out the turn
between the two cameras from matched features and sets it beside the turn their poses
give. On a walk of 387 photos the scan's own photos agreed with their poses to 0.5° (at
0 to 15 ms), and those added were 1.6° out at 15 ms and 0.9° at 45 to 60. Since app 1.7
each pose is noted with the moment it is for, which the headset tells
(`OpenXRInputProvider_GetPredictedDisplayTime`), and the offset the app names is 0 until
it is measured again on a scan made that way. A scan made with 1.7 bore that out for its
own photos (0.52° at 0 ms) and left the photos added while it trained a degree out
whatever the offset (best at 10 to 20 ms): what a frame is given is a prediction of the
head, made further ahead the slower the frames, and a photo's pose was two of those with
a line drawn between. From app 1.8 a photo brings the head with it, as the headset
tracked it at the photo's own timestamp (`HeadTrack.cs` asks OpenXR's `xrLocateSpace`
for that moment, which Unity does not pass on), and the server uses that where it came
(`head_of` in `scripts/webxr_scan.py`). `pose_check.py --track`, and `"track": true`
when a scan is trained again, pair the same photos with the path as before, to set the
two side by side. A walk made with 1.8 (790 photos, 662 of them added) did not bear the
guess out: 388 of the left camera's 395 photos came with the headset's answer, it differs
from the path's by 0.2° and 2 mm at the median, and on the same pairs of photos it agrees
with the pictures no better (between photos added 0.83° against 0.85°; between the
scan's own 0.72° against 0.61°). What the pairs do show, with `pose_check.py --apart`, is
that the disagreement grows with how long apart two photos were taken, either way: 0.6°
within 5 s, 0.75° to 0.9° between 5 s and 3 minutes, 1.1° at 3 to 8 minutes and 1.2°
beyond. Photos added on a walk are compared across minutes and the scan's across seconds,
so most of the degree is the headset's drift over the walk, not the moment a pose is for.

What is left of that, and what a headset drifts by over a walk, the trainer takes up
itself. For a headset's scan each moment has a small turn and a small move of its
camera, which its two photos share, and each photo a gain and an offset for each colour:
all learnt from the same loss as the scene (`Fits` in `server/live_server.py`; the
options `pose_rate` and `light_rate`, where 0 turns either off). The scene is drawn as
the average photo shows it. A photo held out has had no such correction, so the figure
at the end is given twice: as before, from where the headset said the photo was taken,
and `final.fitted`, for up to 24 of the held-out photos, each first lined up with the
finished scene and matched to it in brightness in the same way, the scene itself left
as it is. On the same walk, all 387 photos given at once and trained for 7000 steps, the
second figure is 22.87 dB with neither learnt, 23.02 with the cameras, 23.06 with the
brightness and 23.45 with both. The cameras were moved by 0.26° and 5 mm at the median,
1.0° and 16 mm at the most. A step three times as large moved them twice as far and did
no better (23.35). Replayed at its own pace with both learnt (29,520 steps, 581,555
Gaussians) the walk comes to 26.63 dB measured the second way, and 23.11 for the same
photos as given; the Gaussian in the middle is 27 mm across, where it was about 40. That
replay has not been run with neither learnt and measured the second way, so how much of
the 26.63 is the learning's is not known.

**How PSNR is measured changed with this.** Every eighth moment of a scan is held out,
and the two photos the two cameras take at one moment are now held out together. Before,
a held-out photo had its twin from the other camera, 6 cm away, in the training set, and
the figure shown while training came from two held-out views only (it still does: that
one is for watching). The figure to rely on is `final` in `/api/status`, over every
held-out view once a run ends. On the scan above the old way gave 20.8 dB and this gives
17.2. The figures under "Measured" are from before the change and flatter the web
viewer's scans in the same way.

**Keeping the frame rate.** Drawing Gaussians costs by the pixel, and that grows as a
scene trains and as the wearer walks up to things. With the eye pictures at full size
(1680x1760) the 399-photo scene took 25 to 33 ms of GPU time a frame with 133,000
Gaussians in view, 32 frames a second, and 76 to 92 ms with 155,000. So the size the
Gaussians are drawn at looks after itself: after 1.2 seconds of late frames it drops a
step (100, 85, 70, 60, 50 percent), and after five seconds with the GPU done in about
half the frame it rises one, never past the setting. That trades sharpness for
smoothness, and only the reconstruction's: the Gaussians are drawn on a picture of their
own, both eyes side by side, and laid over the eye's picture, which stays at full size,
so the panels and their text are as sharp at 50 percent as at 100. (Shrinking the eye's
whole picture, as the app first did, made the menus unreadable just when a scene got
heavy.) At 100 percent the detour changes no pixel. Two savings trade nothing:
a quad is four vertices with six indices, not six vertices, and Gaussians wholly out of
view are left out by the sort instead of being thrown away one by one on the GPU, which in
the check's view is 62,000 of 114,000. `scripts/app_check.py` draws one frame both ways
(and a third time through the picture of their own) and fails if a single pixel differs; the first version of the culling changed 200,000 of
them by up to 30 levels, because leaving Gaussians out had changed the depth range the
sort keys are spread over, and so the order of the rest. What these two save on the
headset has not been measured yet. "Measure the drawing cost" in the settings draws at
three picture sizes and with half the Gaussians, to tell whether the GPU's time goes on
filling pixels or on working out each Gaussian.

Passthrough comes from Unity's OpenXR Meta package: an AR Camera Manager on the camera, a
camera background with zero alpha, and the OpenXR features "Meta Quest: Camera
(Passthrough)", "Meta Quest: Session" and "Composition Layers Support". Without the last
one the app runs and the room stays black: the passthrough layer is never submitted.
"Meta Quest: Boundary Visibility" is on as well, and the app asks for the headset's
boundary to stay hidden: it is for walking round a room with the room in view, and a
game's grid only gets in the way. The headset grants this only while passthrough is
shown, and that includes the view of the reconstruction alone, where a black sheet hides
the room: take care walking in that one. For the same reason there is no "Made with
Unity" screen: it comes before passthrough does, and the boundary showed for as long as
it stayed. The headset's own loading screen is set to show the room as well.

On a Quest 3 (72 Hz, each eye 1176x1232, which is 0.7 of full size as in the web viewer),
following a 5000-step run of a synthetic scan on the cloud instance from its first frame:

| | |
|---|---|
| Frame rate through the whole run | 72 of 72 in every one of 44 seconds; no frame over 14 ms |
| GPU time a frame | 1.7 ms with 24,500 Gaussians in view; 10.9 ms with 131,000 (of 300,000 held) |
| A new frame's bytes copied in and sent to the GPU | 0.9 ms at 300,000 Gaussians |
| From starting a sort to its order being on the GPU | two frames (28 ms) |

Build and install it from the command line, with the headset on a cable:

```bash
cp app/Assets/Resources/darkroom.example.json app/Assets/Resources/darkroom.json   # then fill it in
UNITY=/Applications/Unity/Hub/Editor/6000.6.9f1/Unity.app/Contents/MacOS/Unity
$UNITY -batchmode -projectPath app -buildTarget Android -quit -executeMethod Darkroom.EditorTools.ProjectSetup.Configure
$UNITY -batchmode -projectPath app -buildTarget Android -executeMethod Darkroom.EditorTools.ProjectSetup.BuildAndroid
adb install -r app/Build/darkroom.apk
```

The first sets the project up for a Quest (OpenXR, Vulkan, the scene) and is needed once;
the second writes the APK, in about three minutes the first time and twenty seconds after.
The app logs its numbers once a second: `adb logcat -s Unity | grep darkroom`.

`python3 scripts/app_check.py` runs it from the command line against a server: it trains
a synthetic scan, follows the stream and compares pictures of the result with ray-traced
ones of the same room. On an Apple M3, following a 3000-step run on the cloud instance:
281,553 Gaussians, 115,000 of them in view, sorted in 4.7 ms; a frame of that size is
inflated and applied in 30 ms on a worker thread; the wall agrees with the ray-traced
picture to 20.3 dB (the server's own held-out figure for that model is 21.9 dB; mirrored,
it would be 8.6).

## API

Training server:

| Route | What it does |
|---|---|
| `GET /api/status` | State, step, Gaussian count, loss, and per-frame history |
| `POST /api/start` | `{"scene": "...", "max_steps": 7000, "cap": 300000, "pace": false, "record": false}` |
| `POST /api/views` | `{"scene": "...", "views": [...]}`: more photos, with their poses, for the run in progress (started with `"grow": true`) |
| `POST /api/stop` | Stop the current run |
| `POST /api/reset` | Stop, and drop the run so viewers have nothing left to show |
| `GET /api/runs` | What the last ten runs came to: the status of each as it ended, kept in `summaries.jsonl` beside the recordings, so that a reset leaves something to read |
| `GET /api/stream?id=V` | Frame stream for viewer `V`; with `&centres=box`, positions in a box where the run has one (below) |
| `POST /api/ack?id=V&run=R&seq=N` | Viewer `V` has drawn frame `N` of run `R` |
| `GET /api/recordings`, `GET /api/recording/NAME` | Finished recordings; download one (supports `Range`) |

`scripts/dev_proxy.py`, in addition:

| Route | What it does |
|---|---|
| `POST /scan/frame?id=&side=&n=&t=&w=&h=` | One photo of a scan (JPEG body) |
| `POST /scan/finish?id=` | The head pose history; starts conversion, upload and training (`"topup": true` in its options: more photos may follow) |
| `POST /scan/path?id=` | While that scan trains: a piece of the head's path, `{"poses": [...]}`. Photos sent since with `/scan/frame` get their poses from it and join the run; answers how many have |
| `POST /scan/again?id=` | Train a scan again from what was kept of it, the photos added while it trained included: all from the start (scene `<id>-all`), or with `{"walk": true}` as it happened, each later photo at the moment it was taken (`<id>-walk`). `"steps"`, `"cap"`, `"speed"`, `"later_latency_ms"` (another latency for the photos added) and `"train"` (options for the training server, as they are) |
| `GET /scan/photos?id=` | Each left-camera photo with the pose it was given; `&latency_ms=` tries another latency |
| `GET /scan/status`, `POST /scan/reset` | Where the scan is in that pipeline; forget it |
| `GET /recordings/NAME.lspl` | A local recording, for playback |
| `POST /mirror/frame` | One JPEG of the headset's view; answers whether anyone is watching |
| `GET /mirror/stream`, `GET /mirror/status` | The headset's view as MJPEG; the frame count (asking it counts as watching) |
| `GET /mirror/lens?w=&h=` | Where the left passthrough camera is on the head, and its field of view |
| `POST /login` | With an access token set: the login page's form (`token=`); sets the cookie |

With `ACCESS_TOKEN` set, every other route answers 401 to a request without the token.

A stream, and a recording file, is a sequence of messages: the bytes `LSPL`, a
little-endian u32 header length, a JSON header, then `bytes` of payload. A payload holds
16 columns of `gaussians` bytes each, deflated; adding them (mod 256) to the previous
frame's rows gives the new frame. `"pace": true` makes training wait for the viewer so
that every 20th step is shown live, at the cost of a run about three times longer.

A Gaussian's position is three 16-bit floats, which are exact to one part in two thousand
of the distance from the origin: 3 mm at 5 m, 15 mm at 30 m. A run that takes more photos
goes as far as its wearer walks, so for a viewer that asks (`centres=box`, as the app
does) its frames carry `"centres": [x, y, z, step]` in the header, and each position is
three unsigned 16-bit whole numbers instead: corner + step × them. The box is twice the
size of where nearly all the Gaussians are, and is kept until they come near its edge, so
every position is exact to the box's size over 65536, under a millimetre for 50 m. A
viewer that does not ask, and a recording, get floats as before.

## Limitations

- **Depth is not used.** Reading the headset's depth sensor during a scan, to show a live
  point cloud and to seed training, is written but switched off (`?depth` in the address
  turns it on): asking for depth sensing kept the AR session from starting on our
  headset. Training starts from random points along the view rays instead.
- **Quality.** Scans reach 23 to 26 dB: recognisable, text readable up close, soft in the
  details. Head poses are used as tracked, with no refinement.
- **Distance to the GPU.** Ours was on another continent. Photos took most of a minute to
  reach it, and late in training only one or two frames a second came back.
- **One session.** A scan lines up by itself only within the AR session it was made in.
  After leaving and re-entering AR it has to be lined up by hand.
- It has been run on one Quest 3S and one Quest 3.

## Credits

- [gsplat](https://github.com/nerfstudio-project/gsplat) for differentiable Gaussian rasterisation and densification
- [Spark](https://github.com/sparkjsdev/spark) for Gaussian splat rendering in three.js and WebXR
- [three.js](https://threejs.org/)
- [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture), whose recordings and lens-pose convention the first working pipeline was built on

All code in this repository was written during the hackathon. Early tests used a gsplat
installation that already existed on the GPU machine and three phone-captured test
scenes from before it; neither is in the repository.

## Third-party code

The three.js r180 and Spark 2.4.0 bundled in `viewer/vendor/` keep their own MIT licenses.
