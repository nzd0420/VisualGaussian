# Darkroom

English | [简体中文](README.zh-CN.md)

Scan the room you are standing in with a Meta Quest 3, then watch a 3D Gaussian Splatting
reconstruction of it take shape around you, in place and at real size. Then walk on, and
the scene grows where you go.

You pull the trigger and look around. The headset photographs through its passthrough
cameras and remembers where your head was for each photo. A computer with a GPU starts
training, and every 20 steps the Gaussians are sent back to the headset: a cloud of blurry
blobs appears where the real table, chairs and walls are, and sharpens into them. The real
room fades to black, so what you are standing in is only what the model has learned so
far. Press B and the real room is back, in the same place, to compare.

Once the scan is training you can walk out of the room it covered and press nothing. The
app takes photos by itself wherever it has too few, they join the training run in
progress, and the next room comes up out of fog while the first keeps sharpening.

A computer vision course project, made by Yann and Zidong.

## Why

3D Gaussian Splatting is usually a black box: you upload photos, wait, and get a scene.
The optimisation itself is the interesting part. Tens of thousands of blurry blobs drift,
split and sharpen until they agree with every photo at once. Darkroom puts that process
at room scale, around the person who scanned it, while it happens.

## How it works

```text
Quest 3: the app in app/ (Unity)              a computer with an NVIDIA GPU
  photos from both passthrough cameras,  ──►  scripts/dev_proxy.py: poses -> training scene, at once
  and where the head was for each             server/live_server.py: trains with gsplat (MCMC)
  draws the Gaussians where the room is  ◄──  every 20 steps: all Gaussians, as a difference
```

**Scanning.** The app takes a photo with each passthrough camera about every 450 ms, none
while the head turns faster than 40 degrees a second and none of a view it has already,
and notes the head's pose on every frame.

**From photos to a training scene, with nothing to wait for.** `scripts/webxr_scan.py`
gives each photo its camera pose: the head's pose at the photo's timestamp, combined with
that camera's lens position and intrinsics, which the headset itself reports: the app
reads them from the headset it runs on and sends them with each photo
(`scripts/quest_cameras.json` holds those of ours, for a sender that gives none). The
result is written as a COLMAP workspace and training starts on it. No
structure-from-motion run stands between the scan and the first Gaussians.

**In place, with nothing to line up.** The poses come from the same tracking that later
displays the result, so the trained Gaussians are already in the viewer's coordinates.
They appear where the real things are, at real size. A spatial anchor made when the scan
starts holds the scene on the room when the headset moves its own coordinates, as it does
when it recognises a place or joins two of its maps.

**Training.** `server/live_server.py` runs a compact [gsplat](https://github.com/nerfstudio-project/gsplat)
training loop. The MCMC densification strategy lets a scan have up to 300,000 Gaussians
by default, which a standalone headset can render; a walk beyond the scan is allowed
more, by the photos it adds.

**Streaming.** Every 20 steps the server packs all Gaussians on the GPU into 16 bytes
each. What goes over the wire is the difference from the previous frame, column by column
and deflated: about a third of the raw size. The viewer acknowledges each frame it has
drawn, and the server lets about one second of frames be in flight, so a slow link shows
fewer, newer frames instead of falling behind the training.

**Walking on.** A photo taken after the scan goes to the server with the piece of the
head's path around it, gets its pose in the scan's own coordinates and joins the run in
progress, which becomes 60 steps longer. Where the photo sees nothing built yet, new
Gaussians are started along its rays: within a few metres at the distance the headset's
depth sensor measured there, which comes with the photo, and past that at the distance
its two cameras measure between them. What is too far off for the two cameras to tell
apart, past 20 m or so, is put 30 m away. A place is photographed by walking in it: about one photo every 0.15 m,
and none for turning on the spot.

**As many Gaussians as the scene uses.** The strategy adds Gaussians a twentieth at a
time, up to what the photos allow: the scan's 300,000 and up to 2,000 more for every
photo of the walk, with no most beyond that. One that has faded out is taken out of the
scene, so the number there is the number in use. gsplat would put a faded one beside a
solid one and halve that one to make room, and with more Gaussians than a scene could
use, a walk through several rooms dissolved into haze twice that way. And what a
Gaussian is charged for its opacity and its size, which is what makes the unused ones
fade, is the same however many there are; gsplat's is the more for each one the fewer
they are. Until 13 December 2026 the faded ones stayed where they were and none were
added while half of those there were nearly transparent. On a long walk that stopped
the scene growing a few thousand steps in, and of what it had, less and less stayed in
use as the walk went on.

**Poses and brightness are learnt with the scene.** The headset's tracking drifts over a
walk, and its cameras expose each photo as they like. Each moment of a scan has a small
correction of its camera and each photo a gain and an offset for each colour, all learnt
from the same loss as the Gaussians. So is how the right camera sits beside the left,
which on our headset was up to a tenth of a degree from what the headset reports, and
less the longer it had been worn.

**Poses corrected from the photos: tried, and taken out.** For a day
[COLMAP](https://github.com/colmap/colmap) ran beside the training and gave the run in
progress cameras worked out from the photos themselves. On our headset that put the
cameras nearer where the photos were taken and left the scene as sharp as the
learning above already makes it (30.4 dB against 30.4 on a scan of 242 photos, 28.5
against 28.6 on a walk of 25 minutes, each held-out photo first lined up with the scene).
It helped only a scan whose poses had been spoilt on purpose, by a degree and 2 cm at
random, which no scan from a headset has shown. So it is not part of what runs;
[docs/pipeline.md](docs/pipeline.md) has what was measured.

More on each of these:

- [docs/headset-app.md](docs/headset-app.md): the app, what was measured on it, and why it does what it does
- [docs/pipeline.md](docs/pipeline.md): the path from a photo to a frame of Gaussians, stage by stage
- [docs/api.md](docs/api.md): the two servers' routes and the frame format
- [docs/deployment.md](docs/deployment.md): keeping a backend running, on your own computer or a rented one
- [docs/web-viewer.md](docs/web-viewer.md): the WebXR page the project began with
- [docs/online-reconstruction-plan.zh-CN.md](docs/online-reconstruction-plan.zh-CN.md) (Chinese): the design of walking on, and every experiment behind its numbers
- [docs/development-history.zh-CN.md](docs/development-history.zh-CN.md) (Chinese): how the project went, and what was hard

## In the headset

| Button | What it does |
|---|---|
| Trigger | Start a scan; pull again to finish it and start training |
| B / Y | Switch between the real room and the reconstruction, fading through black |
| Thumbstick press | Reset: stop training and forget the scene |
| A / X | Put the status panel away, and bring it back |
| Menu button (left controller) | Open and close the menu |

A status panel low in the view says what is going on and how far it has got. The menu has
everything the buttons do, a table-top hologram of the scene, a connection check, which
computer the headset is paired with, and the settings: training steps, the most Gaussians, the most photos in a scan, how sharp the
picture may be, and English or Chinese. Nothing that ends a task happens on one press:
finishing a scan, starting over, resetting and leaving each ask first.

## On the computer

The backend has a page of its own: "Open the dashboard" in Darkroom Backend's window, or
`http://localhost:6006/dashboard.html` on the computer that runs the servers.

![The backend's page while a made-up scan of two rooms trains](docs/dashboard.jpg)

(The picture is of a made-up scan of two rooms, sent by `scripts/synthetic_scan.py` as a
headset would send it, at the point where it walks on into the second room. The three
lines of the log were sent by hand: a made-up headset has no log of its own.)

- **What the headset is doing,** read off the requests it sends: scanning, a scan paused
  or handed over, walking on and adding photos, looking at the scene, idle, or not heard
  from. With it the photos as they arrive and the app's own log.
- **The scene as it trains,** in three dimensions, from the same frame stream the headset
  gets: free to turn, from above with the ceiling cut away, or as the headset sees it,
  following the head. Where each photo was taken and the way walked are drawn in it, and
  the headset itself where the head is now.
- **The training's figures:** the step, the Gaussians, the speed, how the held-out photos
  look over the run (the scan's own and those added since, apart), and what the run came
  to when it ends. In English or Chinese.

It draws on the graphics card that is training, so it is sparing: a frame of the scene a
second at the most, and nothing drawn unless something has changed.
A scan of 242 photos replayed with the page open the whole time came to 23.7 dB on
held-out photos, 30.4 with each first lined up, and 353,300 Gaussians; without the page,
23.9, 30.5 and 354,507, which is as far apart as two runs are anyway.

## Measured

On a Quest 3. Every eighth moment of a scan is held out of training, the photos of both
cameras together, and the figures are over all of them when a run ends.

| | |
|---|---|
| Drawing in the headset | 72 frames a second with 300,000 Gaussians held and 180,000 in view; 8.8 ms of GPU time a frame |
| A scan of 399 photos, 15,000 steps | 29.8 dB over 50 held-out views |
| A hallway, scanned and then walked: 567 photos, 391 of them added on the walk | 35,460 steps, 125,410 Gaussians, 26.9 dB over 72 held-out views |
| A flat of several rooms, scanned and then walked: 790 photos, 662 of them added | 49,680 steps, 295,630 Gaussians, 23.2 dB; 25.6 dB with each held-out photo first lined up with the scene |
| A walk of 25 minutes indoors, trained as it was made, with the depth sensor (app 2.1, 12 December 2026): 1,501 photos, 1,319 of them added | 76,240 steps in 48 minutes, 470,442 Gaussians, 25.1 dB over 188 held-out views; 28.6 dB with each first lined up; drawn at 72 frames a second for the most part, 49 at the lowest |
| The walk of 25 minutes replayed at its own pace | 84,240 steps in 51 minutes, 458,613 Gaussians, 24.8 dB over 188 held-out views; 28.6 dB with each first lined up |
| Training on an RTX 4060 Laptop GPU (8 GB) | 23 to 25 steps a second on those two walks; 42 on a synthetic scan of 40 photos |
| A frame on the wire | 30 to 43% of its raw size |

The first two walks are replays: the photos of a walk made in the headset, given to the
trainer again at the pace they were taken (`POST /scan/again`), with the settings as they
were on 12 December 2026. The third is what the headset and the laptop did on the evening
itself. The last three rows are replays too. The two of the scan are at four times its
pace with a quarter of the training, so their figures compare with each other and not
with the rows above; the walk is at its own pace with the app's training.

All of that was measured before 13 December 2026, when the rules for how many Gaussians
a scene has were changed (*As many Gaussians as the scene uses*, above). Six kept scans
replayed before and after, at four times their pace with a quarter of the training; the
held-out photos are each first lined up with the scene, and the Gaussians are those at
the end:

| | before | after |
|---|---|---|
| A scan of 242 photos | 30.4 dB, 354,000 Gaussians | 30.1 dB, 252,000 |
| A scan of 304 photos | 29.6 dB, 370,000 | 29.3 dB, 243,000 |
| A flat of several rooms, 790 photos | 25.1 dB, 169,000 | 25.4 dB, 404,000 |
| A walk indoors of 11 minutes, 1,032 photos | 27.2 dB, 164,000 | 28.7 dB, 366,000 |
| The walk of 25 minutes, 1,501 photos | 28.1 dB, 185,000 | 29.7 dB, 504,000 |
| A walk outdoors, 1,380 photos | 21.2 dB, 510,000 | 21.6 dB, 784,000 |

Before, a half to three quarters of those Gaussians were nearly transparent; after,
about a sixth. The walks took 15 to 37% longer to train. The 0.3 dB the two scans lose
is the replay's short training: with the app's own, the scan of 242 photos came to
30.9 dB before and 30.8 after.

A long walk gains more at the app's own training than at a quarter of it, and costs
more. The walk of 25 minutes, replayed at its own pace as in the table above, came to
31.2 dB with each held-out photo first lined up, where it came to 28.6, and to 25.3 dB
from the poses given, where it came to 24.8. It ended with 772,877 Gaussians, having
been at 1,175,943 on the way, and its 84,240 steps took 93 minutes where they took 51.
One run of each; [docs/pipeline.md](docs/pipeline.md) has the rest.

## Run it

Two things: the backend, on a computer with an NVIDIA GPU, and the app, on a Quest 3. The
app is built knowing no computer: it is paired with one by looking at a QR code that the
computer shows, and paired with another the same way, from its menu.

**The quick way, on Windows.** `darkroom-backend.exe` is the backend as one program
(`launcher/`; a GitHub workflow builds it, and a version's release carries it beside
`darkroom.apk`). Double-click it on a computer with an NVIDIA card. The first time it
downloads a Python environment of its own with PyTorch and gsplat (3 GB to download, 6 GB
on disk, in `%LOCALAPPDATA%\Darkroom`). Then it starts both servers and keeps them
running, walks you through setting up [Tailscale Funnel](https://tailscale.com/kb/1223/funnel)
with an account of your own, checks that the address is reached from outside, and shows
the pairing code under "Pair a headset". Install `darkroom.apk` on the headset, open it,
and look at the code.

**The backend by hand.** Tested on Windows 11 with an RTX 4060 Laptop GPU. gsplat has prebuilt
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
Then start both servers, and give them an address the headset reaches on any network with
[Tailscale Funnel](https://tailscale.com/kb/1223/funnel):

```bash
python scripts/run_local.py --public      # plain HTTP on port 6006, access token required
```

```bash
tailscale funnel --bg 6006                # a fixed HTTPS address for that port
```

The first run makes an access token and writes it to `scripts/local.env` as
`ACCESS_TOKEN`; `tailscale funnel status` shows the address. Every request must carry the
token. It is one token for one user: there is a single training run at a time, and
whoever has the token sees every scan. [docs/deployment.md](docs/deployment.md) has the
rest: starting it at every login, restarting it after a crash, taking new commits by
itself, and running it on a rented GPU instance instead. For a backend started this way,
`python scripts/pair_code.py` shows the pairing code (`pip install segno`), and the
backend's own page is at `http://localhost:6006/dashboard.html`, which asks for the token
once.

To check a running backend without a headset, send it a ray-traced scan through the same
upload, conversion, training and frame-stream path:

```bash
ACCESS_TOKEN=... python3 scripts/synthetic_scan.py https://<its address>
```

**The app.** With Unity 6000.7.0f1 and the headset on a cable, in developer mode (the
editor's path below is macOS's; on Windows it is
`C:\Program Files\Unity\Hub\Editor\6000.7.0f1\Editor\Unity.exe`):

```bash
UNITY=/Applications/Unity/Hub/Editor/6000.7.0f1/Unity.app/Contents/MacOS/Unity
$UNITY -batchmode -projectPath app -buildTarget Android -quit -executeMethod Darkroom.EditorTools.ProjectSetup.Configure
$UNITY -batchmode -projectPath app -buildTarget Android -executeMethod Darkroom.EditorTools.ProjectSetup.BuildAndroid
adb install -r app/Build/darkroom.apk
```

The first Unity command sets the project up for a Quest (OpenXR, Vulkan, the scene) and
is needed once; the second writes the APK. No address or token is built into it: the
first time it is opened it looks for a pairing code through the headset's left camera, and
keeps what it reads. "Computer" in its menu looks for another. The app logs its numbers
once a second: `adb logcat -s Unity | grep darkroom`.

**Your own address and token stay out of git.** `scripts/local.env` and
`app/darkroom.json` (the server for the Unity editor, where there is no camera to read a
code with) are not tracked. A pairing code holds the token too: do not post a picture of one. In a clone you push from, turn on
the hook that refuses a push carrying either of them:

```bash
git config core.hooksPath scripts/hooks
```

## Repository layout

```text
app/                    the headset app, a Unity project
  Assets/Darkroom/      Scanner.cs: the scan and the photos added on a walk
                        Depth.cs, DepthRead.shader: what the depth sensor measures, with each photo
                        LensPose.cs: where each camera sits in this headset
                        Pairing.cs: which computer the headset works with, read from a QR code
                        HeadTrack.cs: where the head was at a photo's own moment
                        Room.cs: the spatial anchors that hold the scene on the room
                        LsplStream.cs: the frame stream; ServerStatus.cs: the run's state
                        SplatCloud.cs, Splats.shader: draw the streamed Gaussians, sorted
                        SplatLayer.cs, SplatComposite.shader: on a smaller picture of their
                        own, laid over the eye's
                        DarkroomViewer.cs: ties them together
                        Headset.cs: floor-level tracking, the Gaussians' size, no boundary
                        Controls.cs: the buttons and the fade; Backdrop.shader: the black
                        Hud.cs: the status panel; Menu.cs: the menu, the settings and the
                        questions; Settings.cs; Panel.cs, Panel.shader: text on a background
  Assets/Darkroom/Icon/ the app's icon, as Android wants it; launcher/make_icon.py draws it
  Assets/Plugins/       zxing.dll: ZXing.Net, which reads the QR code
  Assets/Editor/        ProjectSetup.cs: set up for a Quest and build, from the command line
                        PairingCheck.cs: the check of the QR reading, without a headset
                        StreamCapture.cs: the command-line check behind app_check.py
                        PanelPreview.cs: a picture of the panels, without a headset
launcher/
  darkroom_backend.py   the backend as one Windows program: environment, servers, Tailscale, pairing code
  darkroom.ico          its icon; make_icon.py draws it, and the app's with it
server/
  live_server.py        training loop, frame packing, stream, recorder, HTTP API
  growth.py             a scene that grows while it trains: the parts that need no GPU
scripts/
  dev_proxy.py          receives scans, forwards /api, checks the access token, serves the pages
  dashboard.py          what the backend's own page is told: what the headset is doing, the graphics card
  webxr_scan.py         photos and head poses -> COLMAP workspace -> start training
  quest_cameras.json    lens calibration of our Quest 3, for photos sent without their own
  run_local.py          run both servers on one computer
  always_on.py          keep run_local.py --public running on Windows, and up to date
  pair_code.py          the QR code a headset is paired with a computer by
  synthetic_scan.py     send a ray-traced scan to a running server: a check with no headset
  growth_check.py       checks of growth.py, on any computer with numpy
  app_check.py          run the app's renderer in the Unity editor against a server
  pose_check.py         sets a scan's poses beside what its pictures say (feature matches)
  calibrate_scan.py     measures the camera-to-pose time offset on a recorded scan
  deploy_cloud.sh, setup_cloud.sh    put the backend on a cloud GPU instance
  deploy.sh, tunnel.sh, config.sh    the web viewer's setup with a GPU machine over SSH
  pull_capture.sh, quest_to_colmap.py    an OpenQuestCapture recording -> COLMAP workspace
  local.env.example     copy to local.env: your own addresses and access token (not tracked)
  hooks/pre-push        refuses a push that carries your address or token
viewer/                 dashboard.html, dashboard.js: the backend's own page, for the computer's screen
                        the rest: the WebXR page the project began with (docs/web-viewer.md)
  vendor/               three.js r180 and Spark 2.4.0
docs/                   see "How it works"
demo/                   how the demo footage was made: offline renders, shots, the cut
```

`demo/` is not needed to run anything; see [demo/README.md](demo/README.md).

## Limitations

- **Quality.** A walk through several rooms reaches 23 to 27 dB on held-out photos:
  recognisable, soft in the details. Learning the poses and the brightness is worth about
  0.6 dB of that. Of what a held-out photo still lacks when it is lined up to the scene, most is
  its own exposure; what the rest of the softness comes from has not been found.
- **Drift.** A photo's pose and its picture disagree by 0.6 degrees between photos taken
  seconds apart and by 1.2 between photos taken eight minutes apart. Over a walk of 25
  minutes, where the headset has the cameras and the shape COLMAP gave the walk from its
  photos are 2 to 3 cm apart at the median, 4 to 5 for the worst tenth.
- **A headset that tracks worse than ours.** What the training learns of each moment's
  pose takes up our headset's error, a fifth to a third of a degree. It did not take up a
  degree and 2 cm at random, put on a recorded scan on purpose: that scan came to 27.3 dB,
  each held-out photo first lined up, where it comes to 30.4 as it was scanned. COLMAP beside the training brought it to
  29.5, and was taken out all the same, no scan from a headset having needed it. Whether
  another headset would has not been tried.
- **The backend's page has not been watched with a headset on.** It has been tried on
  recorded scans given to the trainer again and on a made-up headset
  (`scripts/synthetic_scan.py`), which sends photos, depth and the head's path as the
  app does, but not the app's log, and does not press buttons. What the headset is doing
  is read off its requests, so a headset that is on and sends nothing shows as idle.
- **The rules for how many Gaussians a scene has are a day old** (13 December 2026) and
  have been run on replays of six kept scans, not with a headset on. A long walk now
  ends with several times the Gaussians in use that it had, and takes longer to train:
  the walk of 25 minutes, at the app's own training, 93 minutes for what took 51, with
  over a million Gaussians on the way. **The headset cannot draw what they build.** A
  lobby walked for 15 minutes, 1,126,279 Gaussians at that point of its training, was
  put up in the headset (`POST /api/show`) and drew at 13 to 19 frames a second with
  the picture at half size. It is not the number alone. A place seen in many photos
  fills with faint Gaussians, half of those drawn under 0.06 opaque where it was 0.10,
  and a headset pays by the pixel painted: from where the wearer stood each pixel is
  painted 265 times over, and in the lobby's replay 213 times where the rules of the day
  before gave 74, for 0.6 dB. Fewer Gaussians is not the way out, and was thrown
  out the same evening: a training held to fewer (`paint_most`: 54,366 Gaussians,
  painted 33 times over, 1 dB lower by the photos held out) looked in the headset like
  separate Gaussians and no scene, and sending the headset only the most opaque ones
  goes the same way (both are options that are off). Not painting what is hidden behind
  what is in front would save 21 to 45 percent by this computer's count, where three
  quarters are needed ([docs/headset-app.md](docs/headset-app.md)). What is left to try
  is a training that builds the scene out of Gaussians that are more solid and smaller,
  so that as many of them paint fewer pixels. Until then a long walk's scene is not
  smooth in the headset. Outdoors little fades,
  and nothing but the photos' allowance stops a scene growing: the replay of the walk
  outdoors went to 996,000 Gaussians and took a third longer, for 0.3 dB.
- **A slower computer builds a thinner scene.** How many Gaussians a new photo starts
  with goes by how far the scene has grown when it arrives, and that by how fast the
  training runs. On one walk, with the processor busy with something else, the run ended
  with a quarter fewer Gaussians and 0.35 dB lower.
- **One session.** A scene stays on the room only while the app runs. After leaving and
  coming back, the headset's coordinates are new ones.
- **Outdoors.** One walk outdoors has been replayed. Its held-out photos come to 19.0 dB
  where a hallway comes to 27.5 and a hall to 23.3, all three at a quarter of the app's
  training. Photos that are mostly sky and cloud, or treetops against the sky, are the
  worst, 14 to 16 dB, and lining such a photo up to the scene first does not help it: the
  scene itself has no way to hold clouds that move, leaves that fine, or a sky that is
  infinitely far. That would take a layer of its own for the sky, which there is not.
- **One user.** One access token, one training run at a time.
- **How far the depth sensor is trusted is a first value.** The server takes the
  sensor's distances within 4 m and the two cameras' beyond. On a headset the sensor
  agreed with a third measure to 1 or 2% out to 3 m; farther off there were too few
  points to tell. What the sensor adds does not show in the figures: the walk of 25
  minutes, replayed as if it had brought no depth, came to 24.8 dB where it comes to 24.8
  with it.
- It has been run on one Quest 3, and the web page before it on one Quest 3S as well.
  The 16 ms between a photo's timestamp and the moment it was taken, and the angle
  between the two cameras, were measured on that one. The angle is learnt again on every
  scan; the 16 ms is not measured again.

## Credits

- [gsplat](https://github.com/nerfstudio-project/gsplat) for differentiable Gaussian rasterisation and densification
- [Spark](https://github.com/sparkjsdev/spark) for Gaussian splat rendering in three.js and WebXR, and its 16-byte layout
- [three.js](https://threejs.org/)
- [COLMAP](https://github.com/colmap/colmap), which the headset's poses, its cameras' calibration and its photos' timestamps were measured against; it is not part of what runs
- [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture), whose recordings and lens-pose convention the first working pipeline was built on

Early tests used a gsplat installation that already existed on a GPU machine and three
test scenes shot with a phone; neither is in the repository.

## Third-party code

See [third-party notices](THIRD_PARTY_NOTICES.md) for the licenses and copyright notices
for the browser bundles, their embedded dependencies, and adapted source code.
