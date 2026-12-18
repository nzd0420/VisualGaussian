# Technical pipeline

English | [简体中文](pipeline.zh-CN.md)

How a scan becomes a reconstruction that forms around the person who made it, stage by
stage. The numbers are the code's; what was measured with them is in the
[README](../README.md) and in [headset-app.md](headset-app.md).

## Overview

```text
Quest 3 (the app in app/)
   │  1. JPEG photos, each with the head's pose    ▲ 4. Gaussian frames (difference, deflated)
   ▼  HTTPS, at the address Tailscale Funnel gives the computer
A computer with an NVIDIA GPU
   scripts/dev_proxy.py: receives the scan, builds the training scene, forwards /api
   │  2. a COLMAP workspace in scenes/             ▲ 3. HTTP stream
   ▼                                               │
   server/live_server.py: gsplat training
```

The headset captures and displays. Both servers run on the one computer
(`scripts/run_local.py` starts them): the first receives and converts, the second trains.

## 1. Capturing on the headset

- **Photos.** The app reads both passthrough cameras and takes a photo with each about
  every 450 ms, scaled down to 1024 pixels a side at most and encoded as JPEG (quality
  88), up to 240 photos in a scan unless the settings say otherwise.
- **Poses.** The head's pose is noted on every frame, and each photo brings the head as
  the headset tracked it at the photo's own timestamp.
- **Filtering.** No photo is taken while the head turns faster than 40° a second, and
  none of a view that is photographed already.
- **Depth.** What the headset's depth sensor measured comes with the photos
  (`POST /scan/depth`).
- **Upload.** Photos are sent as they are taken (`POST /scan/frame`), each with its
  camera's intrinsics and where the camera sits in the head; the head's poses around
  each photo are sent when the scan ends (`POST /scan/finish`). Photos taken after
  that, on a walk, go the same way with pieces of the head's path (`POST /scan/path`)
  and join the run in progress.

[headset-app.md](headset-app.md) has the app's side of this in full.

## 2. Receiving the scan and building the training scene

`scripts/dev_proxy.py` is the server the headset talks to. It checks the access token on
every request, forwards `/api/*` to the training server beside it, and serves the
backend's own page.

- **Receiving a scan.** Photos go to `captures/<scan>/`, each with a line of metadata:
  which camera, its number, its timestamp, and what came with it.
- **Building the training scene** (`scripts/webxr_scan.py`). This is what replaces COLMAP.
  - A photo's camera pose is the head's pose at the photo's moment, combined with where
    that camera sits in the head. The app reads the lens positions and the intrinsics
    from the headset it runs on and sends them with each photo; a photo sent without
    them gets those of our headset, in `scripts/quest_cameras.json`.
  - A photo that brings no head of its own is given one from the head's path,
    interpolated to its timestamp less a latency (position linearly, rotation
    spherically): 15 ms unless the sender names another, measured with
    `scripts/calibrate_scan.py`.
  - Coordinates go from WebXR's axes, which the app sends in (y up, z towards the
    viewer), to COLMAP's (y down, z forward).
  - The result is written directly as a COLMAP workspace into `scenes/`, where the
    training server reads it. No feature matching and no structure-from-motion run
    stand before the training, or beside it (see "Correcting the poses from the
    photos"). The starting points, 40,000 of them, are where the headset's depth sensor
    measured the room, on a scan that brings depth (the app does, from 2.0), and for
    the rest scattered at random along the cameras' view rays.
- **Starting the training.** `POST /api/start` to the training server; from then on
  every `/api/*` request of the headset is forwarded to it.

## 3. Training

- gsplat 1.5 with the MCMC densification strategy, up to 300,000 Gaussians for a scan
  (what the headset can render) and up to 2,000 more for each photo of a walk beyond it,
  spherical harmonics of degree 0, 7000 steps by default.
- The loss is 0.8·L1 + 0.2·SSIM, plus what each Gaussian is charged for its opacity and
  for its size.
- On an RTX 4060 Laptop GPU (8 GB): 42 steps a second on a synthetic scan of 40 photos,
  23 to 25 on a walk of 25 minutes; the README's "Measured" has the runs.

### How many Gaussians a scene has

MCMC adds Gaussians a twentieth at a time, each new one beside one that is there, and
charges every Gaussian for its opacity and its size, so that those the photos have no
use for fade out. gsplat then moves each faded one beside a solid one, which halves the
solid one. With more Gaussians than a scene could use, a walk through several rooms
dissolved into haze twice that way (5 December 2026). From then on two rules kept a run
from it: of the faded, no more than a twentieth of the Gaussians in use were moved at a
time and the rest stayed where they were; and none were added while half of those there
were nearly transparent.

On 12 December a walk indoors of 11 minutes (1,032 photos), trained as it was made,
stopped growing at step 4,250 with 224,416 Gaussians and room for 1,068,840, and was
still at that number 30,000 steps later. The second rule had stopped it. And of what it
had, less was in use the further the walk went: about 110,000 Gaussians with an opacity
over 0.02 when it stopped growing, 70,000 some 19,000 steps and 600 photos later, the
rest faded and left where they were. Replays of earlier walks show the same when looked
at again: the longer the walk, the fewer in use at its end.

Three things were changed (13 December 2026).

- A Gaussian that has faded out (opacity 0.005 or less) is taken out of the scene, every
  100 steps, for as long as the run goes. The last ones take the places of those taken
  out, so all the rest keep their rows and a frame is still a small difference from the
  one before it. A frame has always said how many Gaussians it holds, and the app and
  the backend's page both take a frame with fewer than the last.
- The rule that stopped adding is gone, and so is the most a scene could come to (four
  times the number set). What is left is what the photos allow.
- What a Gaussian is charged no longer goes by how many others there are. gsplat charges
  the mean over the Gaussians there are, so each one pays the more the fewer they are;
  with the faded ones gone there were fewer, and fewer of those lasted. Each is now
  charged as in a scene of 600,000 (`charge_over`).

What it came to, on kept scans replayed at four times their pace with a quarter of the
training (held-out photos, each first lined up to the scene, and the Gaussians at the
end):

| | before | deleting, no stop, no most | and the same charge for each |
|---|---|---|---|
| A scan of 242 photos | 30.4 dB, 354,000 | 29.8 dB, 152,000 | 30.1 dB, 252,000 |
| A scan of 304 photos | 29.6 dB, 370,000 | | 29.3 dB, 243,000 |
| A flat of several rooms, 790 photos | 25.1 dB, 169,000 | | 25.4 dB, 404,000 |
| The walk of 11 minutes, 1,032 photos | 27.2 dB, 164,000 | 27.9 dB, 185,000 | 28.7 dB, 366,000 |
| A walk of 25 minutes, 1,501 photos | 28.1 dB, 185,000 | | 29.7 dB, 504,000 |
| A walk outdoors, 1,380 photos | 21.2 dB, 510,000 | | 21.6 dB, 784,000 |

Before, a half to three quarters of the Gaussians at the end were nearly transparent: on
the walk of 11 minutes, 46,000 of the 164,000 were in use. After, about a sixth are.
None of the six runs dissolved. The walks took 15 to 37% longer to train, the one
outdoors the longest: little fades out there, so the scene went to 996,000 Gaussians
before its end, for 0.3 dB. Nothing but the photos' allowance stops that.

How large the charge is, on the walk of 11 minutes and on the scan of 242 photos: as in
a scene of 300,000, 28.3 and 30.1 dB; of 600,000, 28.7 and 30.1; of a million, which is
what gsplat's own default comes to, 28.5 and 30.1, with a quarter more Gaussians than at
600,000. Charging only the Gaussians that a step's photo has in sight was tried as well:
898,000 Gaussians on the walk for 28.2 dB, and 30.0 on the scan. Leaving the faded in
the scene over the last stretch of a run, where no more are added, made no difference
on one scan (30.1 dB) and was worse on the other (29.1 against 29.3).

The two scans lose 0.3 dB in that table, where one such replay differs from the next by
0.1. It is the pace of the replay. A Gaussian taken out is not put back at once, so a
scene grows more slowly than it did, and a run of 8,000 steps ends while it is still
growing. With the app's own training, 18,480 steps for the scan of 242 photos, the scan
came to 30.9 dB before and 30.8 after.

The walk of 25 minutes was replayed at its own pace too, with the app's own training
(84,240 steps). Before: 28.6 dB with each held-out photo lined up, 24.8 dB from the
poses given, 458,613 Gaussians of which some 58,000 were in use, 51 minutes. After:
31.2 dB and 25.3 dB, 772,877 Gaussians at the end and 1,175,943 on the way, 93
minutes, at 15 steps a second where it had been 28. So with the training a headset
really gets, a long walk gains more than the table shows, 2.6 dB, and takes most of
twice as long.

One run of each. None of it has been run with a headset on.

### Correcting the poses from the photos: tried, and taken out

The headset's poses are a fifth to a third of a degree and half a centimetre out or so
against the pictures, and the pictures know better. So for a day (12 December 2026) [COLMAP](https://github.com/colmap/colmap)
ran beside the training for the app's scans, with the headset's poses to start from:
features and matches as the photos came in, between photos the headset's poses said were
near each other; once the scan was training, points triangulated from those poses and a
bundle adjustment, the two cameras of a moment as one rig; and the cameras that came of
it given to the run in progress, again each time a walk had grown by a fifth. The run
took the first result whole, and after that kept the cameras it had settled itself and
placed the rest among them as COLMAP had them sitting against their neighbours.

What it came to, on scans replayed (held-out photos from where they are said to be
taken, then with each first lined up to the scene, which is how sharp the scene is):

| | without | with |
|---|---|---|
| A scan of 242 photos | 23.7 dB, 30.4 dB | 26.4 dB, 30.4 dB |
| A scan of 304 photos | 25.7 dB, 29.5 dB | 27.6 dB, 29.6 dB |
| A flat of several rooms, 790 photos | 23.0 dB, 25.1 dB | 24.0 dB, 25.2 dB |
| A walk of 25 minutes, 1501 photos | 24.8 dB, 28.1 dB | 25.4 dB, 27.9 dB |
| The same walk at its own pace, with the app's own training | 24.8 dB, 28.6 dB | 25.8 dB, 28.5 dB |
| The scan of 242 photos, its photos' clock put 30 ms out | 24.4 dB, 30.3 dB | 25.7 dB, 30.4 dB |
| The scan of 242 photos, its poses made a degree and 2 cm worse at random | 21.3 dB, 27.3 dB | 23.9 dB, 29.5 dB |

All but the fifth row are at four times the pace the scan was made at, with a quarter of
the training, and one such run differs from the next by about 0.1 dB. A walk outdoors of
1380 photos was replayed too, and at that pace COLMAP did not get beyond the photos of
the scan itself, so it says nothing either way.

So on our headset it put the cameras nearer where the photos were taken (the first
figure, which is of held-out photos from the poses given) and left the scene as sharp as
it was (the second): what the trainer learns for each moment's pose had taken up as much
already, and a clock 30 ms out as well. It made the scene itself better only where the
poses had been spoilt on purpose, each moment by a degree and 2 cm at random, which is
several times what the headset's are out. No scan from a headset showed that. Against it stood
what it cost: a program of 120 MB to fetch, half the processors while a scan trains (on
all of them the training ran slower and ended with a quarter fewer Gaussians), 35
minutes of processor time on the walk, and a second opinion on every camera for the
trainer to weigh. It was taken out. What stayed is what it was used to measure: how the
right camera sits beside the left, which the trainer learns on every scan and COLMAP's
adjustment agreed with to 0.03° or better on three scans, and the 16 ms between a photo's
timestamp and its moment ([headset-app.md](headset-app.md)). The code is in the
repository's history up to commit `29af162` (`scripts/refine.py`).

## 4. Streaming back and showing it live

A frame is published every 20 steps. The problem: a raw frame is close to 5 MB, and the
link the project began on, to a GPU machine on another continent, carried about
1.2 MB/s.

- **Packed on the GPU.** All Gaussians are encoded into the 16-byte layout the Spark
  renderer uses internally: colour and opacity in 4 bytes, the centre as three float16,
  the rotation in 3 bytes, the log-scales in 3 bytes. 300,000 Gaussians are 4.8 MB. The
  headset writes a frame into GPU memory without parsing it.
- **Only differences are sent.** Each frame is subtracted byte by byte from the previous
  one, rearranged by column so that like fields sit together, and deflated. Twenty steps
  change little, so a frame ends up at 30–43% of its raw size.
- **Flow control by acknowledgement.** The headset acknowledges each frame it has drawn.
  The server sends a new frame only while the unacknowledged bytes are below a window,
  which starts at 600 KB and grows or shrinks by 15–20% according to how long
  acknowledgements take. On a slow link the effect is that intermediate frames are
  skipped and the newest is sent, instead of a backlog building up.
- **Updated in place.** The app inflates the frame, adds it to the previous one and
  writes the result over the same GPU buffer (`LsplStream.cs`, `SplatCloud.cs`). The
  backend's page does the same in a browser: `DecompressionStream`, the same
  `PackedSplats` buffer, and `mesh.updateVersion()` so that Spark uploads the texture
  again. Nothing is created or destroyed from one frame to the next.

### Update rate, measured

On that first link, with the web page the project began with as the viewer:

| Phase | Model updates | Limited by |
|---|---|---|
| First 1000 steps | 5 per second (every 20-step frame arrives) | training speed |
| After that | 1.5–2 per second | the network (more Gaussians, larger frames) |

Two rates are easy to confuse here. One or two per second is how often the *model*
changes. The headset's own rendering rate is unaffected: between two updates, turning the
head or walking redraws the current Gaussians at the display's refresh rate.

## Why the Gaussians come back in place

The camera poses come from the same head tracking that later displays the result, so the
trained scene is in the headset's coordinate system from the start. The server normalises a scene when
it loads it and sends the inverse transform (`to_world`) along with the scene's
description; with that applied, the Gaussians land where the real things are, at 1:1
scale, with no registration step.
