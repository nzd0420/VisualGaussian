# Technical pipeline

English | [简体中文](pipeline.zh-CN.md)

How a scan becomes a reconstruction that forms around the person who made it. The numbers
come from the code and from the "Measured" section of [web-viewer.md](web-viewer.md).
It follows a scan made in the web page the project began with; the native app sends the
server the same things, and from the second stage on the path is the same.

## Overview

```text
Quest 3S browser (one WebXR page)
   │  1. JPEG photos + head poses            ▲ 4. Gaussian frames (difference, deflated)
   ▼  HTTPS (public tunnel, or USB)          │
Computer in between (scripts/dev_proxy.py: web server, conversion, forwarding)
   │  2. rsync over SSH                      ▲ 3. HTTP stream, through an SSH port forward
   ▼                                         │
GPU machine (server/live_server.py: gsplat training)
```

Each machine does one thing. The headset captures and displays, the computer in between
converts and relays, the GPU machine trains.

## 1. Capturing on the headset

- **Photos.** During the AR session the page opens both passthrough cameras with
  `getUserMedia` (1728×1728, 30 frames per second). From each camera it takes a frame
  every 450 ms, scales it to 1024×1024 and encodes it as JPEG (quality 0.88), up to 240
  photos per scan.
- **Poses.** On every XR frame, about 90 times a second, the page records the head pose,
  stamped with `frame.predictedDisplayTime`.
- **Filtering.** No photo is taken while the head turns faster than 50° per second, or
  when there has been no pose for 150 ms. That avoids blurred photos and photos that
  cannot be placed.
- **Upload.** Photos are sent as they are taken (`POST /scan/frame`); the pose history is
  sent once, when the scan ends (`POST /scan/finish`).

## 2. The computer in between

`scripts/dev_proxy.py` plays four parts.

- **Web server.** WebXR and the cameras both require a secure origin. The headset reaches
  port 8090 either through an HTTPS tunnel (wireless) or through `adb reverse` (USB, which
  makes it `localhost`).
- **Receiving a scan.** Photos go to `captures/<scan>/`, each with a line of metadata:
  which camera, its number, its timestamp.
- **Building the training scene.** This is what replaces COLMAP.
  - For each photo, the head pose is interpolated to the photo's timestamp minus 15 ms
    (position linearly, rotation spherically). The 15 ms is the camera's delay, measured
    with `scripts/calibrate_scan.py`.
  - Applying that camera's position and orientation relative to the head gives the camera
    pose; the intrinsics are scaled to 1024 pixels. This calibration is read out of the
    headset with `adb shell dumpsys media.camera`.
  - Coordinates go from WebXR (y up, z towards the viewer) to COLMAP (y down, z forward).
  - The result is written directly as a COLMAP workspace. No feature matching and no
    structure-from-motion run stand before the training (for the app's scans COLMAP
    comes in beside it: see "The poses corrected meanwhile"). The starting points, 40,000 of them, are where the
    headset's depth sensor measured the room, on a scan that brings depth (the app does,
    from 2.0), and for the rest scattered at random along the cameras' view rays.
- **The only way to the GPU machine.** The GPU machine needs no public port, only SSH from
  this computer. The workspace is copied with `rsync` into the server's scenes folder,
  and training is started through an SSH port forward (local 8765 to the server's 8765).
  From then on every `/api/*` request of the headset is forwarded the same way.

## 3. Training

- gsplat 1.5 with the MCMC densification strategy, at most 300,000 Gaussians (what the
  headset can render), spherical harmonics of degree 0, 7000 steps by default.
- The loss is 0.8·L1 + 0.2·SSIM, plus regularisers on opacity and scale.
- 50 to 100 steps per second, depending on how many Gaussians there are.

### The poses corrected meanwhile

What follows was added for the app's scans, where the two servers are on one computer.
The workspace of the stage before is still written without any structure-from-motion run
and training still starts on it at once. But the headset's poses are a third of a degree
and half a centimetre out or so, and the pictures know better, so
[COLMAP](https://github.com/colmap/colmap) corrects them beside the training
(`scripts/refine.py`), with the headset's poses to start from:

- **As the photos come in:** features in each, and matches between it and the photos the
  headset's poses say are near it (the 16 nearest that look the same way within 60°, and
  the five before and after). Nothing is searched for, which is most of what makes a
  reconstruction from nothing slow.
- **Once the scan is training:** points are triangulated from the poses as given, and a
  bundle adjustment moves the cameras, the two of a moment as one rig whose right camera
  sits beside the left in a way that is one more unknown for the whole scan. The
  intrinsics stay the headset's.
- **Back on the headset's coordinates:** an adjustment is free to put its answer anywhere
  and at any size, so the result is laid on the camera positions the headset gave with a
  similarity (the cameras that fit worst left out). A photo that the pictures turn more
  than 3° from where the headset had it, or put 6 cm further off than they put the photos
  taken just before and after it (or four times what is usual in the scan, where that is
  more), or that is seen with fewer than 30 points, is left out of it; a result that places fewer than six photos in ten is not used at all. A walk is
  worked out again each time it has grown by a fifth, and once more when it stops.
- **Into the run in progress:** `POST /api/poses`, with all the cameras. The first time,
  with the scene only begun, the trainer takes them as they are. After that it takes from
  them how one camera sits against those taken about it, and not where the whole of them
  is. A camera it has had from the pictures before, or has trained on ten times since it
  was given, stays where the trainer has it: with what the trainer learns for each
  moment, that is where its own scene shows the photo best, and no pose from outside is
  better. Each of the rest (the photos added since, and those held out, which nothing
  trains on) is put among the twelve settled cameras taken nearest it in time, as the
  pictures have it sitting against them. A settled camera is given up only when the
  pictures have it 0.3° or 1 cm from where the trainer does: that is a pose the headset
  gave so far out that learning has not put it right, which ours seldom gives and
  another's may.
- **Why not simply COLMAP's cameras.** That was tried first, four ways. On a walk of 25
  minutes COLMAP's shape of the whole, laid on the headset's as well as one shape lies on
  another, is 2 to 3 cm from it at the median and 4 to 5 for the worst tenth, and other
  each time the walk is worked out. A scene that
  was made to follow it came out no sharper (below), so the scene is left where the
  headset has it: that is where it is drawn, and where the photos still to come are
  placed.
- **Beside the training, not in its way.** COLMAP takes every processor it is given, and
  a run whose own work between steps waits on the processor trains more slowly and ends
  with fewer Gaussians: with COLMAP working beside it and giving it nothing, a walk of
  1501 photos came out 0.35 dB worse, each held-out photo first lined up, than with
  COLMAP not running. So COLMAP runs at a lower priority and on half the processors.
- **And the photos' clock:** a photo given a moment that is a little out has a pose that
  is out by that little times how fast the head was turning, about the axis it turned on.
  Fitted over the scan, the difference between the corrected cameras and the head's path
  says how many milliseconds the photos' moments are out, and how surely. From 8 ms,
  known to 2, the photos that follow get their poses at the corrected moment.

What it comes to, on scans replayed at the pace they were made (held-out photos from
where they are said to be taken, then with each first lined up to the scene):

| | without | with |
|---|---|---|
| A scan of 242 photos | 23.7 dB, 30.4 dB | 26.4 dB, 30.4 dB |
| The same, the headset's poses made a degree and 2 cm worse at random | 21.3 dB, 27.3 dB | 23.9 dB, 29.5 dB |
| A walk of 25 minutes, 1501 photos | 24.8 dB, 28.1 dB | 25.4 dB, 27.9 dB |
| The same walk at its own pace, with the app's own training | 24.8 dB, 28.6 dB | 25.8 dB, 28.5 dB |

On our headset, then, it puts the cameras right (each was 5 mm and 0.3° from where the
headset had it among its neighbours, at the median) and leaves the scene as sharp as the
trainer's own learning had already made it. Where the headset's poses are worse than
that learning can make up for, the scene itself is the better for it. The scan of 242
photos took COLMAP 63 s of processor time in all, in two workings out. On the walk at its
own pace (the other rows are at four times the pace, with a quarter of the training)
COLMAP gave the run its cameras twelve times, was a third of the photos behind at the
most, and had the whole walk worked out ten minutes after it ended: 35 minutes of
processor time, 23 of them the adjustment. The training took 53 minutes where it takes
51 without. Without COLMAP on the computer, none of this happens and a scan trains as
before.

## 4. Streaming back and showing it live

A frame is published every 20 steps. The problem: a raw frame is close to 5 MB, and our
link carried about 1.2 MB/s.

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
- **Updated in place.** The browser inflates the frame with `DecompressionStream`, adds it
  to the previous one, overwrites the same `PackedSplats` buffer and calls
  `mesh.updateVersion()` so that Spark uploads the texture again. There is one mesh for
  the whole session; nothing is created or destroyed.

### Update rate, measured

| Phase | Model updates | Limited by |
|---|---|---|
| First 1000 steps | 5 per second (every 20-step frame arrives) | training speed |
| After that | 1.5–2 per second | the network (more Gaussians, larger frames) |

Two rates are easy to confuse here. One or two per second is how often the *model*
changes. The headset's own rendering rate is unaffected: between two updates, turning the
head or walking redraws the current Gaussians at the display's refresh rate.

## Why the Gaussians come back in place

The camera poses come from the head tracking of the same AR session, so the trained scene
is in the headset's coordinate system from the start. The server normalises a scene when
it loads it and sends the inverse transform (`to_world`) along with the scene's
description; with that applied, the Gaussians land where the real things are, at 1:1
scale, with no registration step.
