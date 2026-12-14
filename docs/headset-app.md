# The headset app

English | [简体中文](headset-app.zh-CN.md)

`app/` is the native app for the headset. It took the place of the web page the project
began with ([web-viewer.md](web-viewer.md)). It scans, and it shows what is trained: it
follows the same frame stream, decodes the same 16-byte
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
yet), new Gaussians are started along its rays. How far along: within a few metres, as far as
the headset's depth sensor measured there (Depth, below); past that, as far as the
headset's two cameras measure between them: the photo is compared with the one the other
camera took at the same moment, 6 cm to the side. What is too far off to tell that way,
where the two photos show it in the same place, is put 30 m away, and a bare wall out of
the sensor's reach takes the distance of the nearest edge that can be measured. Every photo to train on makes the run 60
steps longer and is owed one and a half times as many Gaussians as a photo of the scan
has, and not more than 2,000: with 300,000 set and 240 photos to train on in the scan,
1,875 a photo. The Gaussians started for a photo move at 30% of the rate a run starts
with and settle from there; those that were there keep the rate they had come down to,
so what is built stays as still as in a run that takes no more photos, while the new
part takes shape. After the last photo the run goes on for half a plain run's length. There is no most the
scene may come to beyond what its photos allow, and a Gaussian that has faded out is
taken out of it, so however far you walk, the scene holds what it uses. So the
scene grows where you go, while the first room keeps training. Looking round the
room already scanned takes almost nothing, and standing in one place takes nothing,
however much you look round: a place is photographed by walking in it. It works after the run has finished too: it is taken up again. "Add photos
as I walk on" in the menu turns it off and on, and the status panel counts the photos
added. A server from before this was written is noticed and simply not sent any.

**Pairing.** The app is built knowing no server. A headset with none looks for a pairing
code as soon as it is opened: a QR code holding a server's public address and access
token, shown by Darkroom Backend on the computer (or by `scripts/pair_code.py`). Three
times a second the left passthrough camera's picture is searched for it (`Pairing.cs`,
with ZXing.Net); what is read is kept on the headset and used from then on. "Computer" in
the menu looks for another code, and the computer there is stays until one is read; then
what was being scanned or shown is given up, as by a reset. In made-up camera pictures
(`scripts/pair_code.py --check`, read in the Unity editor by `PairingCheck`) a code is
read from across a desk, out of focus, in glare and with the screen turned 35 degrees
away, and not at 40. A Quest 3 has read it off a laptop's screen with its own camera and
paired by it (app 2.0 and 2.1, December 2026).

**Depth.** From app 2.0 the photos of each moment go with what the headset's depth
sensor measured at that moment: a grid of 64 by 64 points of the left eye's depth map,
those between 0.25 and 8 m off, in the room's coordinates (`Depth.cs`,
`DepthRead.shader`; 49 kB a moment at the most). The sensor measures what the two cameras
cannot: a bare wall, a door, a polished floor. It runs only while photos are taken. The
headset asks leave for it once, as "spatial data" (`com.oculus.permission.USE_SCENE`);
refused, or on a headset that gives no depth, photos go as they did before, and the
Depth row of the status panel says why. The server starts the scan from these points,
in the photos' colours and one to a 3 cm cell, where it used to start from guesses along
the view rays, and gives each photo added afterwards the distances of the points it
sees; the two cameras then measure only the parts of the photo the sensor said nothing
of. Points farther than 4 m from the camera are left to the two cameras. That figure is
a first value: a scan's summary (`depth_check` in `quest_capture.json`, and the scan's
status) says how far the sensor and the two cameras agree, under 2 m, from 2 to 4 and
from 4 to 8, and is what to set it by.

On the first scans made with it (a Quest 3, 11 and 12 December 2026) the scans started
from the sensor's points, and on a walk of 25 minutes the 1,319 photos added came with
its distances. Where both measure, the two cameras put things farther off than the
sensor does, and more so the farther: by 1.5% under 2 m and by 18% from 4 to 8 m on that
walk. A third measure settled which was out: the same camera's photos from two places on
the walk, half a metre apart where the two cameras are 6.4 cm apart, agree with the
sensor to 1 or 2% out to 3 m. So it is the two cameras, by the angle between them, which
is not quite what the headset reports (see "How the right camera sits" below). Past 3 m
that walk had too few points to tell by, and the 4 m stands as it was.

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
no. While a scan is being sent the trigger does nothing. Between a scan going to the
server and the first frame of its scene coming back the panel says "Training, waiting for
the first frame", and the trigger asks as it does once the scene is there. A run that
stops on an error shows the error's last line under "Training failed", and the thumbstick
clears it without a question, there being nothing to lose. (On the first scans made with
2.0 and 2.1, when the backend's training stopped at its first step, the panel said
"Ready, no scene yet", the trigger started a new scan unasked and the thumbstick did
nothing. The app with these four put right has been built and not yet run on a headset.)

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
path and the lens positions. Those differ a little from one headset to the next, so the
app asks Android for its own headset's (the lens pose of its two cameras, `LensPose.cs`)
and sends them with each photo, as it sends the photo's intrinsics; a photo without them
gets those of our headset, in `scripts/quest_cameras.json`, and the scan's status says
which were used (`lens_pose`). On our headset the two should be the same numbers, the
file having been read from the same place over adb, and they are: what the app read
there is the file's to within a millimetre and 0.04 degrees, and the server used it.
The head poses go out in WebXR's axes, with z flipped from Unity's.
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

**A photo's own moment.** Up to 2.1 a photo was taken to be from 50 ms before the app had
it. The picture's timestamp was never used: it comes in nanoseconds, and the app compared
it as seconds, found no clock it fitted, and fell back on the 50. Read as it comes, it
makes a picture 32 ms old on average when the app has it, anywhere from 23 to 57. Set
against cameras that COLMAP worked out from the pictures themselves, the
photos of a scan of 244 were taken 16.0 ms before their timestamps, known to 0.4 ms; and
pairs of the same photos set against each other by feature matches alone, as
`pose_check.py` does, say 16 as well (12 to 22).
So the 50 was right on the average and 5 ms out for a photo. With each photo's moment
taken as 16 ms before its timestamp, what the head's turning leaves between the path and
the pictures falls from 0.21° to 0.16°, and the app now does that, with the 50 for a
timestamp it cannot read. On the first scan made with the app that does so (304 photos)
the same measure put the photos' moments 0.7 ms out, known to 0.4. The 16 is one
headset's on one evening: what moment of an exposure a timestamp marks is written
nowhere, and nothing measures the offset again on a scan. A scan given a clock 30 ms out
on purpose trained to within 0.1 dB of itself, what the trainer learns of each moment's
pose taking that up. Each photo goes with how old its timestamp made it (`age`; "picture
stamps" in the app's log). How long it was exposed, this headset does not say.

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

**How the right camera sits beside the left** is learnt too, one small turn and move for
all its photos (`seat` in `Fits`, the option `seat_rate`). The headset reports where its
two cameras sit, and on ours the angle between them was a tenth of a degree from that
when it was put on and 0.03° after twenty minutes of wear (0.098, 0.102, 0.081, 0.039
and 0.026° over five parts of one walk): that is the distance by which the two cameras
out-measured the depth sensor, above. A correction of a moment cannot make up for it,
being shared by the two cameras; this one is the right camera's alone. On a scan of 242
photos the run learnt 0.10° about the vertical, and COLMAP's adjustment of the same
photos, which knows nothing of the run, gave 0.07°.

**The poses corrected from the pictures: tried, and taken out.** All of the above takes
the headset's poses and bends them a little. The pictures can say where they were taken
outright, which is what COLMAP is for, and for a day it ran beside the training and gave
the run its cameras. On this headset the scene came out as sharp without it, and it was
taken out: [pipeline.md](pipeline.md) has the figures. A fitted figure can be taken
apart: `final.fitted` also gives the held-out photos lined up only, and matched in
brightness only.

**How PSNR is measured changed with this.** Every eighth moment of a scan is held out,
and the two photos the two cameras take at one moment are now held out together. Before,
a held-out photo had its twin from the other camera, 6 cm away, in the training set, and
the figure shown while training came from two held-out views only (it still does: that
one is for watching). The figure to rely on is `final` in `/api/status`, over every
held-out view once a run ends. On the scan above the old way gave 20.8 dB and this gives
17.2. The figures under "Measured" in [web-viewer.md](web-viewer.md) are from before the change and flatter the web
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
heavy.) At 100 percent the detour changes no pixel.

**A long walk's scene is more than the smallest picture saves.**
A lobby walked for 12 minutes came to 1,126,279 Gaussians (13 December 2026), half of
those drawn under 0.06 opaque, and from where the wearer had stood each pixel of an
eye's picture is painted 265 times over (the median of 44 places; 558 at the most). In
the headset it draws at 13 to 16 frames a second at 50 percent with 520,000 to 640,000
in view.

Where the time goes, by the app's own measurement (Settings, "Measure the drawing
cost") and the headset's log, which agree within a third: 50 to 70 ms of GPU time a
frame at 50 percent and 140 to 195 at 100, and 13 ms with every quad shrunk to a point
so that nothing is painted. About three quarters is the painting of pixels. A lighter
shader does not make it faster (every pixel painted alike: no change), so it is at
what the GPU paints. And the GPU is held back: with passthrough on, a Quest 3 runs it
no faster than its second level, 456 MHz of 640, whatever an app asks for (Meta's
"CPU and GPU levels"; a build that asked for the highest was told yes and the
headset's log went on saying level 2), and until version 3.4 this app had passthrough
on from start to end, behind the black sheet too, so that the boundary stayed hidden.

What was tried that night, in the headset with builds made for it unless said:

- **Where a Gaussian falls worked out once a frame**, by a compute shader, in place of
  every corner of every quad working it out (`Resources/SplatProject.compute`). The
  GPU's time did not fall (109 ms against 102 at 70 percent, measured back to back; 61
  against 62 at 50 another time). But the wearer, who before had the scene lagging
  behind a turning head and frames dropped, found the lag gone and only the frame rate
  low. Why is not known. It was taken up for that, and since 3.4 it is the only way
  the app draws. Drawn both ways in the Unity editor on this computer, a saved scene
  gave the same picture but for rounding: about a pixel in a thousand differed, by a
  few levels of 255. The old way and that check are in the repository's history
  (commit `802e000`), not in the code.
- One triangle a Gaussian in place of a quad: slower (177 to 190 ms at 100 percent
  against 142 to 154).
- Quads wholly off an eye's picture not handed to the GPU: no difference outside the
  noise. An eye needs 83 percent of what the sort keeps.
- Each Gaussian drawn 2 or 1.8 standard deviations out in place of 2.236: 56 and 39 ms
  against 63 in one measurement, 61 and 54 against 61 in the other. On this computer
  the picture is then 37.5 to 41 dB and 32.7 to 36.7 dB from the whole one.
- The picture drawn over several frames, the last finished one laid over the screen
  meanwhile where the head had turned to: 60 to 72 frames a second, and worse to look
  at. Black at the edges on a fast turn, and jerky when walking, the scene itself being
  drawn anew 2 to 10 times a second and nothing put right for a head that moves.
- Counted on this computer only: Gaussians of less than a pixel are not worth leaving
  out (under 0.3 percent of those in view are narrower than half a pixel), and not
  painting where the picture is already finished by what is in front would save 21 to
  45 percent, each surface being some two hundred faint layers.
- A scene trained with fewer Gaussians (54,366, in an experiment that is not in the
  code) held 72 frames a second at 60 percent and was no scene any more but Gaussians
  one by one.

**What the app does about it** (version 3.4). It asks the headset for the GPU's highest
level, and it turns passthrough off when passthrough shows nothing: a finished
reconstruction alone on screen, nothing being scanned or trained, for two seconds
(`Controls.cs`). Passthrough is on again at once for the real room, the table top, a
scan, a training that may still take photos, or a pairing code: it is also what the
scanner takes its photos with, so while a scene is still training the GPU stays at its
second level. In the headset, with the lobby: two seconds after passthrough went off
the headset's log said GPU level 4, 545 MHz, and CPU level 4, level 2 again two seconds
after it came back, and level 4 once more when it went off a second time; and the lobby
drew at 18 to 20 frames a second at 50 percent with 470,000 to 560,000 in view, where
it had drawn at 13 to 16.
The level above, 599 MHz, would take trading CPU for GPU in the app's manifest, which
would slow the CPU while scanning; it is not asked for. Without passthrough the headset
does not agree to hide its boundary: walk inside it, or with it switched off in the
headset's developer settings, as it was for that look.

The training is right as it is and stays, and 18 to 20 frames a second for a lobby of a
million Gaussians is where this stands. What would be left to try is to paint less (a
smaller reach, a picture finer in the middle than at the edges, nothing behind what is
finished), or to hold a picture and put it right for the head's moving as well as its
turning. Neither is done.

Two savings trade nothing:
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
shown. That includes the view of the reconstruction alone while a scan or its training
goes on, where a black sheet hides the room: take care walking in that one. Once the
training has ended, passthrough is switched off behind that sheet (above), and the
boundary is the headset's to show again. For the same reason there is no "Made with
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

Build and install it from the command line, with the headset on a cable (the editor's
path is macOS's; on Windows it is
`C:\Program Files\Unity\Hub\Editor\6000.7.0f1\Editor\Unity.exe`):

```bash
UNITY=/Applications/Unity/Hub/Editor/6000.7.0f1/Unity.app/Contents/MacOS/Unity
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
