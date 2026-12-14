# API

English | [简体中文](api.zh-CN.md)

Training server:

| Route | What it does |
|---|---|
| `GET /api/status` | State, step, Gaussian count, loss, and per-frame history |
| `POST /api/start` | `{"scene": "...", "max_steps": 7000, "cap": 300000, "pace": false, "record": false}` |
| `POST /api/views` | `{"scene": "...", "views": [...]}`: more photos, with their poses, for the run in progress (started with `"grow": true`) |
| `POST /api/stop` | Stop the current run |
| `POST /api/reset` | Stop, and drop the run so viewers have nothing left to show |
| `POST /api/show` | The body is a recording (a `.lspl` file: what a recorded run leaves, or frames kept from a run's stream). Its last frame is put up for viewers in place of whatever run there is, in the scene it was trained in, and nothing trains: the status says `done`, with `final.shown` true. For looking at a finished scene again, and for seeing how a headset draws a scene of that many Gaussians without training it. Tried with viewers on a computer and with a headset: a lobby of 1,126,279 Gaussians was on its screen seconds after it was sent, and drew at 13 to 19 frames a second, (see [headset-app.md](headset-app.md)) |
| `POST /api/budget` | `{"most": 300000}`: the most Gaussians a headset is sent (0, as it is unless set: all of them). A scene with more goes on training with all of them and viewers on a computer see all; the headset gets the most opaque ones, each in a row of its own from one frame to the next, so that frames stay differences. A run takes a new figure up at its next frame, a shown model at once. It is for trying what a number looks like in the headset, not a way to make a scene draw faster (what is left looks like separate Gaussians): a backend starts with `--headset-most`, 0 unless given, and `/api/status` gives the figure as `headset_most` |
| `GET /api/runs` | What the last ten runs came to: the status of each as it ended, kept in `summaries.jsonl` beside the recordings, so that a reset leaves something to read |
| `GET /api/stream?id=V` | Frame stream for viewer `V`; with `&centres=box`, positions in a box where the run has one (below); with `&watch=1`, for a viewer that only looks on (the backend's own page): a frame a second at the most, and a run that keeps pace with its viewers does not wait for it. A viewer that asks for the box and only looks on is sent every Gaussian; one that asks for the box and does not is taken for a headset, and of a scene with more than `headset_most` it is sent that many (the header's `gaussians`; `held` is how many the scene has) |
| `POST /api/ack?id=V&run=R&seq=N` | Viewer `V` has drawn frame `N` of run `R` |
| `GET /api/recordings`, `GET /api/recording/NAME` | Finished recordings; download one (supports `Range`) |

`scripts/dev_proxy.py`, in addition:

| Route | What it does |
|---|---|
| `POST /scan/frame?id=&side=&n=&t=&w=&h=` | One photo of a scan (JPEG body). Optional: `fx`, `fy`, `cx`, `cy`, the camera's intrinsics for this picture, `head`, the head at the photo's moment as `px,py,pz,qx,qy,qz,qw`, and `lt` and `lr`, where the camera sits in the sender's own headset: Android's lens pose, a translation `x,y,z` in metres and a rotation `x,y,z,w` (without them the server uses `scripts/quest_cameras.json`; the scan's status says which under `lens_pose`); and `age` and `exp`, what the camera said of the picture, in milliseconds: how old its timestamp made it when the sender had it, and how long it was exposed (kept with the photo as `stamp_age_ms` and `exposure_ms`). A photo that is refused gets 400 with the reason as text, and nothing of it is kept: `already received` means the server has this photo from an earlier try; with any other reason it can be sent again, corrected. `n` is the moment's number: the two cameras' photos of one moment are sent under one `n`, and are kept as `left_<n>.jpg` and `right_<n>.jpg`. Where a sender's numbers say otherwise (two photos under one `n` taken more than 5 ms apart, by their `t`), the server goes by the times: the photo is kept under its twin's number, or one of its own, and its line in `frames.jsonl` has the number it came with as `sent_as` |
| `POST /scan/depth?id=&t=` | What the headset's depth sensor measured at the moment `t` of a scan's photos: points of the room as float32 x, y, z, three to a point, in the coordinates of the head's path. The scan starts from them, and photos added later are placed by them |
| `POST /scan/finish?id=` | The head pose history; starts conversion, upload and training (`"topup": true` in its options: more photos may follow) |
| `POST /scan/path?id=` | While that scan trains: a piece of the head's path, `{"poses": [...]}`. Photos sent since with `/scan/frame` get their poses from it and join the run; answers how many have |
| `POST /scan/again?id=` | Train a scan again from what was kept of it, the photos added while it trained included: all from the start (scene `<id>-all`), or with `{"walk": true}` as it happened, each later photo at the moment it was taken (`<id>-walk`). `"steps"`, `"cap"`, `"speed"`, `"later_latency_ms"` (another latency for the photos added), `"depth": false` (as if the scan had brought no depth) and `"train"` (options for the training server, as they are) |
| `GET /scan/photos?id=` | Each left-camera photo with the pose it was given; `&latency_ms=` tries another latency |
| `GET /scan/status`, `POST /scan/reset` | Where the scan is in that pipeline, with `topup` (the photos added since); forget it |
| `GET /recordings/NAME.lspl` | A local recording, for playback |
| `POST /mirror/frame` | One JPEG of the headset's view; answers whether anyone is watching |
| `GET /mirror/stream`, `GET /mirror/status` | The headset's view as MJPEG; the frame count (asking it counts as watching) |
| `GET /mirror/lens?w=&h=` | Where the left passthrough camera is on the head, and its field of view |
| `POST /login` | With an access token set: the login page's form (`token=`); sets the cookie |
| `POST /login/once`, `GET /login?once=KEY` | For opening the backend's own page from the program that started the servers, which has the token: the first, sent with the token, answers `{"key": ...}`, good once and for half a minute; a browser sent to the second with that key gets the cookie and is passed on to `/dashboard.html`. The token itself is in no address |
| `GET /dashboard.html` (`/dashboard`) | The backend's own page: what the headset is doing, the scene as it trains, the training's figures (`viewer/dashboard.html`, `dashboard.js`) |
| `GET /dash/state?after=T` | All that page shows, in one answer: `headset` (when it was last heard from, what it has sent and how long ago, the frame streams it has open, the head's poses newer than `T` in the headset's milliseconds, the end of the app's own log with addresses taken out, and `doing`: `away`, `scanning`, `paused`, `handed`, `walking`, `watching` or `idle`, read off which requests came and when), `scan` (as `/scan/status`), `training` (as `/api/status`), `photos` (the scan's newest photos by name, and how many it has) and `card` (the graphics card, from `nvidia-smi`). A request that carries `X-Darkroom-Page`, as the page's own do, or the launcher's `User-Agent`, is not counted as the headset's |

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
