#!/usr/bin/env python
"""Live 3D Gaussian Splatting trainer.

Trains a scene with gsplat and streams the Gaussians to viewers every few steps, so a
headset can watch the reconstruction form while it is being optimised.

    python live_server.py --port 8765 --scene succulent=/path/to/colmap/processed

Only the standard library, torch, gsplat, numpy and OpenCV are needed; fused_ssim is used
when it is installed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import gsplat.strategy.ops as gsplat_ops
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy

from growth import (MomentSplit, Schedule, ViewSampler, moment_of, pair_depths, photo_share,
                    place_camera, seed_points, seeds_now, split_views, transform_scale,
                    view_need)

try:
    from fused_ssim import fused_ssim
except ImportError:
    # fused-ssim has no prebuilt wheels (on Windows it needs the CUDA toolkit and MSVC to
    # build). The same SSIM in plain PyTorch: 11x11 Gaussian window, sigma 1.5.
    def fused_ssim(img1, img2, padding="valid"):
        coords = torch.arange(11, dtype=img1.dtype, device=img1.device) - 5
        g = torch.exp(-(coords**2) / (2 * 1.5**2))
        g = g / g.sum()
        channels = img1.shape[1]
        window = (g[:, None] * g[None, :]).expand(channels, 1, 11, 11).contiguous()
        pad = 0 if padding == "valid" else 5

        def blur(x):
            return F.conv2d(x, window, padding=pad, groups=channels)

        mu1, mu2 = blur(img1), blur(img2)
        mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = blur(img1 * img1) - mu1_sq
        sigma2_sq = blur(img2 * img2) - mu2_sq
        sigma12 = blur(img1 * img2) - mu12
        c1, c2 = 0.01**2, 0.03**2
        ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        return ssim_map.mean()

SH_C0 = 0.28209479177387814
DEVICE = "cuda"


# ----------------------------------------------------------------------------- data


@dataclass
class Scene:
    """A posed image set, held on the GPU for the whole run."""

    name: str
    images: list  # uint8 [H, W, 3] tensors on the GPU
    camtoworlds: torch.Tensor  # [N, 4, 4], OpenCV convention (x right, y down, z forward)
    Ks: torch.Tensor  # [N, 3, 3]
    points: torch.Tensor  # [M, 3] initial positions
    points_rgb: torch.Tensor  # [M, 3] in 0..1
    scene_scale: float
    train_idx: list
    val_idx: list
    center: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 1.0
    up: list = field(default_factory=lambda: [0.0, 0.0, 1.0])
    view: list = field(default_factory=lambda: [0.0, -1.0, 0.5])  # mean camera position
    # Quest scans only: how to put the scene back where it was captured, at real size.
    # `to_world` (4x4, row-major) maps this scene to the capture's world in metres
    # (x right, y down, z forward); `floor` is the floor's y in that world.
    to_world: list | None = None
    floor: float = 0.0
    anchored: bool = False  # scanned in the viewer's own AR session: already in place
    # For a run that takes more photos as it goes: the photos' file names, in order, and
    # the parser's transform, which a later photo's camera is put through as well.
    names: list = field(default_factory=list)
    transform: np.ndarray | None = None


def _load_images(paths, max_size):
    def load(path):
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        scale = 1.0
        longest = max(image.shape[:2])
        if max_size and longest > max_size:
            scale = max_size / longest
            size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return image, scale

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(load, paths))


def _bounds(points: np.ndarray):
    center = np.median(points, axis=0)
    radius = float(np.percentile(np.linalg.norm(points - center, axis=1), 85))
    return center.tolist(), max(radius, 1e-3)


def _scene_up(data_dir: str, parser) -> list:
    """Which way is up, in the parser's normalised world.

    The parser re-orients a scene by the principal axes of its point cloud, so up is not
    a fixed axis. A Quest scan (marked by quest_capture.json) has gravity along its
    original +y axis, which is exact. Otherwise take the world axis closest to the
    average "up" of the cameras: people hold cameras roughly upright.
    """
    if (Path(data_dir) / "quest_capture.json").exists():
        up = parser.transform[:3, :3] @ np.array([0.0, -1.0, 0.0])
        return (up / np.linalg.norm(up)).tolist()
    camera_up = -parser.camtoworlds[:, :3, 1].mean(axis=0)  # OpenCV cameras: y is down
    up = np.zeros(3)
    axis = int(np.argmax(np.abs(camera_up)))
    up[axis] = 1.0 if camera_up[axis] >= 0 else -1.0
    return up.tolist()


def _real_world(data_dir: str, parser):
    """For a Quest scan: the transform back to the metric capture world, its floor, and
    whether it was scanned in the viewer's own AR session (then nothing needs lining up)."""
    marker = Path(data_dir) / "quest_capture.json"
    if not marker.exists():
        return None, 0.0, False
    to_world = np.linalg.inv(parser.transform)
    if json.loads(marker.read_text()).get("anchored"):
        return to_world.tolist(), 0.0, True
    heights = parser.points @ to_world[1, :3] + to_world[1, 3]  # y in the capture world
    return to_world.tolist(), float(np.percentile(heights, 98)), False  # y points down


def _patch_pycolmap_for_windows():
    """The pycolmap that gsplat's parser uses reads COLMAP's 8-byte counts with struct
    format 'L', which is 8 bytes on Linux but 4 on Windows. Read them as 'Q' there."""
    import struct
    import types

    from pycolmap import scene_manager

    if isinstance(scene_manager.struct, types.SimpleNamespace):
        return
    fix = lambda fmt: fmt.replace("L", "Q")  # noqa: E731
    scene_manager.struct = types.SimpleNamespace(
        pack=lambda fmt, *values: struct.pack(fix(fmt), *values),
        unpack=lambda fmt, data: struct.unpack(fix(fmt), data),
        Struct=lambda fmt: struct.Struct(fix(fmt)),
    )


def load_colmap_scene(name: str, data_dir: str, examples_dir: str, max_size: int) -> Scene:
    """Load an undistorted COLMAP workspace (images/ + sparse/) with gsplat's parser."""
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Parser  # gsplat/examples

    if os.name == "nt":
        _patch_pycolmap_for_windows()

    parser = Parser(data_dir=data_dir, factor=1, normalize=True, test_every=8)
    loaded = _load_images(parser.image_paths, max_size)
    images, Ks = [], []
    for (image, scale), camera_id in zip(loaded, parser.camera_ids):
        if len(parser.params_dict[camera_id]) > 0:
            raise ValueError("Images must be undistorted (PINHOLE cameras).")
        K = parser.Ks_dict[camera_id].copy()
        K[:2] *= scale
        images.append(torch.from_numpy(image).to(DEVICE))
        Ks.append(K)
    train_idx, val_idx = split_views([Path(path).name for path in parser.image_paths])
    center, radius = _bounds(parser.points)
    to_world, floor, anchored = _real_world(data_dir, parser)
    return Scene(
        name=name,
        images=images,
        camtoworlds=torch.from_numpy(parser.camtoworlds).float().to(DEVICE),
        Ks=torch.from_numpy(np.stack(Ks)).float().to(DEVICE),
        points=torch.from_numpy(parser.points).float(),
        points_rgb=torch.from_numpy(parser.points_rgb / 255.0).float(),
        scene_scale=float(parser.scene_scale) * 1.1,
        train_idx=train_idx,
        val_idx=val_idx,
        center=center,
        radius=radius,
        up=_scene_up(data_dir, parser),
        view=parser.camtoworlds[:, :3, 3].mean(axis=0).tolist(),
        to_world=to_world,
        floor=floor,
        anchored=anchored,
        names=[Path(path).name for path in parser.image_paths],
        transform=np.asarray(parser.transform, dtype=np.float64),
    )


SMALL = 4  # a new photo's holes are looked for on a picture this many times smaller


def load_view(view: dict, folder: Path, max_size: int) -> dict:
    """One more photo for a run in progress, read and made ready off the training thread.

    `view` names a file in `folder` and gives the camera that took it: fx, fy, cx, cy
    for the photo as it is in the file, and R (camera to world, nine numbers by rows)
    and C (the centre) in the capture's world in metres, as the scan's own cameras are
    given in its COLMAP workspace.
    """
    name = str(view["name"])
    if Path(name).name != name or not name.lower().endswith((".jpg", ".jpeg", ".png")):
        raise ValueError(f"bad photo name {name!r}")
    (image, scale), = _load_images([str(folder / name)], max_size)
    K = np.array([[view["fx"], 0.0, view["cx"]], [0.0, view["fy"], view["cy"]], [0.0, 0.0, 1.0]])
    K[:2] *= scale
    height, width = image.shape[:2]
    size = (max(width // SMALL, 8), max(height // SMALL, 8))
    R = np.asarray(view["R"], dtype=np.float64).reshape(3, 3)
    C = np.asarray(view["C"], dtype=np.float64).reshape(3)
    if not (np.isfinite(R).all() and np.isfinite(C).all() and np.isfinite(K).all()):
        raise ValueError(f"photo {name} has a camera that is not a number")
    return {"name": name, "image": image, "K": K, "R": R, "C": C,
            "small": cv2.resize(image, size, interpolation=cv2.INTER_AREA)}


# -------------------------------------------------------------------------- trainer


@dataclass
class TrainConfig:
    scene: str = ""
    max_steps: int = 7000
    strategy: str = "mcmc"  # "mcmc" keeps the Gaussian count under `cap`; "default" is 3DGS
    cap: int = 300_000
    sh_degree: int = 0  # the headset renders base colour only, so train what is shown
    stream_every: int = 20  # publish a frame to viewers every this many steps
    pace: bool = False  # wait for the viewer, so that every one of those frames is shown
    record: bool = True  # also write every one of those frames to a replay file
    ssim_lambda: float = 0.2
    max_size: int = 1280
    # A run that takes more photos while it goes (growth.py). Each photo to train on
    # makes the run `steps_per_view` longer and lets the scene have as many more
    # Gaussians as a photo of the scan has, `grow_times` over, so that it is as dense
    # where the wearer went later as where the scan was made. `grow_most` times `cap`
    # is the most it may come to, and `max_views` the most photos: the first for the
    # headset that has to draw them, the second for this computer's memory.
    grow: bool = False
    steps_per_view: int = 60
    grow_times: float = 1.5
    grow_each: int = 2000  # and never more than this many for one photo
    grow_most: int = 4
    max_views: int = 1500


def _knn_mean_dist(points: torch.Tensor) -> torch.Tensor:
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(n_neighbors=4, metric="euclidean").fit(points.numpy())
    distances, _ = model.kneighbors(points.numpy())
    return torch.from_numpy(np.sqrt((distances[:, 1:] ** 2).mean(axis=-1))).float()


def create_splats(scene: Scene, cfg: TrainConfig):
    mcmc = cfg.strategy == "mcmc"
    points, rgbs = scene.points, scene.points_rgb
    dist = _knn_mean_dist(points).clamp_min(1e-7)
    scales = torch.log(dist * (0.1 if mcmc else 1.0)).unsqueeze(-1).repeat(1, 3)
    count = points.shape[0]
    colors = torch.zeros((count, (cfg.sh_degree + 1) ** 2, 3))
    colors[:, 0, :] = (rgbs - 0.5) / SH_C0
    params = [
        ("means", points, 1.6e-4 * scene.scene_scale),
        ("scales", scales, 5e-3),
        ("quats", torch.rand((count, 4)), 1e-3),
        ("opacities", torch.logit(torch.full((count,), 0.5 if mcmc else 0.1)), 5e-2),
        ("sh0", colors[:, :1, :], 2.5e-3),
        ("shN", colors[:, 1:, :], 2.5e-3 / 20),
    ]
    splats = torch.nn.ParameterDict(
        {name: torch.nn.Parameter(value) for name, value, _ in params}
    ).to(DEVICE)
    optimizers = {
        name: torch.optim.Adam([{"params": splats[name], "lr": lr, "name": name}], eps=1e-15)
        for name, _, lr in params
    }
    return splats, optimizers


@torch.no_grad()
def append_splats(splats, optimizers, new: dict):
    """Add Gaussians at the end, with nothing remembered about them by the optimizers.

    At the end, so that the ones already there keep their places: frames are sent to
    viewers as differences, index for index.
    """
    for name, optimizer in optimizers.items():
        group = optimizer.param_groups[0]
        old = group["params"][0]
        more = new[name].to(device=old.device, dtype=old.dtype)
        grown = torch.nn.Parameter(torch.cat([old.detach(), more]))
        state = optimizer.state.pop(old, None)
        if state is not None:
            for key, value in state.items():
                # Adam's running averages, one row a Gaussian; its step count is left.
                if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == old.shape[0]:
                    state[key] = torch.cat([value, torch.zeros_like(more)])
            optimizer.state[grown] = state
        group["params"] = [grown]
        splats[name] = grown


@torch.no_grad()
def reuse_splats(splats, optimizers, new: dict) -> int:
    """Put new Gaussians in the places of the faintest ones there are, when the scene
    has as many as it may have: what shows least anywhere is given up for somewhere
    that has nothing. They keep their places in the order, as moved ones do, and the
    optimizers forget what they knew of them. Returns which rows they were put in."""
    count = len(new["means"])
    rows = torch.topk(splats["opacities"], count, largest=False).indices
    for name, optimizer in optimizers.items():
        parameter = optimizer.param_groups[0]["params"][0]
        parameter[rows] = new[name].to(device=parameter.device, dtype=parameter.dtype)
        for value in (optimizer.state.get(parameter) or {}).values():
            if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == parameter.shape[0]:
                value[rows] = 0
    return rows


def own_rates(lead: torch.Tensor, step: int, slope: float, end: float) -> torch.Tensor:
    """Each Gaussian's own learning rate for its position at this step, as a share of
    the rate a run starts with.

    In a run that takes no more photos every Gaussian has the same: it falls by the
    same factor every step, to `end` at the run's last. A run that takes more used to
    put all of them back to 30% for as long as photos came, so that the new could
    move; and the old, which had settled, shook with them, as did the noise the
    strategy adds to positions in proportion. Now each has its own: `lead` is the
    logarithm of what its rate would have been at step 0, `slope` the logarithm of the
    factor a step. One that was there from the start has a lead of 0 and is where a
    plain run would have it; one started for a photo at step s at 30% has a lead that
    makes it 30% then; neither goes under `end`.
    """
    return torch.exp(lead + step * slope).clamp(end, 1.0)


@torch.no_grad()
def inherit_rates(lead: torch.Tensor, before: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
    """After the strategy has moved faint Gaussians onto others and added copies of
    some: each moved or new one takes the lead of the one it was put on, which is
    known by its position, the same to the last bit. `before` is the positions as
    they were. Returns the leads, as many as there are Gaussians now."""
    old = len(before)
    moved = (means[:old] != before).any(dim=1)
    targets = torch.cat([moved.nonzero().flatten(),
                         torch.arange(old, len(means), device=means.device)])
    # A new one that cannot be traced is taken to be as settled as the most settled.
    grown = torch.cat([lead, lead.new_full((len(means) - old,), float(lead.min()) if old else 0.0)])
    sources = (~moved).nonzero().flatten()
    if len(targets) == 0 or len(sources) == 0:
        return grown
    weights = torch.tensor([1.0, 3.141592653589793, 7.3890560989306495],
                           dtype=torch.float64, device=means.device)
    keys, order = (means[sources].double() @ weights).sort()
    wanted = means[targets].double() @ weights
    at = torch.searchsorted(keys, wanted).clamp(max=len(keys) - 1)
    found = keys[at] == wanted
    grown[targets[found]] = grown[sources[order[at[found]]]]
    return grown


@torch.no_grad()
def shake(splats, scaler: torch.Tensor):
    """The noise the MCMC strategy adds to positions (gsplat's inject_noise_to_position),
    with a size for each Gaussian instead of one for all."""
    opacities = torch.sigmoid(splats["opacities"].flatten())
    covars, _ = gsplat_ops.quat_scale_to_covar_preci(
        splats["quats"], torch.exp(splats["scales"]),
        compute_covar=True, compute_preci=False, triu=False)
    faint = 1.0 / (1.0 + torch.exp(-100.0 * ((1.0 - opacities) - 0.995)))
    noise = torch.randn_like(splats["means"]) * (faint * scaler).unsqueeze(-1)
    splats["means"].add_(torch.einsum("bij,bj->bi", covars, noise))


@torch.no_grad()
def pack_frame(splats, min_alpha: float = 0.02) -> tuple[bytes, int]:
    """Encode the Gaussians in Spark's PackedSplats layout: 16 bytes each, ready to upload.

    Per Gaussian, little-endian: rgba (4 x u8), centre (3 x float16), rotation axis as
    octahedral u, v (2 x u8), log-scales (3 x u8), rotation angle (u8). This mirrors
    `setPackedSplat` in spark.module.js with its default encoding.
    """
    # Every Gaussian is sent, in training order, so that consecutive frames line up
    # index for index and can be sent as differences.
    opacity = torch.sigmoid(splats["opacities"])
    opacity = torch.where(opacity > min_alpha, opacity, torch.zeros_like(opacity))
    rgb = (splats["sh0"][:, 0, :] * SH_C0 + 0.5).clamp(0, 1)
    rgba = (torch.cat([rgb, opacity[:, None]], dim=-1) * 255).round().to(torch.uint8)
    centre = splats["means"].clamp(-6e4, 6e4).half().contiguous().view(torch.uint8)
    centre = centre.reshape(-1, 6)
    # log-scale range [-12, 9] mapped to 1..255 (0 is reserved for a flat axis)
    scale = ((splats["scales"] + 12.0) * (254.0 / 21.0)).round() + 1
    scale = scale.clamp(1, 255).to(torch.uint8)

    quat = F.normalize(splats["quats"], dim=-1)  # w, x, y, z
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    theta = 2 * torch.acos(quat[:, 0].clamp(-1, 1))
    xyz = quat[:, 1:]
    norm = xyz.norm(dim=-1, keepdim=True)
    unit_x = torch.tensor([1.0, 0.0, 0.0], device=xyz.device).expand_as(xyz)
    axis = torch.where(norm < 1e-6, unit_x, xyz / norm.clamp_min(1e-12))
    p = axis[:, :2] / axis.abs().sum(-1, keepdim=True)
    sign = torch.where(p >= 0, 1.0, -1.0)
    folded = (1 - p.flip(-1).abs()) * sign
    p = torch.where(axis[:, 2:3] < 0, folded, p)
    uv = ((p * 0.5 + 0.5) * 255).round().clamp(0, 255).to(torch.uint8)
    angle = (theta * (255.0 / math.pi)).round().clamp(0, 255).to(torch.uint8)

    packed = torch.cat([rgba, centre, uv, scale, angle[:, None]], dim=-1)  # [N, 16]
    return packed.cpu().numpy().tobytes(), int(packed.shape[0])


def message(header: dict, payload: bytes = b"") -> bytes:
    """One stream message: `LSPL`, a u32 header length, a JSON header, then the payload."""
    head = json.dumps(header).encode()
    return b"LSPL" + len(head).to_bytes(4, "little") + head + payload


def delta_payload(current: np.ndarray, base: np.ndarray, level: int = 1) -> bytes:
    """The change from `base` to `current` ([count, 16] uint8 arrays), compressed.

    Rows missing from `base` count as zero. The byte-wise difference is stored column by
    column and deflated, which is about a third of the size of the raw frame.
    """
    previous = np.zeros_like(current)
    shared = min(len(current), len(base))
    previous[:shared] = base[:shared]
    planes = np.ascontiguousarray((current - previous).T)
    return zlib.compress(planes.tobytes(), level)


class Recorder:
    """Writes a run to `<name>.lspl`: the same messages a live viewer receives, with every
    published frame included, so the file can be played back at any speed later."""

    def __init__(self, directory: Path, name: str, intro: dict):
        directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.final_path = directory / f"{name}.lspl"
        self.part_path = directory / f"{name}.lspl.part"
        self.frames = 0
        self.queue: queue.Queue = queue.Queue()
        self.file = open(self.part_path, "wb")
        self.file.write(message({"type": "intro", "bytes": 0, **intro}))
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def add(self, frame):
        self.queue.put(frame)

    def close(self, keep: bool):
        self.queue.put(None)
        self.thread.join()
        self.file.close()
        if keep and self.frames > 1:
            self.part_path.rename(self.final_path)
        else:
            self.part_path.unlink(missing_ok=True)

    def _work(self):
        base = np.zeros((0, 16), np.uint8)
        while (frame := self.queue.get()) is not None:
            current = np.frombuffer(frame.data, np.uint8).reshape(-1, 16)
            payload = delta_payload(current, base)
            header = {"seq": frame.seq, "step": frame.step, "gaussians": frame.count,
                      "psnr": frame.psnr, "loss": frame.loss, "elapsed": frame.elapsed,
                      "reset": len(base) == 0, "bytes": len(payload)}
            self.file.write(message(header, payload))
            base = current
            self.frames += 1


@dataclass
class Frame:
    seq: int
    step: int
    data: bytes
    count: int
    psnr: float
    loss: float
    elapsed: float


class Session:
    """One training run. `Session.current` is what the HTTP handlers talk to."""

    def __init__(self, cfg: TrainConfig, loader, run: int = 1, viewers=lambda: 0,
                 runs_dir: Path | None = None, more_dir: Path | None = None):
        self.cfg = cfg
        self.runs_dir = runs_dir
        self.more_dir = more_dir  # where photos that arrive during the run are put
        self.incoming: list = []  # those photos, read and waiting for the training thread
        self.total_steps = cfg.max_steps  # grows with the photos
        self.views = {"growing": False, "photos": 0, "added": 0, "held_out": 0,
                      "seeded": 0, "moved": 0, "full": False, "at_cap": False, "cap": cfg.cap}
        self.recorder: Recorder | None = None
        self.recording = ""  # name of the replay file, once the run has finished
        self.loader = loader
        self.viewers = viewers  # how many viewers are connected right now
        self.run = run
        self.state = "loading"  # loading -> training -> done | stopped | error
        self.error = ""
        self.step = 0
        self.count = 0
        self.loss = 0.0
        self.steps_per_sec = 0.0
        self.started = time.time()
        self.finished = None
        self.scene_info = {}
        self.final = None  # once done: the PSNR over every held-out view, and how many
        self.frame: Frame | None = None  # newest frame; viewers that fall behind skip ahead
        self.history: list[dict] = []
        self.cond = threading.Condition()
        self.want_frame = True
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ---- called from HTTP threads

    def status(self):
        return {
            "state": self.state,
            "run": self.run,
            "error": self.error,
            "config": asdict(self.cfg),
            "step": self.step,
            "max_steps": self.total_steps,
            "views": self.views,
            "gaussians": self.count,
            "loss": self.loss,
            "steps_per_sec": self.steps_per_sec,
            "elapsed": (self.finished or time.time()) - self.started,
            "scene": self.scene_info,
            "final": self.final,
            "recording": self.recording,
            "history": self.history[-400:],
        }

    def wait_frame(self, after: int, timeout: float):
        """Return the newest frame once its seq is past `after`, else None on timeout."""
        deadline = time.time() + timeout
        with self.cond:
            while True:
                if self.frame and self.frame.seq > after:
                    return self.frame
                if not self.want_frame:
                    self.want_frame = True
                    self.cond.notify_all()  # a paced trainer may be waiting for this
                remaining = deadline - time.time()
                if remaining <= 0 or self.state in ("done", "stopped", "error"):
                    return None
                self.cond.wait(remaining)

    def stop(self):
        self.stop_flag = True
        with self.cond:
            self.cond.notify_all()  # a finished run may be waiting for more photos

    def add_views(self, views: list) -> dict:
        """More photos for this run, from the scan it is training (see load_view). They
        join at the training thread's next step. Says how many were taken, and whether
        that is all the run can hold."""
        if not self.cfg.grow or self.cfg.strategy != "mcmc" or self.more_dir is None:
            return {"ok": False, "error": "this run takes no more photos"}
        taken = 0
        for view in views:
            if self.stop_flag or self.state in ("stopped", "error"):
                return {"ok": False, "added": taken, "error": "the run has ended"}
            if self.views["photos"] + len(self.incoming) >= self.cfg.max_views:
                self.views["full"] = True
                break
            ready = load_view(view, self.more_dir, self.cfg.max_size)
            with self.cond:
                self.incoming.append(ready)
                self.cond.notify_all()
            taken += 1
        return {"ok": True, "added": taken, "full": self.views["full"]}

    # ---- training thread

    def _publish(self, step, splats, loss, psnr, live: bool):
        """Pack the current Gaussians; record them, and offer them to live viewers."""
        data, count = pack_frame(splats)
        elapsed = time.time() - self.started
        with self.cond:
            seq = len(self.history) + 1
            frame = Frame(seq, step, data, count, psnr, loss, elapsed)
            self.history.append({"step": step, "gaussians": count, "psnr": psnr,
                                 "loss": loss, "elapsed": elapsed})
            if live:
                self.frame = frame
                self.want_frame = False
                self.cond.notify_all()
        if self.recorder:
            self.recorder.add(frame)

    def _psnr(self, scene: Scene, splats, viewmats) -> float:
        """PSNR on two held-out views, while training: a quick figure to show, for two
        extra renders at a time."""
        views = scene.val_idx[:: max(1, len(scene.val_idx) // 2)][:2]
        values = self._psnr_of(scene, splats, viewmats, views)
        return float(np.mean(values)) if values else 0.0

    def _final(self, scene: Scene, splats, viewmats) -> dict:
        """PSNR over every held-out view, for a figure to rely on, and view by view: a
        scene that grew can then be looked at a room at a time."""
        values = self._psnr_of(scene, splats, viewmats, scene.val_idx)
        return {"psnr": float(np.mean(values)) if values else 0.0,
                "views": len(scene.val_idx), "trained_on": len(scene.train_idx),
                "held_out": {scene.names[i]: round(value, 2)
                             for i, value in zip(scene.val_idx, values)}}

    @torch.no_grad()
    def _psnr_of(self, scene: Scene, splats, viewmats, views: list) -> list:
        values = []
        for i in views:
            pixels = scene.images[i].to(DEVICE).float() / 255.0
            height, width = pixels.shape[:2]
            render, _, _ = rasterization(
                means=splats["means"], quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=torch.cat([splats["sh0"], splats["shN"]], 1),
                viewmats=viewmats[i][None], Ks=scene.Ks[i][None],
                width=width, height=height, sh_degree=self.cfg.sh_degree,
            )
            mse = F.mse_loss(render[0].clamp(0, 1), pixels)
            values.append(-10.0 * math.log10(max(mse.item(), 1e-10)))
        return values

    def _run(self):
        try:
            self._train()
        except Exception:
            self.error = traceback.format_exc()
            self.state = "error"
            print(self.error, flush=True)
        finally:
            self.finished = self.finished or time.time()
            self._close_recorder(keep=self.state == "done")
            with self.cond:
                self.cond.notify_all()
            torch.cuda.empty_cache()

    def _close_recorder(self, keep: bool):
        recorder, self.recorder = self.recorder, None
        if recorder:
            recorder.close(keep=keep)
            if keep:
                self.recording = recorder.name

    def _measure(self, view: dict, placed: np.ndarray, twins: dict, scene: Scene,
                 scale: float, width: int, height: int):
        """How far away things are in a new photo, at the points of a grid, from the
        photo its twin camera took at the same moment (growth.pair_depths). Returns
        columns and rows on the small picture and distances in the scene's units, for
        the points that could be measured, or None with no twin or too few of them."""
        side, _, number = Path(view["name"]).stem.partition("_")
        other_name = f"{'right' if side == 'left' else 'left'}_{number}.jpg"
        if side not in ("left", "right") or not number:
            return None
        other = twins.get((moment_of(other_name), other_name))
        if other is not None:
            other_image, other_K = other["image"], other["K"]
            other_placed = place_camera(scene.transform, other["R"], other["C"])
        elif other_name in scene.names:
            index = scene.names.index(other_name)
            other_image = scene.images[index].cpu().numpy()
            other_K = scene.Ks[index].cpu().numpy().astype(np.float64)
            other_placed = scene.camtoworlds[index].cpu().numpy().astype(np.float64)
        else:
            return None
        image = view["image"]
        tall, wide = image.shape[:2]
        columns, rows = np.meshgrid(np.linspace(12, wide - 13, 40), np.linspace(12, tall - 13, 40))
        columns, rows = columns.ravel(), rows.ravel()
        try:
            far = pair_depths(columns, rows, image, view["K"], placed, other_image, other_K,
                              other_placed, 0.3 * scale, 8.0 * scale, reach=6)
        except Exception:  # a photo is never lost to this: it is put by guess instead
            print(f"[run {self.run}] measuring {view['name']} failed:\n{traceback.format_exc()}", flush=True)
            return None
        sure = np.isfinite(far)
        if sure.sum() < 8:
            return None
        return columns[sure] * width / wide, rows[sure] * height / tall, far[sure]

    @torch.no_grad()
    def _take_in(self, scene: Scene, splats, optimizers, strategy, schedule: Schedule,
                 sampler: ViewSampler, split: MomentSplit, step: int, rng) -> torch.Tensor:
        """Photos that arrived since the last step join the run. Returns every camera's
        view matrix, the new ones included.

        A photo to train on makes the run longer, and brings Gaussians with it: as many
        as a photo of the scan has, times `grow_times`, so that the scene is as dense
        where the wearer walked on to as where the scan was made (growth.photo_share).
        The strategy only ever puts new Gaussians next to ones that are there, so they
        are started here, where the photo shows nothing built or the wrong thing
        (growth.view_need), and the most the strategy may grow to is raised by the
        photo's whole share. When the scene has as many as it may ever have, the new
        ones take the places of the faintest anywhere (reuse_splats): a walk can go on
        and its last place is built as its first was. A held-out photo is only kept,
        to measure with.
        """
        cfg = self.cfg
        with self.cond:
            arrived, self.incoming = self.incoming, []
        scale = transform_scale(scene.transform)
        most = cfg.grow_most * cfg.cap  # Gaussians, however many photos come
        share = photo_share(cfg.cap, self.scan_photos, cfg.grow_times, cfg.grow_each)
        cap = strategy.cap_max
        have = set(scene.names)
        # The photo the other camera took at the same moment, to measure distances by:
        # it comes with this one or has come before it.
        twins = {(moment_of(view["name"]), view["name"]): view for view in arrived}
        measured = 0
        fresh, seeds = [], []
        seeded = 0
        for view in arrived:
            if view["name"] in have:
                continue
            have.add(view["name"])
            index = len(scene.images)
            placed = place_camera(scene.transform, view["R"], view["C"])
            camtoworld = torch.from_numpy(placed).float().to(DEVICE)
            # Kept in ordinary memory, and sent to the GPU for the step that uses it:
            # a long walk is more photos than the GPU has room for beside the scene.
            scene.images.append(torch.from_numpy(view["image"]))
            scene.names.append(view["name"])
            scene.camtoworlds = torch.cat([scene.camtoworlds, camtoworld[None]])
            scene.Ks = torch.cat([scene.Ks, torch.from_numpy(view["K"]).float().to(DEVICE)[None]])
            self.views["added"] += 1
            if split.held(view["name"]):
                scene.val_idx.append(index)
                self.views["held_out"] += 1
                continue
            scene.train_idx.append(index)
            fresh.append(index)

            # The scene as it is now, from this photo's camera, on a small picture:
            # what is covered, what it looks like there, and how far away it is.
            small = view["small"]
            height, width = small.shape[:2]
            K = view["K"].copy()
            K[0] *= width / view["image"].shape[1]
            K[1] *= height / view["image"].shape[0]
            renders, alphas, _ = rasterization(
                means=splats["means"], quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=torch.cat([splats["sh0"], splats["shN"]], 1),
                viewmats=torch.linalg.inv(camtoworld)[None],
                Ks=torch.from_numpy(K).float().to(DEVICE)[None],
                width=width, height=height, sh_degree=cfg.sh_degree,
                render_mode="RGB+ED",
            )
            drawn = renders[0].cpu().numpy()
            need = view_need(alphas[0, :, :, 0].cpu().numpy(), drawn[:, :, :3].clip(0, 1), small)
            start = seeds_now(share, len(splats["means"]) + seeded, cap)
            told = None
            if start > 0 and float(need.mean()) >= 0.02:
                told = self._measure(view, placed, twins, scene, scale, width, height)
                measured += told is not None
            found = seed_points(need, drawn[:, :, 3], small, K, placed,
                                0.3 * scale, 4.0 * scale, start, rng, told=told)
            if len(found[0]):
                seeds.append(found)
                seeded += len(found[0])
                # The photo's share of the room to grow, as much of it as it needed,
                # while there is room: past that its Gaussians come from the rest.
                cap = min(most, cap + share * len(found[0]) / max(start, 1))

        if fresh:
            schedule.extend(step, len(fresh))
            self.total_steps = schedule.total
            strategy.refine_stop_iter = schedule.refine_stop
            strategy.cap_max = int(min(most, max(cap, len(splats["means"]) + seeded)))
            sampler.add(fresh)
        moved = 0
        if seeds:
            points = torch.from_numpy(np.concatenate([found[0] for found in seeds]))
            colours = torch.from_numpy(np.concatenate([found[1] for found in seeds]))
            sizes = torch.from_numpy(np.concatenate([found[2] for found in seeds]))
            count = len(points)
            new = {
                "means": points,
                "scales": torch.log(sizes.clamp_min(1e-7))[:, None].repeat(1, 3),
                "quats": torch.rand((count, 4)),
                # Faint to begin with: one that lands in front of something built shows
                # in the photos of that, and is trained away sooner the fainter it is.
                "opacities": torch.logit(torch.full((count,), 0.2)),
                "sh0": ((colours - 0.5) / SH_C0)[:, None, :],
                "shN": torch.zeros((count, splats["shN"].shape[1], 3)),
            }
            # As many as there is room for are added. With the scene at its most, the
            # rest take the places of the faintest Gaussians anywhere, a few in a
            # hundred of the scene at a time, so that a walk can go on as long as it
            # likes and the newest place is never the one left empty.
            order = torch.randperm(count)
            added = max(0, min(count, most - len(splats["means"])))
            moved = min(count - added, len(splats["means"]) * 3 // 100)
            # They start at 30% of the rate a run starts with, whatever the rest is at.
            lead = math.log(schedule.hold) - step * self.slope
            if added:
                append_splats(splats, optimizers, {name: value[order[:added]] for name, value in new.items()})
                self.lead = torch.cat([self.lead, self.lead.new_full((added,), lead)])
            if moved:
                rows = reuse_splats(splats, optimizers,
                                    {name: value[order[added:added + moved]] for name, value in new.items()})
                self.lead[rows] = lead
            seeded = added + moved
            self.views["seeded"] += seeded
            self.views["moved"] += moved
        self.views["photos"] = len(scene.images)
        self.views["full"] = len(scene.images) >= cfg.max_views  # no more photos taken
        self.views["at_cap"] = strategy.cap_max >= most  # no more room for new places
        self.views["cap"] = strategy.cap_max
        self.scene_info["images"] = len(scene.images)
        self.count = len(splats["means"])
        print(f"[run {self.run}] step {step}: {len(arrived)} more photos ({len(fresh)} to train on), "
              f"{seeded} Gaussians to start from ({moved} of them moved from elsewhere, "
              f"distances measured for {measured} photos), "
              f"room for {strategy.cap_max:,}, now {schedule.total} steps",
              flush=True)
        return torch.linalg.inv(scene.camtoworlds)

    def _train(self):
        cfg = self.cfg
        torch.manual_seed(42)
        scene: Scene = self.loader(cfg)
        # More photos can join a scan that is in the headset's own coordinates, trained
        # with the strategy that keeps to a number of Gaussians.
        grow = cfg.grow and cfg.strategy == "mcmc" and scene.transform is not None
        if grow:
            # The loader keeps the scene to use again: add to a copy, not to that.
            scene = replace(scene, images=list(scene.images), names=list(scene.names),
                            train_idx=list(scene.train_idx), val_idx=list(scene.val_idx))
        self.views["growing"] = grow
        self.views["photos"] = len(scene.images)
        self.scan_photos = len(scene.train_idx)  # what the scan itself is trained on
        self.scene_info = {
            "name": scene.name, "images": len(scene.images),
            "center": scene.center, "radius": scene.radius, "up": scene.up,
            "view": scene.view, "to_world": scene.to_world, "floor": scene.floor,
            "anchored": scene.anchored,
        }
        splats, optimizers = create_splats(scene, cfg)
        # After the last photo the run goes on for half a plain run's length, and not
        # less than 500 steps nor more than 3000: what was started last has to settle.
        schedule = Schedule(cfg.max_steps, cfg.steps_per_view,
                            tail=min(max(cfg.max_steps // 2, 500), 3000))
        mcmc = cfg.strategy == "mcmc"
        if mcmc:
            # Grow every 50 steps so the cap is reached well before the end of a short run.
            strategy = MCMCStrategy(cap_max=cfg.cap, refine_every=50,
                                    refine_stop_iter=schedule.refine_stop)
            strategy.check_sanity(splats, optimizers)
            strategy_state = strategy.initialize_state()
        else:
            strategy = DefaultStrategy(refine_stop_iter=int(cfg.max_steps * 0.75),
                                       reset_every=3000)
            strategy.check_sanity(splats, optimizers)
            strategy_state = strategy.initialize_state(scene_scale=scene.scene_scale)
        # The positions' learning rate falls to 1% over the run (Schedule). In a run that
        # takes more photos each Gaussian has its own (own_rates).
        means_lr = optimizers["means"].param_groups[0]["lr"]
        self.slope = math.log(schedule.end) / max(cfg.max_steps, 1)
        self.lead = torch.zeros(len(splats["means"]), device=DEVICE)
        viewmats = torch.linalg.inv(scene.camtoworlds)
        sampler = ViewSampler(scene.train_idx, lambda n: torch.randperm(n).tolist(),
                              visits=max(cfg.steps_per_view // 2, 1))
        split = MomentSplit(scene.names)
        rng = np.random.default_rng(0)

        self.started = time.time()
        self.state = "training"
        self.count = len(splats["means"])
        if cfg.record and self.runs_dir:
            name = f"{scene.name}-{time.strftime('%m%d-%H%M%S')}"
            self.recorder = Recorder(self.runs_dir, name,
                                     {"scene": self.scene_info, "config": asdict(cfg)})
        psnr = self._psnr(scene, splats, viewmats)
        self._publish(0, splats, 0.0, psnr, live=True)

        loss_ema = None
        tick, tick_step = time.time(), 0
        step = 0
        while True:
            if self.stop_flag:
                if self.state != "done":
                    self.state = "stopped"
                return
            if grow and self.incoming:
                viewmats = self._take_in(scene, splats, optimizers, strategy, schedule,
                                         sampler, split, step, rng)
            if step >= schedule.total:
                if self.state != "done":
                    self.final = self._final(scene, splats, viewmats)
                    self.finished = time.time()
                    self.state = "done"
                    self._close_recorder(keep=True)
                    with self.cond:
                        self.cond.notify_all()
                if not grow:
                    return
                # Finished, unless more photos come: then the run is taken up again.
                with self.cond:
                    if not self.incoming and not self.stop_flag:
                        self.cond.wait(0.5)
                continue
            if self.state == "done":
                self.started += time.time() - self.finished  # the wait is not training time
                self.finished, self.final = None, None
                self.state = "training"
                tick, tick_step = time.time(), step

            i = sampler.next()
            pixels = scene.images[i].to(DEVICE)[None].float() / 255.0
            height, width = pixels.shape[1:3]
            sh_degree = min(step // 1000, cfg.sh_degree)
            if grow:
                rates = own_rates(self.lead, step, self.slope, schedule.end)
                most_rate = float(rates.max())
                held = splats["means"].detach().clone()
            else:
                most_rate = schedule.factor(step)
            for group in optimizers["means"].param_groups:
                group["lr"] = means_lr * most_rate

            renders, alphas, info = rasterization(
                means=splats["means"], quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=torch.cat([splats["sh0"], splats["shN"]], 1),
                viewmats=viewmats[i][None], Ks=scene.Ks[i][None],
                width=width, height=height, sh_degree=sh_degree,
                packed=False, absgrad=False,
            )
            strategy.step_pre_backward(
                params=splats, optimizers=optimizers, state=strategy_state,
                step=step, info=info,
            )
            l1 = F.l1_loss(renders, pixels)
            ssim = 1.0 - fused_ssim(
                renders.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1 * (1.0 - cfg.ssim_lambda) + ssim * cfg.ssim_lambda
            if mcmc:
                loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean()
                loss = loss + 0.01 * torch.exp(splats["scales"]).mean()
            loss.backward()
            for optimizer in optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if grow:
                with torch.no_grad():
                    # The step was taken at the rate of the Gaussian with the most:
                    # each of the others keeps its own share of where it went.
                    moved_by = splats["means"].data - held
                    splats["means"].data.copy_(held + moved_by * (rates / most_rate).unsqueeze(-1))
                    held = splats["means"].detach().clone()
                    # The strategy moves and adds Gaussians; the noise is added here,
                    # each Gaussian's by its own rate at the next step.
                    strategy.step_post_backward(
                        params=splats, optimizers=optimizers, state=strategy_state,
                        step=step, info=info, lr=0.0,
                    )
                    means = splats["means"].detach()
                    if len(means) != len(held) or step % strategy.refine_every == 0:
                        self.lead = inherit_rates(self.lead, held, means)
                    shake(splats, means_lr * strategy.noise_lr
                          * own_rates(self.lead, step + 1, self.slope, schedule.end))
            elif mcmc:
                # The noise it adds to positions goes by the rate the next step will use.
                strategy.step_post_backward(
                    params=splats, optimizers=optimizers, state=strategy_state,
                    step=step, info=info, lr=means_lr * schedule.factor(step + 1),
                )
            else:
                strategy.step_post_backward(
                    params=splats, optimizers=optimizers, state=strategy_state,
                    step=step, info=info, packed=False,
                )

            step += 1
            done = step
            if done % 10 == 0:
                value = loss.item()
                loss_ema = value if loss_ema is None else 0.9 * loss_ema + 0.1 * value
                self.loss = loss_ema
                self.step = done
                self.count = len(splats["means"])
            if done % 100 == 0:
                now = time.time()
                self.steps_per_sec = (done - tick_step) / max(now - tick, 1e-6)
                tick, tick_step = now, done
            # The last step, unless photos are waiting that will make the run longer.
            final = done >= schedule.total and not (grow and self.incoming)
            boundary = done % cfg.stream_every == 0
            if boundary and cfg.pace and not final:
                # Hold training until a viewer is ready for this frame (at most 5 s).
                deadline = time.time() + 5.0
                with self.cond:
                    while (not self.want_frame and self.viewers() > 0
                           and not self.stop_flag and time.time() < deadline):
                        self.cond.wait(0.1)
            live = final or (self.want_frame and boundary)
            if live or (boundary and self.recorder):
                self.step = done
                self.count = len(splats["means"])
                if final or done % 100 == 0:  # two extra renders, so not on every frame
                    psnr = self._psnr(scene, splats, viewmats)
                self._publish(done, splats, self.loss, psnr, live)


# ----------------------------------------------------------------------------- http


class App:
    def __init__(self, scenes: dict, examples_dir: str, static_dir: str, runs_dir: str,
                 scenes_dir: str = ""):
        self.runs_dir = Path(runs_dir).resolve()
        self.fixed_scenes = scenes
        self.scenes_dir = Path(scenes_dir).resolve() if scenes_dir else None
        self.examples_dir = examples_dir
        self.static_dir = Path(static_dir).resolve() if static_dir else None
        self.session: Session | None = None
        self.runs = 0
        self.lock = threading.Lock()
        # Flow control for viewers: each one acknowledges the frames it has drawn.
        self.acks: dict = {}  # viewer id -> (run, seq) last acknowledged
        self.viewers = 0  # open streams
        self.ack_cond = threading.Condition()
        self.scene_cache: dict = {}

    @property
    def scenes(self) -> dict:
        """Scenes named on the command line, plus every workspace in the scenes directory
        (looked up each time, so a scan uploaded while the server runs can be trained)."""
        found = dict(self.fixed_scenes)
        if self.scenes_dir and self.scenes_dir.is_dir():
            for path in sorted(self.scenes_dir.iterdir()):
                if (path / "images").is_dir() and (path / "sparse").is_dir():
                    found.setdefault(path.name, str(path))
        return found

    def _load(self, cfg: TrainConfig) -> Scene:
        # A workspace written again under the same name (a scan given new poses) is new.
        written = max((f.stat().st_mtime for f in Path(self.scenes[cfg.scene]).glob("sparse/0/*.bin")),
                      default=0.0)
        key = (cfg.scene, cfg.max_size, written)
        if key not in self.scene_cache:
            self.scene_cache.clear()  # one scene on the GPU at a time
            torch.cuda.empty_cache()
            self.scene_cache[key] = load_colmap_scene(
                cfg.scene, self.scenes[cfg.scene], self.examples_dir, cfg.max_size
            )
        return self.scene_cache[key]

    def recordings(self) -> list:
        """Finished replay files, newest first."""
        files = sorted(self.runs_dir.glob("*.lspl"), key=lambda f: f.stat().st_mtime,
                       reverse=True)
        return [{"name": f.stem, "bytes": f.stat().st_size} for f in files]

    def start(self, options: dict) -> Session:
        with self.lock:
            if self.session is not None:
                self.session.stop()
                self.session.thread.join(timeout=30)
            known = {k: v for k, v in options.items() if k in TrainConfig.__dataclass_fields__}
            cfg = TrainConfig(**known)
            scenes = self.scenes
            if not cfg.scene:
                cfg.scene = next(iter(scenes))
            if cfg.scene not in scenes:
                raise KeyError(f"Unknown scene {cfg.scene!r}; have {list(scenes)}")
            self.runs += 1
            self.session = Session(cfg, self._load, self.runs, lambda: self.viewers,
                                   self.runs_dir, Path(scenes[cfg.scene]) / "more")
            self.session.thread.start()
            return self.session


CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".json": "application/json", ".wasm": "application/wasm",
    ".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body=b"", content_type="application/json", headers=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, code=200):
            self._send(code, json.dumps(payload).encode())

        def do_OPTIONS(self):
            self._send(204, headers={"Access-Control-Allow-Headers": "Content-Type",
                                     "Access-Control-Allow-Methods": "GET, POST"})

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            session = app.session
            if url.path == "/api/status":
                payload = session.status() if session else {"state": "idle"}
                payload["scenes"] = list(app.scenes)
                return self._json(payload)
            if url.path == "/api/recordings":
                return self._json(app.recordings())
            if url.path.startswith("/api/recording/"):
                return self._recording(url.path.rsplit("/", 1)[1])
            if url.path == "/api/stream":
                return self._stream(query.get("id", [""])[0] or str(id(self)))
            return self._static(url.path)

        def _stream(self, viewer):
            """Push frames for as long as the viewer stays connected.

            Each message is `LSPL`, a u32 header length, a JSON header, then `bytes` of
            payload. A header with no payload is a heartbeat.

            The payload is the change since the frame this viewer last received: the
            byte-wise difference of the two [count, 16] arrays (missing rows count as
            zero), stored column by column and deflated. That is about a third of the
            size of the raw frame, which matters on a slow link.

            The viewer acknowledges each frame it has drawn. Frames are only sent while
            the unacknowledged bytes fit in a window, and the window is steered so that
            a frame is on screen about a second after it was made: a slow link gets
            fewer, newer frames rather than a growing backlog.
            """
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            run, seq = 0, 0
            base = np.zeros((0, 16), np.uint8)
            flight = []  # [(run, seq), bytes, time sent] for frames not yet acknowledged
            window = 600_000  # bytes allowed in flight
            with app.ack_cond:
                app.acks[viewer] = (0, 0)
                app.viewers += 1

            def settle():
                """Drop acknowledged frames from `flight` and adapt the window."""
                nonlocal flight, window
                acked = app.acks[viewer]
                now = time.time()
                for mark, _, sent_at in flight:
                    if mark <= acked:
                        delay = now - sent_at
                        if delay < 1.2:
                            window = min(window * 1.15, 16_000_000)
                        elif delay > 2.0:
                            window = max(window * 0.8, 150_000)
                flight = [item for item in flight if item[0] > acked]
                return len(flight) >= 2 and sum(item[1] for item in flight) >= window

            try:
                while True:
                    with app.ack_cond:
                        full = settle()
                        if full:
                            app.ack_cond.wait(1.0)
                            full = settle()
                    if full:
                        self._heartbeat(run)
                        continue
                    session = app.session
                    if session is None:
                        time.sleep(0.3)
                        frame = None
                    else:
                        if session.run != run:
                            run, seq = session.run, 0
                            base = np.zeros((0, 16), np.uint8)
                            flight = []
                        frame = session.wait_frame(seq, 1.0)
                        if frame is None and session.state != "training":
                            time.sleep(0.3)
                    if frame is None:
                        self._heartbeat(run)
                        continue
                    seq = frame.seq
                    current = np.frombuffer(frame.data, np.uint8).reshape(-1, 16)
                    payload = delta_payload(current, base)
                    header = {"run": run, "seq": seq, "step": frame.step,
                              "gaussians": frame.count, "psnr": frame.psnr,
                              "loss": frame.loss, "elapsed": frame.elapsed,
                              "reset": len(base) == 0, "bytes": len(payload)}
                    base = current
                    self.wfile.write(message(header, payload))
                    self.wfile.flush()
                    flight.append(((run, seq), len(payload), time.time()))
            except ConnectionError:  # broken pipe, reset, or aborted (Windows)
                pass
            finally:
                with app.ack_cond:
                    app.viewers -= 1

        def _recording(self, name):
            """Send a replay file; `Range: bytes=N-` resumes an interrupted download."""
            path = (app.runs_dir / f"{name}.lspl").resolve()
            if path.parent != app.runs_dir or not path.is_file():
                return self._send(404)
            size = path.stat().st_size
            start = 0
            requested = self.headers.get("Range", "")
            if requested.startswith("bytes=") and requested.endswith("-"):
                start = min(int(requested[6:-1]), size)
            self.send_response(206 if start else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size - start))
            self.send_header("X-Total-Bytes", str(size))
            self.end_headers()
            with open(path, "rb") as file:
                file.seek(start)
                try:
                    while chunk := file.read(1 << 16):
                        self.wfile.write(chunk)
                except ConnectionError:  # broken pipe, reset, or aborted (Windows)
                    self.close_connection = True

        def _heartbeat(self, run):
            self.wfile.write(message({"run": run, "bytes": 0}))
            self.wfile.flush()

        def do_POST(self):
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                if url.path == "/api/ack":
                    query = parse_qs(url.query)
                    viewer = query["id"][0]
                    mark = (int(query["run"][0]), int(query["seq"][0]))
                    with app.ack_cond:
                        app.acks[viewer] = max(app.acks.get(viewer, (0, 0)), mark)
                        app.ack_cond.notify_all()
                    return self._json({"ok": True})
                options = json.loads(raw) if raw else {}
                if url.path == "/api/start":
                    session = app.start(options)
                    return self._json({"ok": True, "run": session.run,
                                       "config": asdict(session.cfg)})
                if url.path == "/api/views":
                    # More photos for the scan that is training (Session.add_views).
                    session = app.session
                    if session is None or session.cfg.scene != options.get("scene"):
                        return self._json({"ok": False, "error": "that scene is not training"})
                    return self._json(session.add_views(options.get("views", [])))
                if url.path == "/api/stop":
                    if app.session:
                        app.session.stop()
                    return self._json({"ok": True})
                if url.path == "/api/reset":  # stop, and leave nothing for viewers to show
                    with app.lock:
                        if app.session:
                            app.session.stop()
                            app.session.thread.join(timeout=30)
                        app.session = None
                    return self._json({"ok": True})
            except Exception as error:  # report bad requests to the caller
                return self._json({"ok": False, "error": str(error)}, 400)
            self._send(404)

        def _static(self, path):
            if app.static_dir is None:
                return self._send(404)
            target = (app.static_dir / path.lstrip("/")).resolve()
            if target.is_dir():
                target = target / "index.html"
            if app.static_dir not in target.parents or not target.is_file():
                return self._send(404)
            self._send(200, target.read_bytes(),
                       CONTENT_TYPES.get(target.suffix, "application/octet-stream"))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scene", action="append", default=[], metavar="NAME=DIR",
                        help="COLMAP workspace with images/ and sparse/; repeatable")
    parser.add_argument("--gsplat-examples", required=True,
                        help="path to gsplat's examples/ directory (for its COLMAP parser)")
    parser.add_argument("--static", default="", help="directory of viewer files to serve")
    parser.add_argument("--runs", default="runs", help="directory for replay files")
    parser.add_argument("--scenes-dir", default="",
                        help="directory of COLMAP workspaces, re-read on every request")
    args = parser.parse_args()
    scenes = dict(item.split("=", 1) for item in args.scene)
    if not scenes and not args.scenes_dir:
        parser.error("give at least one --scene NAME=DIR, or --scenes-dir")
    app = App(scenes, args.gsplat_examples, args.static, args.runs, args.scenes_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    server.daemon_threads = True
    print(f"Serving on http://{args.host}:{args.port}  scenes: {list(app.scenes)}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
