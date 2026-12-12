#!/usr/bin/env python
"""Live 3D Gaussian Splatting trainer.

Trains a scene with gsplat and streams the Gaussians to viewers every few steps, so a
headset can watch the reconstruction form while it is being optimised.

    python live_server.py --port 8765 --scene succulent=/path/to/colmap/processed

Only the standard library, torch, gsplat, numpy and OpenCV are needed; fused_ssim is used
when it is installed.
"""
from __future__ import annotations

# Gaussian initialization, training, and MCMC routines adapted from gsplat 1.5.3
# (Copyright 2025 Nerfstudio Team, Apache-2.0) for streaming and incremental training.
# See THIRD_PARTY_NOTICES.md.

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

from growth import (MomentSplit, Schedule, ViewSampler, among, borne_out, moment_of, pair_depths,
                    photo_share, place_camera, seed_points, seeds_now, split_views, transform_scale,
                    unsensed, view_need)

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
    given in its COLMAP workspace. It may bring `depth`: how far off things are in the
    photo where the headset's depth sensor reached, as columns, rows (in the file's
    pixels) and distances in metres, three numbers to a point.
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
    sensed = None
    if view.get("depth"):
        values = np.asarray(view["depth"], dtype=np.float64).reshape(-1, 3)
        values = values[np.isfinite(values).all(axis=1) & (values[:, 2] > 0)]
        if len(values) >= 8:
            sensed = (values[:, 0] * scale, values[:, 1] * scale, values[:, 2])
    return {"name": name, "image": image, "K": K, "R": R, "C": C, "sensed": sensed,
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
    # The Gaussians a new photo brings are put as far off as its two cameras measure
    # (growth.pair_depths). What they find farther than this many metres, where a
    # thing no longer shifts between them by enough to tell how far, is put this far.
    far_m: float = 30.0
    # Whether new Gaussians are put at the distances the headset's depth sensor
    # measured, for photos that bring them. Off: by the two cameras alone, as before.
    depth: bool = True
    # The noise MCMC adds to the positions of faint Gaussians: times this, and none
    # moved further than `noise_most` times its own size (0: any distance).
    noise: float = 1.0
    noise_most: float = 0.0
    refine_every: int = 100  # Gaussians are moved and added every this many steps
    # No Gaussians are added while more than this share of them is nearly transparent
    # (unused): new places then get theirs from the faintest elsewhere.
    spare: float = 0.5
    # And of those that have faded out, no more are put beside the ones in use at one
    # time than this share of the ones in use (0: all of them, as gsplat does). Each
    # one put there halves the one it is put beside.
    relocate_most: float = 0.05
    # What a run learns about its photos besides the scene (Fits). `pose_rate`: where
    # each moment's photos were really taken from, a step this large at first, in
    # radians and in metres alike (0: the cameras stay as given). `light_rate`: how
    # bright each photo is beside the rest, in the same way (0: all taken as equal).
    pose_rate: float = 5e-4
    light_rate: float = 1e-2
    # `seat_rate`: how the right camera sits beside the left, one correction for all
    # its photos, learnt in the same way (0: as the headset says; and off with pose_rate).
    seat_rate: float = 1e-4
    # Which photo a step trains on (growth.ViewSampler). `prefer`: of the steps that
    # are not a newly arrived photo's, the share given to photos the scene shows badly,
    # each as likely as its loss to the power `prefer_power` (0: every photo in turn
    # and nothing else, as it was).
    prefer: float = 0.0
    prefer_power: float = 2.0


def _knn_mean_dist(points: torch.Tensor) -> torch.Tensor:
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(n_neighbors=4, metric="euclidean").fit(points.numpy())
    distances, _ = model.kneighbors(points.numpy())
    return torch.from_numpy(np.sqrt((distances[:, 1:] ** 2).mean(axis=-1))).float()


def create_splats(scene: Scene, cfg: TrainConfig, reach: float | None = None):
    """The scan's first points as Gaussians, and an optimizer for each of their
    parameters. `reach` is how far the cameras go from the middle of them, which the
    positions' learning rate goes by; the scan's own unless given."""
    mcmc = cfg.strategy == "mcmc"
    reach = scene.scene_scale if reach is None else reach
    points, rgbs = scene.points, scene.points_rgb
    dist = _knn_mean_dist(points).clamp_min(1e-7)
    scales = torch.log(dist * (0.1 if mcmc else 1.0)).unsqueeze(-1).repeat(1, 3)
    count = points.shape[0]
    colors = torch.zeros((count, (cfg.sh_degree + 1) ** 2, 3))
    colors[:, 0, :] = (rgbs - 0.5) / SH_C0
    params = [
        ("means", points, 1.6e-4 * reach),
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
def unused(splats) -> float:
    """The share of the Gaussians that are nearly transparent (opacity under 0.02).

    A scene has only so much to show, and Gaussians past what it uses add nothing: each
    one added halves another, and on a real walk (387 photos of a flat) the sum of all
    opacities stayed at ten thousand whether there were 60,000 Gaussians or 570,000.
    Once most are nearly transparent they fall under the opacity at which the strategy
    takes a Gaussian for dead and moves it, most of the scene is moved every time, and
    nothing holds: the loss went from 0.10 to 0.20 and the photos held out from 22 dB
    to 11. So Gaussians are only added while those there are are in use.
    """
    opacity = torch.sigmoid(splats["opacities"])
    return float((opacity < 0.02).float().mean())


@torch.no_grad()
def tidy(strategy, state, splats, optimizers, step: int, info, cfg: TrainConfig):
    """The MCMC strategy's turn after a step: every so often it puts the Gaussians that
    have faded out (opacity 0.005 or less) beside ones that have not, and adds more.
    Two things are kept from it here.

    It adds none while half of those there are go unused (`spare`).

    And it moves only so many at a time (`relocate_most`). One put beside another
    shares that one's opacity with it, so the scene looks the same, and from then on
    there are two faint Gaussians where there was a solid one. With more Gaussians
    than the scene uses, a great many fade out between one turn and the next, the
    solid ones are halved again every turn, and nothing is left but haze: the more
    fade, the more are moved, the more fade. A walk through several rooms gets there
    sooner, each Gaussian being in few of the photos and so slow to grow solid again.
    The rest of the faded stay where they are, doing nothing, until a new photo takes
    them (see _take_in) or their turn comes. For the call they are made to look just
    alive, and put back after it.
    """
    room = strategy.cap_max
    stay = None
    due = (strategy.refine_start_iter < step < strategy.refine_stop_iter
           and step % strategy.refine_every == 0)
    if due:
        if unused(splats) > cfg.spare:
            strategy.cap_max = min(room, len(splats["means"]))
        if cfg.relocate_most > 0:
            opacity = torch.sigmoid(splats["opacities"].data)
            faded = (opacity <= strategy.min_opacity).nonzero().flatten()
            most = int(cfg.relocate_most * int((opacity >= 0.02).sum()))
            if len(faded) > most:
                stay = faded[torch.randperm(len(faded), device=faded.device)[most:]]
                kept = splats["opacities"].data[stay].clone()
                splats["opacities"].data[stay] = math.log(strategy.min_opacity * 1.05
                                                          / (1.0 - strategy.min_opacity * 1.05))
    strategy.step_post_backward(params=splats, optimizers=optimizers, state=state,
                                step=step, info=info, lr=0.0)
    strategy.cap_max = room
    if stay is not None:
        splats["opacities"].data[stay] = kept


@torch.no_grad()
def shake(splats, scaler, most: float = 0.0):
    """The noise the MCMC strategy adds to positions (gsplat's inject_noise_to_position),
    with a size for each Gaussian instead of one for all. With `most`, no Gaussian is
    moved further than that many times its own longest axis."""
    opacities = torch.sigmoid(splats["opacities"].flatten())
    covars, _ = gsplat_ops.quat_scale_to_covar_preci(
        splats["quats"], torch.exp(splats["scales"]),
        compute_covar=True, compute_preci=False, triu=False)
    faint = 1.0 / (1.0 + torch.exp(-100.0 * ((1.0 - opacities) - 0.995)))
    noise = torch.randn_like(splats["means"]) * (faint * scaler).unsqueeze(-1)
    moved = torch.einsum("bij,bj->bi", covars, noise)
    if most > 0:
        longest = torch.exp(splats["scales"]).amax(dim=-1)
        far = moved.norm(dim=-1).clamp_min(1e-12)
        moved = moved * (most * longest / far).clamp(max=1.0).unsqueeze(-1)
    splats["means"].add_(moved)


class Rows:
    """A row of numbers for each of a list of things that gets longer, all zero to begin
    with. A row is stepped (as Adam steps) only when it has a gradient, and by less the
    more often it has been: half as far every thirty steps, down to a tenth."""

    def __init__(self, width: int):
        self.value = torch.zeros((0, width), device=DEVICE)
        self.mean = torch.zeros((0, width), device=DEVICE)
        self.square = torch.zeros((0, width), device=DEVICE)
        self.steps = []

    def grow(self, count: int):
        more = self.value.new_zeros((count - len(self.value), self.value.shape[1]))
        self.value = torch.cat([self.value, more])
        self.mean = torch.cat([self.mean, more])
        self.square = torch.cat([self.square, more])
        self.steps += [0] * len(more)

    @torch.no_grad()
    def step(self, row: int, grad: torch.Tensor, rate: float):
        self.steps[row] += 1
        n = self.steps[row]
        self.mean[row] = 0.9 * self.mean[row] + 0.1 * grad
        self.square[row] = 0.999 * self.square[row] + 0.001 * grad * grad
        mean = self.mean[row] / (1.0 - 0.9 ** n)
        square = self.square[row] / (1.0 - 0.999 ** n)
        self.value[row] -= rate * max(0.1, 0.5 ** (n / 30.0)) * mean / (square.sqrt() + 1e-15)


def turned(camtoworld: torch.Tensor, pose: torch.Tensor, scale: float) -> torch.Tensor:
    """The view matrix of a camera turned by pose[:3] (an axis times an angle, in the
    scene's axes, about the camera's own centre) and moved by pose[3:] metres."""
    x, y, z = pose[0], pose[1], pose[2]
    zero = torch.zeros_like(x)
    turn = torch.linalg.matrix_exp(torch.stack([
        torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])]))
    R = turn @ camtoworld[:3, :3]
    C = camtoworld[:3, 3] + pose[3:] * scale
    top = torch.cat([R.T, -(R.T @ C)[:, None]], dim=1)
    return torch.cat([top, camtoworld.new_tensor([[0.0, 0.0, 0.0, 1.0]])])


def seated(camtoworld: torch.Tensor, seat: torch.Tensor, scale: float) -> torch.Tensor:
    """The pose (camera to world) of a camera that sits in its head a little otherwise
    than was said: turned by seat[:3] (an axis times an angle) and moved by seat[3:]
    metres, both in the camera's own axes, which is where a seat in a head is fixed."""
    x, y, z = seat[0], seat[1], seat[2]
    zero = torch.zeros_like(x)
    turn = torch.linalg.matrix_exp(torch.stack([
        torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])]))
    R = camtoworld[:3, :3] @ turn
    C = camtoworld[:3, 3] + camtoworld[:3, :3] @ (seat[3:] * scale)
    top = torch.cat([R, C[:, None]], dim=1)
    return torch.cat([top, camtoworld.new_tensor([[0.0, 0.0, 0.0, 1.0]])])


# A camera the run has settled is given up for where the pictures put it when the two are
# this far apart: degrees, metres (Session._among). With a headset's poses made worse
# by a degree and two centimetres a moment (a scan of 242 photos, December 2026) and
# this at 0.8 and 0.03, the scene came to 29.0 dB, each held-out photo first lined up,
# where it comes to 30.2 with the poses as they were and 27.3 with nothing done.
OUT_DEG, OUT_M = 0.3, 0.01


def lit(render: torch.Tensor, light: torch.Tensor) -> torch.Tensor:
    """A picture as a camera that exposed differently would have taken it: each colour
    times exp(light[:3]), plus light[3:]."""
    return render * torch.exp(light[:3]) + light[3:]


class Fits:
    """What a run learns about its photos besides the scene.

    Where they were taken from. A headset's poses are off by a little: it predicts
    where the head will be, and drifts over a walk. Photos a degree out cannot all be
    matched by one scene, which is then blurred. Each moment has a small turn and a
    small move of its own, which its photos share (the two cameras are fixed to one
    head), learnt from the same loss as the scene.

    How the right camera sits beside the left. That is the headset's calibration, the
    same for every moment, and no moment's own correction can make up for it, being
    shared by the two. On the one headset it was measured on it was out by 0.03 to
    0.11 degrees, less the longer the headset had been worn (the depth sensor against
    the two cameras, and COLMAP's bundle adjustment of the photos, each on its own:
    December 2026). One small turn and move for all the right camera's photos, in that
    camera's own axes, learnt as the rest is.

    And how bright each is. A camera that sets its own exposure does not show a wall
    equally bright in two photos. Each photo has a gain and an offset for each colour.
    The scene is drawn as the average photo shows it: the mean over the photos is taken
    off, so that the scene cannot turn dark with every photo's gain turned up.
    """

    def __init__(self, cfg: TrainConfig, scale: float):
        self.pose_rate, self.light_rate, self.scale = cfg.pose_rate, cfg.light_rate, scale
        self.seat_rate = cfg.seat_rate if cfg.pose_rate > 0 else 0.0
        self.moments: dict = {}
        self.moment: list = []  # for each photo, the row of its moment
        self.right: list = []   # for each photo, whether the right camera took it
        self.pose = Rows(6)
        self.seat = Rows(6)     # one row: the right camera's seat beside the left
        self.seat.grow(1)
        self.light = Rows(6)
        self.trained: list = []  # the photos trained on, whose lights are averaged
        self.asked = self.sat = self.bright = None  # the numbers the step in hand was drawn with

    def add(self, names: list, train: list):
        """`names` is every photo so far, in order; `train` those trained on."""
        for name in names[len(self.moment):]:
            self.moment.append(self.moments.setdefault(moment_of(name), len(self.moments)))
            self.right.append(Path(name).name.startswith("right_"))
        self.pose.grow(len(self.moments))
        self.light.grow(len(names))
        self.trained = list(train)

    def view(self, i: int, camtoworld: torch.Tensor, viewmat: torch.Tensor, step: int) -> torch.Tensor:
        """Photo i's view matrix for a training step. Not learnt in the first 500 steps:
        there is nothing sharp yet to line a photo up with."""
        self.asked = self.sat = None
        if self.pose_rate <= 0 or step < 500:
            return viewmat
        self.asked = self.pose.value[self.moment[i]].clone().requires_grad_(True)
        if self.seat_rate > 0 and self.right[i]:
            self.sat = self.seat.value[0].clone().requires_grad_(True)
            camtoworld = seated(camtoworld, self.sat, self.scale)
        return turned(camtoworld, self.asked, self.scale)

    @torch.no_grad()
    def placed(self, i: int):
        """Photo i has been given a pose worked out from the pictures: what was learnt
        for its moment was learnt against the pose it had, and goes; and if the right
        camera took it, where that camera sits is in the new pose already."""
        row = self.moment[i]
        self.pose.value[row] = 0.0
        self.pose.mean[row] = 0.0
        self.pose.square[row] = 0.0
        self.pose.steps[row] = 0
        self.right[i] = False

    def settled(self, i: int, visits: int = 10) -> bool:
        """Whether photo i's moment has been trained on often enough, since its camera
        was last given, for what has been learnt of it to be worth keeping: by then it
        is where the scene shows its photos best, which is more than any pose given
        from outside can say."""
        return self.pose_rate > 0 and self.pose.steps[self.moment[i]] >= visits

    @torch.no_grad()
    def held(self, i: int, camtoworld: torch.Tensor) -> torch.Tensor:
        """Photo i's camera (camera to world) as the run has it: the pose given, as its
        camera sits in the head, with what has been learnt for its moment."""
        if self.seat_rate > 0 and self.right[i]:
            camtoworld = seated(camtoworld, self.seat.value[0], self.scale)
        if self.pose_rate <= 0:
            return camtoworld
        return torch.linalg.inv(turned(camtoworld, self.pose.value[self.moment[i]], self.scale))

    @torch.no_grad()
    def sit(self, seat):
        """The right camera's seat, as the pictures have it, for the photos that still
        have the headset's poses: taken as it is, and learnt on from there."""
        self.seat.value[0] = torch.as_tensor(seat, dtype=self.seat.value.dtype, device=self.seat.value.device)
        self.seat.mean[0] = 0.0
        self.seat.square[0] = 0.0
        self.seat.steps[0] = 0

    @torch.no_grad()
    def given(self, i: int, camtoworld: torch.Tensor) -> torch.Tensor:
        """Photo i's pose as the headset gave it, with what the run has learnt of the
        headset's cameras: that holds for a photo held out as for one trained on."""
        if self.seat_rate <= 0 or i >= len(self.right) or not self.right[i]:
            return camtoworld
        return seated(camtoworld, self.seat.value[0], self.scale)

    def seat_of(self, name: str, placed: np.ndarray) -> np.ndarray:
        """The same for a camera that is not in the scene yet: its pose as a 4x4 array."""
        if self.seat_rate <= 0 or not Path(name).name.startswith("right_"):
            return placed
        with torch.no_grad():
            pose = seated(torch.from_numpy(np.asarray(placed, np.float32)).to(DEVICE), self.seat.value[0], self.scale)
        return pose.cpu().numpy().astype(np.float64)

    def shown(self, i: int, render: torch.Tensor) -> torch.Tensor:
        """The scene as drawn for photo i, as bright as that photo is."""
        self.bright = None
        if self.light_rate <= 0:
            return render
        self.bright = self.light.value[i].clone().requires_grad_(True)
        return lit(render, self.bright - self.light.value[self.trained].mean(dim=0))

    def step(self, i: int):
        """After the loss has gone backward: photo i's own numbers take their step."""
        if self.asked is not None and self.asked.grad is not None:
            self.pose.step(self.moment[i], self.asked.grad, self.pose_rate)
        if self.sat is not None and self.sat.grad is not None:
            self.seat.step(0, self.sat.grad, self.seat_rate)
        if self.bright is not None and self.bright.grad is not None:
            self.light.step(i, self.bright.grad, self.light_rate)

    def summary(self) -> dict:
        """How far the cameras were moved and how unequal the photos are, to report."""
        found = {}
        if self.pose_rate > 0 and len(self.pose.value):
            turn = torch.rad2deg(self.pose.value[:, :3].norm(dim=1))
            move = self.pose.value[:, 3:].norm(dim=1) * 1000.0
            found["turned_deg"] = [round(float(turn.median()), 3), round(float(turn.max()), 3)]
            found["moved_mm"] = [round(float(move.median()), 1), round(float(move.max()), 1)]
        if self.seat_rate > 0:
            seat = self.seat.value[0]
            found["seat_deg"] = [round(float(v), 3) for v in torch.rad2deg(seat[:3])]
            found["seat_mm"] = [round(float(v) * 1000.0, 2) for v in seat[3:]]
        if self.light_rate > 0 and self.trained:
            gain = self.light.value[self.trained][:, :3].mean(dim=1)
            found["gain_spread"] = round(float(gain.std()), 4)
        return found


@torch.no_grad()
def frame_box(means: torch.Tensor, box: list | None) -> list:
    """The box that positions are sent in, as [x, y, z of its low corner, step]: a
    position is sent as three whole numbers 0..65535, each times the step from the corner.

    A half-precision number, which is what a plain run sends, is exact to one part in
    two thousand of how far the position is from the origin: 3 mm at 5 m, 15 mm at 30 m.
    That is no way to send a scene that grows as far as its wearer walks. In a box every
    position is as exact as every other, to the box's size over 65536: under a
    millimetre for 50 m.

    The box is taken from where nearly all the Gaussians are (a few fly far off, and one
    of those would otherwise set its size), half as large again on every side, and is
    kept until they come within a tenth of its edge: a new box changes every position
    sent, and so costs a whole frame instead of a difference.
    """
    some = means if len(means) <= 200_000 else means[torch.randint(len(means), (200_000,), device=means.device)]
    edges = torch.tensor([0.002, 0.998], device=means.device)
    low, high = torch.quantile(some.float(), edges, dim=0).cpu().numpy().astype(np.float64)
    if box is not None:
        corner, side = np.asarray(box[:3]), box[3] * 65535.0
        margin = 0.1 * side
        if (low >= corner + margin).all() and (high <= corner + side - margin).all():
            return box
    side = float((high - low).max()) * 2.0 + 1e-3
    corner = (low + high) / 2.0 - side / 2.0
    return [float(corner[0]), float(corner[1]), float(corner[2]), side / 65535.0]


@torch.no_grad()
def pack_frame(splats, min_alpha: float = 0.02, box: list | None = None) -> tuple[bytes, int, bytes | None]:
    # Format implementation adapted from Spark 2.4.0, MIT. See THIRD_PARTY_NOTICES.md.
    """Encode the Gaussians in Spark's PackedSplats layout: 16 bytes each, ready to upload.

    Per Gaussian, little-endian: rgba (4 x u8), centre (3 x float16), rotation axis as
    octahedral u, v (2 x u8), log-scales (3 x u8), rotation angle (u8). This mirrors
    `setPackedSplat` in spark.module.js with its default encoding.

    With a `box` (frame_box) the centre is three whole numbers of 16 bits in that box
    instead, and a Gaussian outside it is switched off. The centres as float16 are then
    returned as well ([N, 6] bytes), for a viewer that reads no box.
    """
    # Every Gaussian is sent, in training order, so that consecutive frames line up
    # index for index and can be sent as differences.
    opacity = torch.sigmoid(splats["opacities"])
    opacity = torch.where(opacity > min_alpha, opacity, torch.zeros_like(opacity))
    rgb = (splats["sh0"][:, 0, :] * SH_C0 + 0.5).clamp(0, 1)
    rgba = (torch.cat([rgb, opacity[:, None]], dim=-1) * 255).round().to(torch.uint8)
    centre = splats["means"].clamp(-6e4, 6e4).half().contiguous().view(torch.uint8)
    plain = None
    if box is not None:
        plain = centre.reshape(-1, 6).cpu().numpy().tobytes()
        corner = torch.tensor(box[:3], device=splats["means"].device, dtype=torch.float32)
        cells = ((splats["means"] - corner) / box[3]).round()
        inside = ((cells >= 0) & (cells <= 65535)).all(dim=-1)
        rgba = torch.where(inside[:, None], rgba, torch.zeros_like(rgba))
        # 16 bits each, low byte first: through 32 bits, as there is no unsigned 16.
        cells = cells.clamp(0, 65535).to(torch.int32)
        centre = torch.stack([cells & 0xFF, cells >> 8], dim=-1).to(torch.uint8)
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
    return packed.cpu().numpy().tobytes(), int(packed.shape[0]), plain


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
            # Recorded as a plain run sends them: what replays them reads no box.
            current = frame.rows(boxed=False)
            payload = delta_payload(current, base)
            header = {**frame.header(boxed=False), "reset": len(base) == 0, "bytes": len(payload)}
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
    centres: list | None = None  # the box positions are sent in (frame_box), if any
    plain: bytes | None = None   # then: the positions as float16, for a viewer that reads no box

    def rows(self, boxed: bool = True) -> np.ndarray:
        """The Gaussians as [count, 16] bytes: with positions in the box if there is one
        and the viewer reads it (`boxed`), else as float16."""
        rows = np.frombuffer(self.data, np.uint8).reshape(-1, 16)
        if boxed or self.plain is None:
            return rows
        rows = rows.copy()
        rows[:, 4:10] = np.frombuffer(self.plain, np.uint8).reshape(-1, 6)
        return rows

    def header(self, boxed: bool = True) -> dict:
        """What a viewer is told of this frame, besides its size."""
        told = {"seq": self.seq, "step": self.step, "gaussians": self.count,
                "psnr": self.psnr, "loss": self.loss, "elapsed": self.elapsed}
        if boxed and self.centres is not None:
            told["centres"] = self.centres
        return told


class Session:
    """One training run. `Session.current` is what the HTTP handlers talk to."""

    def __init__(self, cfg: TrainConfig, loader, run: int = 1, viewers=lambda: 0,
                 runs_dir: Path | None = None, more_dir: Path | None = None):
        self.cfg = cfg
        self.runs_dir = runs_dir
        self.more_dir = more_dir  # where photos that arrive during the run are put
        self.incoming: list = []  # those photos, read and waiting for the training thread
        self.total_steps = cfg.max_steps  # grows with the photos
        self.box = None  # the box positions are sent in, for a run that takes more photos
        self.views = {"growing": False, "photos": 0, "added": 0, "held_out": 0,
                      "seeded": 0, "moved": 0, "full": False, "at_cap": False, "cap": cfg.cap,
                      "sensed": 0}
        self.recorder: Recorder | None = None
        self.recording = ""  # name of the replay file, once the run has finished
        self.loader = loader
        self.viewers = viewers  # how many viewers are connected right now
        self.run = run
        self.born = time.time()
        # Where the time went, in seconds, besides the training steps themselves; and,
        # for a run that takes more photos, how the photos held out look as it goes,
        # those of the scan apart from those added: [step, photos, scan dB, added dB].
        self.took = {"intake": 0.0, "measure": 0.0, "publish": 0.0, "checks": 0.0}
        self.checks: list = []
        # What the Gaussians are like as the run goes, every 250 steps: [step, how many,
        # the share nearly transparent (under 0.02), their mean opacity, the size of the
        # middle one and of the largest in a hundred (its longest axis, in mm), the
        # training loss, the share faded out (0.005 or less)].
        self.shape: list = []
        self.fits: dict = {}  # how far the cameras have been moved, and how unequal the photos
        # Cameras put right from the pictures while the run goes (scripts/refine.py):
        # those that have come and wait for the training thread, and what has been done
        # with them: how many photos they have placed, the last of them at which step.
        self.reposed: list = []
        self.placed: dict = {}
        self.put: set = set()   # the photos that have a camera from the pictures
        self.whole: dict = {}   # the pictures' cameras as they last came, in the scene's coordinates: name -> 4x4
        self.at_end = None  # called with this run each time it comes to its end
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
            "took": {key: round(value, 1) for key, value in self.took.items()},
            "checks": self.checks[-200:],
            "shape": self.shape[-200:],
            "fits": self.fits,
            "placed": self.placed,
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

    def take_poses(self, poses: list, seat: list | None) -> dict:
        """Where this run's photos were really taken, worked out from the pictures
        themselves: [name, R (nine numbers, camera to world, rows first), C] for each, in
        the coordinates the scene was given in, and how the right camera sits beside
        the left (six numbers, as seated takes them) for the photos not among them.
        The training thread takes them up at its next step (_repose)."""
        with self.cond:
            self.reposed.append((poses, seat))
            self.cond.notify_all()
        return {"ok": True, "taken": len(poses)}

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
        began = time.time()
        # A run that takes more photos sends positions in a box, exact however far the
        # scene goes; a plain run sends them as it always did.
        if self.views["growing"]:
            self.box = frame_box(splats["means"].detach(), self.box)
        data, count, plain = pack_frame(splats, box=self.box)
        elapsed = time.time() - self.started
        with self.cond:
            seq = len(self.history) + 1
            frame = Frame(seq, step, data, count, psnr, loss, elapsed, self.box, plain)
            self.history.append({"step": step, "gaussians": count, "psnr": psnr,
                                 "loss": loss, "elapsed": elapsed})
            if live:
                self.frame = frame
                self.want_frame = False
                self.cond.notify_all()
        if self.recorder:
            self.recorder.add(frame)
        self.took["publish"] += time.time() - began

    def _check(self, scene: Scene, splats, viewmats, step: int):
        """How the photos held out look now, six of the scan's and six of those added
        since: whether what was built first stays as good while more is added, and how
        far behind it the new parts are."""
        began = time.time()
        first = [i for i in scene.val_idx if i in self.scan_val]
        later = [i for i in scene.val_idx if i not in self.scan_val]
        found = []
        for views in (first, later):
            views = views[:: max(1, len(views) // 6)][:6]
            values = self._psnr_of(scene, splats, viewmats, views)
            found.append(round(float(np.mean(values)), 2) if values else None)
        self.checks.append([step, len(scene.images), *found])
        self.took["checks"] += time.time() - began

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

    def _fitted(self, scene: Scene, splats, viewmats) -> dict | None:
        """Held-out photos again, each first lined up with the scene and matched to it
        in brightness, as the photos trained on are while the run goes (Fits). A photo
        held out has had no such chance: measured from where the headset said it was
        taken, a scene made sharper by moving its cameras looks worse than it is. The
        scene is not changed by this. Over 24 of them at most, with the figure for the
        same photos as they were. None if the run is stopped or taken up again."""
        views = scene.val_idx[:: max(1, -(-len(scene.val_idx) // 24))]
        scale = transform_scale(scene.transform)
        still = {name: value.detach() for name, value in splats.items()}
        colors = torch.cat([still["sh0"], still["shN"]], 1)
        before = self._psnr_of(scene, splats, viewmats, views)
        # Lined up and matched in brightness, which is the figure; then each of the two
        # alone, which says how much of the difference from "as given" is where the
        # camera was said to be and how much is how the photo was exposed.
        after = {"both": [], "pose_only": [], "light_only": []}
        for i in views:
            pixels = scene.images[i].to(DEVICE)[None].float() / 255.0
            height, width = pixels.shape[1:3]
            fits = getattr(self, "fitting", None)
            base = scene.camtoworlds[i] if fits is None else fits.given(i, scene.camtoworlds[i])
            for kind, values in after.items():
                pose = torch.zeros(6, device=DEVICE, requires_grad=kind != "light_only")
                light = torch.zeros(6, device=DEVICE, requires_grad=kind != "pose_only")
                optimizer = torch.optim.Adam([group for group in (
                    {"params": [pose], "lr": 1.5e-3}, {"params": [light], "lr": 2e-2})
                    if group["params"][0].requires_grad])

                def drawn():
                    render, _, _ = rasterization(
                        means=still["means"], quats=still["quats"],
                        scales=torch.exp(still["scales"]),
                        opacities=torch.sigmoid(still["opacities"]), colors=colors,
                        viewmats=turned(base, pose, scale)[None],
                        Ks=scene.Ks[i][None], width=width, height=height,
                        sh_degree=self.cfg.sh_degree,
                    )
                    return lit(render, light)

                for _ in range(40):
                    if self.stop_flag or self.incoming:
                        return None
                    shown = drawn()
                    ssim = 1.0 - fused_ssim(
                        shown.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
                    )
                    loss = F.l1_loss(shown, pixels) * (1.0 - self.cfg.ssim_lambda) + ssim * self.cfg.ssim_lambda
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.92
                with torch.no_grad():
                    mse = F.mse_loss(drawn().clamp(0, 1), pixels)
                values.append(-10.0 * math.log10(max(mse.item(), 1e-10)))
        if not views:
            return None
        return {"psnr": round(float(np.mean(after["both"])), 2), "as_given": round(float(np.mean(before)), 2),
                "pose_only": round(float(np.mean(after["pose_only"])), 2),
                "light_only": round(float(np.mean(after["light_only"])), 2),
                "views": len(views),
                "held_out": {scene.names[i]: round(value, 2) for i, value in zip(views, after["both"])}}

    @torch.no_grad()
    def _psnr_of(self, scene: Scene, splats, viewmats, views: list) -> list:
        values = []
        for i in views:
            pixels = scene.images[i].to(DEVICE).float() / 255.0
            height, width = pixels.shape[:2]
            # From where the headset said the photo was taken, with what the run has
            # learnt of how the headset's cameras sit (Fits.given): nothing of the
            # photo's own.
            fits = getattr(self, "fitting", None)
            view = viewmats[i] if fits is None else torch.linalg.inv(fits.given(i, scene.camtoworlds[i]))
            render, _, _ = rasterization(
                means=splats["means"], quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=torch.cat([splats["sh0"], splats["shN"]], 1),
                viewmats=view[None], Ks=scene.Ks[i][None],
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
                 scale: float, width: int, height: int, sensed: tuple | None = None):
        """How far away things are in a new photo, at the points of a grid, from the
        photo its twin camera took at the same moment (growth.pair_depths). Returns
        columns and rows on the small picture and distances in the scene's units, for
        the points that could be measured, or None with no twin or too few of them.
        A thing too far off to say how far counts as measured: `far_m` away.

        With `sensed`, the photo's distances from the headset's depth sensor (columns
        and rows on the photo, distances in the scene's units): those are returned, and
        the two cameras measure only the points of the grid the sensor says nothing
        near, which is what is out of its reach."""
        known = None
        if sensed is not None:
            tall, wide = view["image"].shape[:2]
            known = (sensed[0] * width / wide, sensed[1] * height / tall, sensed[2])
        measured = self._pair(view, placed, twins, scene, scale, width, height, sensed)
        if known is None or measured is None:
            return known if measured is None else measured
        return tuple(np.concatenate([a, b]) for a, b in zip(known, measured))

    def _pair(self, view: dict, placed: np.ndarray, twins: dict, scene: Scene,
              scale: float, width: int, height: int, sensed: tuple | None):
        """_measure's distances from the two cameras."""
        side, _, number = Path(view["name"]).stem.partition("_")
        other_name = f"{'right' if side == 'left' else 'left'}_{number}.jpg"
        if side not in ("left", "right") or not number:
            return None
        # The two cameras as the run has learnt they sit beside each other: a tenth of
        # a degree between them is a pixel of the shift that distance is told by. A
        # camera the pictures have placed has that in its pose already.
        fits = getattr(self, "fitting", None)
        other = twins.get((moment_of(other_name), other_name))
        if other is not None:
            other_image, other_K = other["image"], other["K"]
            if other.get("seated"):
                other_placed = other["placed"]
            else:
                other_placed = place_camera(scene.transform, other["R"], other["C"])
                if fits is not None:
                    other_placed = fits.seat_of(other_name, other_placed)
        elif other_name in scene.names:
            index = scene.names.index(other_name)
            other_image = scene.images[index].cpu().numpy()
            other_K = scene.Ks[index].cpu().numpy().astype(np.float64)
            there = scene.camtoworlds[index]
            other_placed = (there if fits is None else fits.given(index, there)).cpu().numpy().astype(np.float64)
        else:
            return None
        if fits is not None and not view.get("seated"):
            placed = fits.seat_of(view["name"], placed)
        image = view["image"]
        tall, wide = image.shape[:2]
        columns, rows = np.meshgrid(np.linspace(12, wide - 13, 40), np.linspace(12, tall - 13, 40))
        columns, rows = columns.ravel(), rows.ravel()
        if sensed is not None:
            left = unsensed(columns, rows, sensed[0], sensed[1], (wide - 25) / 39)
            if left.sum() < 8:
                return None
            columns, rows = columns[left], rows[left]
        try:
            far = pair_depths(columns, rows, image, view["K"], placed, other_image, other_K,
                              other_placed, 0.3 * scale, self.cfg.far_m * scale, reach=6)
        except Exception:  # a photo is never lost to this: it is put by guess instead
            print(f"[run {self.run}] measuring {view['name']} failed:\n{traceback.format_exc()}", flush=True)
            return None
        # A far thing is believed where its neighbours on the grid are far too.
        sure = borne_out(columns, rows, far, 8.0 * scale, 2.5 * (wide - 25) / 39)
        if sure.sum() < 8:
            return None
        return columns[sure] * width / wide, rows[sure] * height / tall, far[sure]

    @torch.no_grad()
    def _repose(self, scene: Scene, fits, schedule: Schedule, step: int) -> torch.Tensor:
        """The cameras that were worked out from the pictures take the place of the
        headset's, for the photos of this run that they are for. Returns every camera's
        view matrix. The pictures are trusted for how one camera sits against those
        taken about it, and the run for where the whole of them is: a camera that the
        run has settled stays (_settled), and each of the rest is put among the settled
        ones as the pictures have it sitting against them (_among). That is the cameras
        the pictures have not placed before, those held out, which nothing trains on
        and which so have the latest every time, and a settled one that the pictures
        have far from where the run does (_among). For a camera that is placed, what
        was learnt against the pose it had is dropped with that pose. A run near its
        end is given the steps to settle (Schedule.stay); one that has finished is not
        taken up again for this."""
        with self.cond:
            waiting, self.reposed = self.reposed, []
        if scene.transform is None:
            return torch.linalg.inv(scene.camtoworlds)
        for poses, seat in waiting:
            for name, R, C in poses:
                self.whole[name] = place_camera(scene.transform, np.asarray(R, np.float64).reshape(3, 3),
                                                np.asarray(C, np.float64).reshape(3))
            # How the right camera sits, as the pictures have it, for the photos they
            # have not placed: taken while the run has learnt little of it itself.
            if fits is not None and seat is not None and fits.seat_rate > 0 and fits.seat.steps[0] < 200:
                fits.sit(seat)
        settled = self._settled(scene, fits)
        count = out = 0
        for i, name in enumerate(scene.names):
            placed = self._among(scene, fits, name, settled)
            if placed is None:
                continue
            scene.camtoworlds[i] = torch.from_numpy(placed).float().to(DEVICE)
            if fits is not None:
                fits.placed(i)
            self.put.add(i)
            count += 1
            out += name in settled["all"]
        if count and self.state != "done":
            schedule.stay(step)
            self.total_steps = schedule.total
        # "out": the settled cameras that the pictures had far from where the run did.
        self.placed = {"photos": len(self.put), "of": len(scene.names), "step": step,
                       "times": self.placed.get("times", 0) + 1, "last": count,
                       "out": self.placed.get("out", 0) + out}
        print(f"[run {self.run}] step {step}: {count} cameras put where the pictures have them "
              f"({out} of them settled ones that were far out), {len(self.put)} of {len(scene.names)} in all", flush=True)
        return torch.linalg.inv(scene.camtoworlds)

    def _settled(self, scene: Scene, fits) -> dict:
        """The cameras of this run that are left where they are when the pictures'
        cameras come: those it trains on that the pictures have placed once already,
        and those it has trained on enough since they were given (Fits.settled). What
        the run learns for such a camera puts it where its scene shows the photo best,
        which no pose from outside does; and what was learnt goes when a camera is
        placed, and is long in coming back on a walk, where a moment has its turn once
        in a thousand steps. With them, for the left camera's, the two things the rest
        are placed by: the camera as the pictures have it and as the run has it.
        {"all": the names, "when": the moments' numbers, "seen": [n, 4, 4], "held": [n, 4, 4]}

        (Tried without this, every camera taking the pictures' pose each time one came,
        four ways of laying those on the headset's: the scene came out no sharper, 30.4
        dB for a scan of 242 photos and 27.6 to 27.8 for a walk of 1501, each held-out
        photo first lined up, which is what they come to without; and on the walk the
        pictures' whole shape was centimetres from the headset's, and other every time
        it was worked out.)"""
        found = {"all": {}, "when": [], "seen": [], "held": []}
        train = set(scene.train_idx)
        for i, name in enumerate(scene.names):
            if i not in train or name not in self.whole:
                continue
            if i not in self.put and not (fits is not None and fits.settled(i)):
                continue
            here = scene.camtoworlds[i] if fits is None else fits.held(i, scene.camtoworlds[i])
            here = here.cpu().numpy().astype(np.float64)
            found["all"][name] = here
            when = moment_of(name)
            if Path(name).name.startswith("left_") and when.isdigit():
                found["when"].append(int(when))
                found["seen"].append(self.whole[name])
                found["held"].append(here)
        found["when"] = np.array(found["when"])
        return found

    def _among(self, scene: Scene, fits, name: str, settled: dict, most: int = 12) -> np.ndarray | None:
        """Where a photo's camera goes by the pictures (4x4, camera to world), or None
        when they have no camera for it or it is one that is left where it is. Among
        the settled cameras taken nearest it in time, as the pictures have it sitting
        against those (growth.among); as the pictures have it outright while there are
        no such yet, which is how a scan's cameras are first put right. A settled
        camera is left, unless that is OUT_DEG or OUT_M from where the run has it."""
        seen = self.whole.get(name)
        if seen is None:
            return None
        when = moment_of(name)
        held = settled["all"].get(name)
        if len(settled["when"]) < 4 or not when.isdigit():
            return seen if held is None else None
        near = np.argsort(np.abs(settled["when"] - int(when)))[:most]
        placed = among(seen, np.stack([settled["seen"][k] for k in near]), np.stack([settled["held"][k] for k in near]))
        if held is None:
            return placed
        # A settled camera stays, unless the pictures have it far from where the run
        # does: then what the run learnt for it has not put it right, as it cannot a
        # pose that was given a degree out, and the pictures' word is taken. A headset
        # that tracks worse than the one this was written with is what this is for.
        turn = np.degrees(np.arccos(np.clip((np.trace(held[:3, :3].T @ placed[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
        apart = np.linalg.norm(held[:3, 3] - placed[:3, 3]) / transform_scale(scene.transform)
        return placed if turn > OUT_DEG or apart > OUT_M else None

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
        # One that the pictures have a camera for already (_repose) comes in where they
        # put it, among the cameras the run has settled, and with how its camera sits in
        # the head in that.
        if any(view["name"] in self.whole for view in arrived):
            settled = self._settled(scene, getattr(self, "fitting", None))
            for view in arrived:
                placed = self._among(scene, getattr(self, "fitting", None), view["name"], settled)
                if placed is not None:
                    view["placed"], view["seated"] = placed, True
        measured = 0
        fresh, seeds = [], []
        seeded = 0
        beforehand = []
        for view in arrived:
            if view["name"] in have:
                continue
            have.add(view["name"])
            index = len(scene.images)
            if view.get("seated"):
                beforehand.append(index)
            placed = view["placed"] if view.get("seated") else place_camera(scene.transform, view["R"], view["C"])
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
                began = time.time()
                sensed = view.get("sensed") if cfg.depth else None
                if sensed is not None:
                    sensed = (sensed[0], sensed[1], sensed[2] * scale)
                    self.views["sensed"] += 1
                told = self._measure(view, placed, twins, scene, scale, width, height, sensed)
                self.took["measure"] += time.time() - began
                measured += told is not None
            found = seed_points(need, drawn[:, :, 3], small, K, placed,
                                0.3 * scale, 4.0 * scale, start, rng, told=told, beyond=8.0 * scale)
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
            # As many more as there is room for are added. With the scene at its most,
            # the rest take the places of the faintest Gaussians anywhere, a few in a
            # hundred of the scene at a time, so that a walk can go on as long as it
            # likes and the newest place is never the one left empty.
            # Those that have faded out are doing nothing where they are, and are used
            # first, wherever they are.
            order = torch.randperm(count)
            idle = int((torch.sigmoid(splats["opacities"]) < 0.01).sum())
            moved = min(count, idle)
            added = max(0, min(count - moved, most - len(splats["means"])))
            if unused(splats) > cfg.spare:
                added = 0  # more than the scene uses already
            moved += min(count - moved - added, max(0, len(splats["means"]) * 3 // 100 - moved))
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
        if self.fitting:
            self.fitting.add(scene.names, scene.train_idx)
            for index in beforehand:
                self.fitting.placed(index)
        self.put.update(beforehand)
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
        self.scan_val = set(scene.val_idx)
        self.scene_info = {
            "name": scene.name, "images": len(scene.images),
            "center": scene.center, "radius": scene.radius, "up": scene.up,
            "view": scene.view, "to_world": scene.to_world, "floor": scene.floor,
            "anchored": scene.anchored,
        }
        # The positions' learning rate goes by the size of the scene, which gsplat takes
        # from how far apart the scan's cameras are. A scene that grows is not the size
        # of its scan: after a scan made standing in one place the rate came to a
        # quarter of what a room walked round has, and everything added later moved
        # that slowly. So it is not less than a room's: cameras 1.5 m from the middle.
        reach = scene.scene_scale
        if grow:
            reach = max(reach, 1.1 * 1.5 * transform_scale(scene.transform))
        splats, optimizers = create_splats(scene, cfg, reach)
        # What that comes to in the room: the positions' first learning rate, in mm.
        if scene.transform is not None:
            self.scene_info["position_rate_mm"] = round(
                1.6e-4 * reach / transform_scale(scene.transform) * 1000, 3)
        # After the last photo the run goes on for half a plain run's length, and not
        # less than 500 steps nor more than 3000: what was started last has to settle.
        schedule = Schedule(cfg.max_steps, cfg.steps_per_view,
                            tail=min(max(cfg.max_steps // 2, 500), 3000))
        mcmc = cfg.strategy == "mcmc"
        if mcmc:
            strategy = MCMCStrategy(cap_max=cfg.cap, refine_every=max(int(cfg.refine_every), 10),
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
        # How badly the scene shows each photo, of late: the loss of the last steps that
        # trained on it. A photo not yet trained on counts as the worst there is.
        shown_loss = torch.zeros(len(scene.images), device=DEVICE)
        chosen_from = [None, 0]  # the photos trained on, as a tensor, and how many they were

        def worst(train: list):
            nonlocal shown_loss
            if len(shown_loss) < len(scene.images):
                more = len(scene.images) - len(shown_loss)
                shown_loss = torch.cat([shown_loss, shown_loss.max().expand(more).clone()])
            if chosen_from[1] != len(train):
                chosen_from[0], chosen_from[1] = torch.tensor(train, device=DEVICE), len(train)
            known = shown_loss[chosen_from[0]]
            known = torch.where(known > 0, known, known.max().clamp_min(1e-4))
            return train[int(torch.multinomial(known ** cfg.prefer_power, 1))]

        sampler = ViewSampler(scene.train_idx, lambda n: torch.randperm(n).tolist(),
                              visits=max(cfg.steps_per_view // 2, 1),
                              prefer=cfg.prefer, choose=worst if cfg.prefer > 0 else None)
        split = MomentSplit(scene.names)
        rng = np.random.default_rng(0)
        # A headset's scan is in metres and its cameras are where the headset said:
        # those and the photos' brightness are learnt with the scene (Fits).
        self.fitting = fits = None
        if scene.to_world is not None and scene.transform is not None:
            self.fitting = fits = Fits(cfg, transform_scale(scene.transform))
            fits.add(scene.names, scene.train_idx)
        fit_due = False  # the held-out photos are still to be fitted, the run being done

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
                began = time.time()
                viewmats = self._take_in(scene, splats, optimizers, strategy, schedule,
                                         sampler, split, step, rng)
                self.took["intake"] += time.time() - began
            if self.reposed:
                viewmats = self._repose(scene, fits, schedule, step)
            if step >= schedule.total:
                if self.state != "done":
                    self.final = self._final(scene, splats, viewmats)
                    self.finished = time.time()
                    self.state = "done"
                    self._close_recorder(keep=True)
                    with self.cond:
                        self.cond.notify_all()
                    if self.at_end:
                        self.at_end(self)
                    fit_due = fits is not None
                    continue
                if fit_due:
                    fit_due = False
                    fitted = self._fitted(scene, splats, viewmats)
                    if fitted and self.final is not None:
                        self.final = {**self.final, "fitted": fitted}
                        if self.at_end:
                            self.at_end(self)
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

            view = fits.view(i, scene.camtoworlds[i], viewmats[i], step) if fits else viewmats[i]
            renders, alphas, info = rasterization(
                means=splats["means"], quats=splats["quats"],
                scales=torch.exp(splats["scales"]),
                opacities=torch.sigmoid(splats["opacities"]),
                colors=torch.cat([splats["sh0"], splats["shN"]], 1),
                viewmats=view[None], Ks=scene.Ks[i][None],
                width=width, height=height, sh_degree=sh_degree,
                packed=False, absgrad=False,
            )
            strategy.step_pre_backward(
                params=splats, optimizers=optimizers, state=strategy_state,
                step=step, info=info,
            )
            shown = fits.shown(i, renders) if fits else renders
            l1 = F.l1_loss(shown, pixels)
            ssim = 1.0 - fused_ssim(
                shown.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1 * (1.0 - cfg.ssim_lambda) + ssim * cfg.ssim_lambda
            if cfg.prefer > 0 and i < len(shown_loss):
                with torch.no_grad():
                    before = shown_loss[i]
                    shown_loss[i] = torch.where(before > 0, 0.7 * before + 0.3 * loss.detach(), loss.detach())
            if mcmc:
                loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean()
                loss = loss + 0.01 * torch.exp(splats["scales"]).mean()
            loss.backward()
            for optimizer in optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if fits:
                fits.step(i)
            if grow:
                with torch.no_grad():
                    # The step was taken at the rate of the Gaussian with the most:
                    # each of the others keeps its own share of where it went.
                    moved_by = splats["means"].data - held
                    splats["means"].data.copy_(held + moved_by * (rates / most_rate).unsqueeze(-1))
                    held = splats["means"].detach().clone()
                    # The strategy moves and adds Gaussians (adds none while most of
                    # those there are go unused); the noise is added here, each
                    # Gaussian's by its own rate at the next step.
                    tidy(strategy, strategy_state, splats, optimizers, step, info, cfg)
                    means = splats["means"].detach()
                    if len(means) != len(held) or step % strategy.refine_every == 0:
                        self.lead = inherit_rates(self.lead, held, means)
                    shake(splats, means_lr * strategy.noise_lr * cfg.noise
                          * own_rates(self.lead, step + 1, self.slope, schedule.end), cfg.noise_most)
            elif mcmc:
                # The noise it would add to positions is added here instead (shake), by
                # the rate the next step will use. No Gaussians are added while most of
                # those there are go unused.
                tidy(strategy, strategy_state, splats, optimizers, step, info, cfg)
                with torch.no_grad():
                    shake(splats, means_lr * strategy.noise_lr * cfg.noise
                          * schedule.factor(step + 1), cfg.noise_most)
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
            if grow and (done % 500 == 0 or final):
                self._check(scene, splats, viewmats, done)
            if fits and (done % 250 == 0 or final):
                self.fits = fits.summary()
            if done % 250 == 0 or final:
                with torch.no_grad():
                    opacity = torch.sigmoid(splats["opacities"])
                    some = torch.randint(len(opacity), (min(len(opacity), 100_000),), device=opacity.device)
                    longest = torch.exp(splats["scales"][some]).amax(dim=-1)
                    sizes = torch.quantile(longest, torch.tensor([0.5, 0.99], device=longest.device))
                    per_mm = 1000.0 / (transform_scale(scene.transform) if scene.transform is not None else 1.0)
                    self.shape.append([done, len(opacity), round(float((opacity < 0.02).float().mean()), 3),
                                       round(float(opacity.mean()), 3),
                                       round(float(sizes[0]) * per_mm, 1), round(float(sizes[1]) * per_mm, 1),
                                       round(float(self.loss), 4),
                                       round(float((opacity <= 0.005).float().mean()), 3)])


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
        self.kept = threading.Lock()  # one writer of summaries.jsonl at a time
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

    def keep(self, session: Session | None):
        """What a run has come to is kept, a line in `summaries.jsonl` beside the
        recordings: each time it comes to its end (a run that takes more photos does so
        again after them), and when it is stopped or forgotten. A reset on the headset
        used to leave nothing to tell afterwards what the run had done."""
        if session is None or session.step == 0:
            return
        try:
            told = session.status()
            history = told.pop("history")
            told["history"] = history[:: max(1, len(history) // 60)]
            told["key"] = f"{session.born:.0f}-{session.run}"
            told["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            with self.kept, open(self.runs_dir / "summaries.jsonl", "a", encoding="utf-8") as file:
                file.write(json.dumps(told) + "\n")
        except Exception as error:  # a summary is never worth a run
            print(f"[runs] a summary could not be kept: {error}", flush=True)

    def summaries(self, most: int = 10) -> list:
        """The last runs, newest first, each as it was last kept (see keep)."""
        try:
            lines = (self.runs_dir / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        found = {}
        for line in lines[-20 * most:]:
            try:
                told = json.loads(line)
            except ValueError:
                continue
            found.pop(told.get("key"), None)  # the later line of a run takes its place, last
            found[told.get("key")] = told
        return list(found.values())[::-1][:most]

    def start(self, options: dict) -> Session:
        with self.lock:
            if self.session is not None:
                self.session.stop()
                self.session.thread.join(timeout=30)
                self.keep(self.session)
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
            self.session.at_end = self.keep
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
            if url.path == "/api/runs":  # what the last runs came to, kept when they ended
                return self._json(app.summaries())
            if url.path == "/api/recordings":
                return self._json(app.recordings())
            if url.path.startswith("/api/recording/"):
                return self._recording(url.path.rsplit("/", 1)[1])
            if url.path == "/api/stream":
                return self._stream(query.get("id", [""])[0] or str(id(self)),
                                    query.get("centres", [""])[0] == "box")
            return self._static(url.path)

        def _stream(self, viewer, boxed=False):
            """Push frames for as long as the viewer stays connected.

            `boxed` is a viewer that asked for positions in a box (`centres=box`), which
            a scene that grows has (frame_box); one that did not gets float16 as ever.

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
                    current = frame.rows(boxed)
                    payload = delta_payload(current, base)
                    header = {"run": run, **frame.header(boxed),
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
                if url.path == "/api/poses":
                    # Where its photos were really taken, from the pictures (Session.take_poses).
                    session = app.session
                    if session is None or session.cfg.scene != options.get("scene"):
                        return self._json({"ok": False, "error": "that scene is not training"})
                    return self._json(session.take_poses(options.get("poses", []), options.get("seat")))
                if url.path == "/api/stop":
                    if app.session:
                        app.session.stop()
                        app.session.thread.join(timeout=30)
                        app.keep(app.session)
                    return self._json({"ok": True})
                if url.path == "/api/reset":  # stop, and leave nothing for viewers to show
                    with app.lock:
                        if app.session:
                            app.session.stop()
                            app.session.thread.join(timeout=30)
                            app.keep(app.session)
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
