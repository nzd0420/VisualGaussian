"""A scene that grows while it trains: the parts that need no GPU.

A scan is trained as before. While that goes on the wearer walks into a room the scan
did not cover, and the headset sends more photos. Each one joins the run in progress:
the run gets longer, new Gaussians are put where the photo sees nothing yet or the
wrong thing, as many as a photo of the scan has, and the photo is trained on with the rest. (docs/online-reconstruction-plan.zh-CN.md)

Here are the decisions that make that up, kept apart from the trainer so that they can
be checked on a computer without a GPU (scripts/growth_check.py):

  Schedule      how long the run is, and the positions' learning rate at each step
  ViewSampler   which photo to train on next
  MomentSplit   which of the new photos are held out
  place_camera  a new photo's camera, in the coordinates the scene is trained in
  view_need     where a new photo needs Gaussians: nothing built there, or the wrong thing
  pair_depths   how far away things are, from the two photos taken at one moment
  seed_points   where to put new Gaussians for a photo
  photo_share   how many Gaussians a new photo is owed, for the scene to be as dense
                where the wearer went later as where the scan was made

Needs numpy only.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np


class Schedule:
    """How long the run is, and how far the positions' learning rate has come down.

    A run that gets no more photos is as it always was: `max_steps` steps, with the
    learning rate falling by the same factor every step to `end` (1%) of its start.

    Photos that arrive make the run longer, by `steps_per_view` each, and never leave
    less than `tail` steps to go: new Gaussians start as random points and need the
    steps. They also need a learning rate that can still move them, so the rate is put
    back to `hold` (30%) of its start if it had fallen below that, and comes down from
    there over the steps that are left. While photos keep arriving it therefore stays at
    30% or more; when they stop it finishes as an ordinary run does.

    A run that has finished can be taken up again the same way.
    """

    def __init__(self, max_steps: int, steps_per_view: int = 30, tail: int = 500,
                 end: float = 0.01, hold: float = 0.3):
        self.total = int(max_steps)
        self.steps_per_view, self.tail = steps_per_view, tail
        self.end, self.hold = end, hold
        self.hold_at = math.log(hold) / math.log(end)  # how far down `hold` is, 0..1
        # The rate falls from `since_at` (0..1, at step `since`) to 1 at `total`.
        self.since, self.since_at = 0, 0.0

    def progress(self, step: int) -> float:
        """How far down the learning rate is at this step: 0 at its start, 1 at its end."""
        span = self.total - self.since
        if span <= 0:
            return 1.0
        along = min(max((step - self.since) / span, 0.0), 1.0)
        return self.since_at + (1.0 - self.since_at) * along

    def factor(self, step: int) -> float:
        """The positions' learning rate at this step, as a share of its start."""
        return self.end ** self.progress(step)

    def extend(self, step: int, views: int):
        """`views` more photos to train on arrived, with `step` steps done."""
        if views <= 0:
            return
        at = min(self.progress(step), self.hold_at)
        self.total = max(self.total + views * self.steps_per_view, step + self.tail)
        self.since, self.since_at = step, at

    @property
    def refine_stop(self) -> int:
        """Gaussians are moved and added until this step: for the first 85% of the run,
        and again for the first 85% of what each lot of photos leaves to go."""
        return self.since + int((self.total - self.since) * 0.85)


class ViewSampler:
    """Which photo to train on next.

    Every photo in turn, in a new random order each time round, as before. A photo that
    has just arrived is also given `visits` steps of its own, on every other step for
    as long as any such are owed: what is new takes shape quickly, and what was there
    is still trained on half the time, so it is not forgotten.

    Of the steps that are not a new photo's, `prefer` of every one go to the photo that
    `choose` names among those trained on. A run names the ones its scene shows worst,
    so a part that came late, or one that has gone wrong since, is worked on more than
    its turn alone would give it. The rest of the steps go round as before: every photo
    still has its turn, at 1 - `prefer` of the pace, and none is left out for being
    shown well.
    """

    def __init__(self, train: list, shuffle, visits: int = 15, prefer: float = 0.0, choose=None):
        self.train = list(train)
        self.shuffle = shuffle  # n -> the numbers 0..n-1 in a random order
        self.visits = visits
        self.prefer = min(max(prefer, 0.0), 0.9)
        self.choose = choose  # the photos trained on -> one of them, or None
        self.owed = 0.0
        self.order: list = []
        self.fresh: deque = deque()  # [photo, steps still owed]
        self.turn = False

    def add(self, photos: list):
        self.train.extend(photos)
        for photo in photos:
            self.fresh.append([photo, self.visits])
        self.order = []  # a new round, with the new photos in it

    def next(self) -> int:
        self.turn = not self.turn
        if self.fresh and self.turn:
            item = self.fresh.popleft()
            item[1] -= 1
            if item[1] > 0:
                self.fresh.append(item)
            return item[0]
        if self.choose is not None and self.prefer > 0.0:
            self.owed += self.prefer
            if self.owed >= 1.0:
                self.owed -= 1.0
                photo = self.choose(self.train)
                if photo is not None:
                    return photo
        if not self.order:
            self.order = [self.train[j] for j in self.shuffle(len(self.train))]
        return self.order.pop()


def moment_of(name: str) -> str:
    """What two photos taken at one moment have in common: left_0012.jpg and
    right_0012.jpg are moment 0012. Any other name is a moment of its own."""
    stem = Path(name).stem
    side, _, number = stem.partition("_")
    return number if side in ("left", "right") and number else stem


def split_views(names: list) -> tuple:
    """Which photos to train on and which to hold out: every eighth moment is held out.

    The two photos a headset takes at one moment with its two cameras (left_0012.jpg and
    right_0012.jpg) count as one moment and stay together. Held out alone, a photo would
    have its twin from 6 cm away in the training set, and the PSNR measured on it would
    say more about that twin than about the scene.
    """
    moments: dict = {}
    for index, name in enumerate(names):
        moments.setdefault(moment_of(name), []).append(index)
    train, held = [], []
    for k, key in enumerate(sorted(moments)):
        (held if k % 8 == 0 else train).extend(moments[key])
    return sorted(train), sorted(held)


class MomentSplit:
    """The same rule for photos that arrive later, one at a time.

    The moments of the scan are counted as split_views counts them, and each new moment
    takes the next number. For photos that arrive in the order they were taken this
    holds out exactly the photos split_views would, given all of them at once. A photo
    that arrives late never changes what was decided for the ones before it.
    """

    def __init__(self, names: list):
        self.held_moments = {key: k % 8 == 0
                             for k, key in enumerate(sorted({moment_of(n) for n in names}))}

    def held(self, name: str) -> bool:
        key = moment_of(name)
        if key not in self.held_moments:
            self.held_moments[key] = len(self.held_moments) % 8 == 0
        return self.held_moments[key]


def transform_scale(transform: np.ndarray) -> float:
    """How many of the scene's units make a metre, for the parser's transform."""
    return float(np.linalg.norm(np.asarray(transform)[0, :3]))


def place_camera(transform: np.ndarray, R: np.ndarray, C: np.ndarray) -> np.ndarray:
    """A camera (rotation camera-to-world and centre, in the capture's world in metres)
    as a 4x4 camera-to-world matrix in the coordinates the scene is trained in.

    gsplat's parser moves, turns and scales a scene by a transform worked out from the
    cameras of the scan (examples/datasets/normalize.py). That transform stays as it is
    for the life of the scene, and a later photo is put through the same one, the way
    the parser's transform_cameras does it: the rotation is left without the scale.
    """
    camera = np.eye(4)
    camera[:3, :3], camera[:3, 3] = R, C
    placed = np.asarray(transform, dtype=np.float64) @ camera
    placed[:3, :3] /= np.linalg.norm(placed[0, :3])
    return placed


def view_need(alpha: np.ndarray, render: np.ndarray, photo: np.ndarray, wrong: float = 0.15) -> np.ndarray:
    """How much each pixel of a new photo needs Gaussians, 0 to 1, from the scene as it
    is now drawn small from the photo's camera.

    1 where nothing is drawn (`alpha` [h, w] is how much of the pixel is covered), and
    also where what is drawn does not look like the photo: `render` [h, w, 3] in 0..1
    against `photo` [h, w, 3] in 0..255, a mean difference of `wrong` or more counting
    as wholly wrong. The second matters as much as the first. From a new room, the room
    already built is in sight through the wall that is not built yet: those pixels are
    covered, and wrong, and the wall is theirs to have.
    """
    off = np.abs(np.asarray(render, np.float32) - np.asarray(photo, np.float32) / 255.0).mean(axis=-1)
    return np.maximum(1.0 - np.asarray(alpha, np.float32), np.minimum(off / wrong, 1.0))


def seed_points(need: np.ndarray, depth: np.ndarray, colours: np.ndarray, K: np.ndarray,
                camtoworld: np.ndarray, near: float, far: float, most: int,
                rng: np.random.Generator, least: float = 0.02, low: float = 0.2,
                told: tuple | None = None, beyond: float | None = None):
    """Starting points for new Gaussians for a new photo, put where it needs them.

    `need` [h, w] is view_need's answer, `depth` [h, w] the distance at which the scene
    as it is now is drawn in each pixel, `colours` [h, w, 3] (0..255) the photo, all at
    one small size, and `K` the camera's intrinsics for that size.

    How many: `most` for a photo that needs them everywhere, in proportion to the mean
    need for less, but not under `low` of `most`, since a photo is only taken from
    somewhere new and every such view is owed something; none at all when the need is
    under `least` (the edges of things always need a little).

    Where: on rays through pixels picked in proportion to their need, in the photo's
    colour there. How far along the ray, best first: as far as the nearest pixel is
    whose distance is known (`told`: pixel columns, rows and distances, from the
    headset's depth sensor where it reaches and from its two cameras past that,
    pair_depths), a bare wall out of the sensor's reach taking the distance of the edge
    nearest it; where something close to right is drawn already, about as far as that
    is; and failing both anywhere from `near` to `far`, as a scan's first points are.
    Only the last is a guess, and a guess that is wrong stays in the air where it was
    put for as long as no other photo looks through it.

    A bare door beside the far end of a corridor has measured points on both sides of
    it, and is as far off as the near ones. So where the nearest measured point is
    farther than `beyond`, and a point nearer than `beyond` is less than twice as far
    from the pixel in the photo, the pixel takes the distance of that one: between a
    far thing and a near one, a pixel that says nothing of itself is taken for the
    near one, as it was when far things were not measured at all.

    Returns positions [n, 3], colours [n, 3] in 0..1, and a size for each: a third of
    the distance between neighbouring points, as seen from the camera, at its depth.
    """
    need = np.asarray(need, np.float64)
    height, width = need.shape
    share = float(need.mean())
    empty = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0,), np.float32))
    if share < least or most <= 0:
        return empty
    count = int(round(most * max(share, low)))
    if count <= 0:
        return empty
    pick = rng.choice(height * width, size=count, replace=True, p=(need / need.sum()).ravel())
    rows, columns = pick // width, pick % width
    u = columns + rng.uniform(0.0, 1.0, count)
    v = rows + rng.uniform(0.0, 1.0, count)
    drawn = np.asarray(depth, np.float64)[rows, columns]
    there = (need[rows, columns] < 0.5) & (drawn > near * 0.5) & (drawn < far * 4.0)
    distance = np.where(there, drawn * rng.uniform(0.9, 1.1, count), rng.uniform(near, far, count))
    if told is not None and len(told[0]) >= 8:
        told_u, told_v, told_far = (np.asarray(part, np.float64) for part in told)
        off = (u[:, None] - told_u[None, :]) ** 2 + (v[:, None] - told_v[None, :]) ** 2
        nearest = off.argmin(axis=1)
        if beyond is not None and (told_far <= beyond).any():
            close_by = np.where(told_far[None, :] <= beyond, off, np.inf)
            other = close_by.argmin(axis=1)
            pick = np.arange(count)
            swap = (told_far[nearest] > beyond) & (close_by[pick, other] < 4.0 * off[pick, nearest])
            nearest = np.where(swap, other, nearest)
        distance = told_far[nearest] * rng.uniform(0.92, 1.08, count)
    in_camera = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(count)], axis=1)
    in_camera *= distance[:, None]
    positions = in_camera @ camtoworld[:3, :3].T + camtoworld[:3, 3]
    apart = math.sqrt(height * width * max(share, low) / count)  # pixels between neighbours
    sizes = distance * apart / K[0, 0] / 3.0
    return (positions.astype(np.float32),
            (np.asarray(colours)[rows, columns, :3] / 255.0).astype(np.float32),
            sizes.astype(np.float32))


def pair_depths(u: np.ndarray, v: np.ndarray, image: np.ndarray, K: np.ndarray,
                camtoworld: np.ndarray, other: np.ndarray, other_K: np.ndarray,
                other_camtoworld: np.ndarray, near: float, far: float,
                reach: int = 4, texture: float = 3.0, past: int = 3) -> np.ndarray:
    """How far away the things at pixels (`u`, `v`) of a photo are, from the photo the
    headset's other camera took at the same moment: nan where that cannot be told.

    The two cameras are 6 cm apart, so a thing shows a little to one side in the other
    photo, the more the nearer it is, and not at all when it is far off. Each distance
    from `near` outwards without end, in steps of a pixel of that shift, is tried: the
    pixel is put at that distance, looked up in the other photo, and the patches round
    the two compared, each less its own mean, as the two cameras do not expose alike.
    The distance that fits best is the answer if the patch has something to tell by
    (`texture`, in grey levels of 255: a bare wall has not), fits well, and fits
    clearly better than any other distance.

    A thing that does not shift is far off, and that is something known of it, unlike
    a bare wall, of which nothing is. But how far cannot be told from a shift of a
    pixel or less (a pixel is 45 m; half of one is 90 m, or the cameras' calibration
    being that much out), so whatever is found farther than `far` is said to be `far`
    away: put there, it at least stays behind everything nearer and moves as little as
    it should when the head does. The search goes `past` steps beyond no shift at all,
    for the calibration's sake; a best fit at its very end is no answer.

    `image` and `other` are [h, w, 3] in 0..255, the `K`s their intrinsics, the
    `camtoworld`s 4x4 in any one set of coordinates (only the one relative to the other
    matters). Distances are along the camera's axis, in those coordinates' units.
    """
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    count = len(u)
    answer = np.full(count, np.nan)
    if count == 0:
        return answer
    grey = np.asarray(image, np.float32).mean(axis=-1)
    grey_other = np.asarray(other, np.float32).mean(axis=-1)
    height, width = grey.shape
    other_height, other_width = grey_other.shape
    offsets = np.arange(-reach, reach + 1, 2)
    dx, dy = [a.ravel() for a in np.meshgrid(offsets, offsets)]
    columns, rows = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    inside = (columns >= reach) & (columns < width - reach) & (rows >= reach) & (rows < height - reach)
    patch = grey[np.clip(rows[:, None] + dy, 0, height - 1), np.clip(columns[:, None] + dx, 0, width - 1)]
    patch = patch - patch.mean(axis=1, keepdims=True)
    contrast = np.abs(patch).mean(axis=1)

    # From this camera to the other, and the shift of a pixel for each distance tried:
    # one over the distance goes up from nothing (and `past` steps under it) by what
    # shifts a pixel one pixel further.
    across = np.linalg.inv(other_camtoworld) @ camtoworld
    apart = float(np.linalg.norm(across[:3, 3]))
    if apart <= 0.0 or near <= 0.0:
        return answer
    step = 1.0 / (K[0, 0] * apart)
    shifts = int(1.0 / near / step) + 2 + past
    if shifts < past + 3:
        return answer
    inverse = (np.arange(shifts) - past) * step
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(count)], axis=1)
    turned = rays @ across[:3, :3].T
    costs = np.full((shifts, count), np.inf, np.float32)
    for k, one in enumerate(inverse):
        # The point at distance 1 / `one`, times `one`: no shift at all has no point,
        # but it has a place in the other photo all the same.
        there = turned + across[:3, 3] * one
        depth = np.maximum(there[:, 2], 1e-6)
        c = np.rint(other_K[0, 0] * there[:, 0] / depth + other_K[0, 2]).astype(np.int64)
        r = np.rint(other_K[1, 1] * there[:, 1] / depth + other_K[1, 2]).astype(np.int64)
        seen = (there[:, 2] > 0) & (c >= reach) & (c < other_width - reach) & (r >= reach) & (r < other_height - reach)
        if not seen.any():
            continue
        twin = grey_other[r[seen, None] + dy, c[seen, None] + dx]
        twin = twin - twin.mean(axis=1, keepdims=True)
        costs[k, seen] = np.abs(twin - patch[seen]).mean(axis=1)

    best = costs.argmin(axis=0)
    fit = costs[best, np.arange(count)]
    # The best of the distances not next to the best one: it has to be clearly worse.
    steps = np.arange(shifts)[:, None]
    rest = np.where(np.abs(steps - best[None, :]) <= 2, np.inf, costs).min(axis=0)
    sure = (inside & np.isfinite(fit) & (contrast >= texture) & (fit < 0.5 * contrast)
            & (fit < 0.8 * rest) & (best > 0) & (best < shifts - 1))
    # Between the steps, where a parabola through the best and its neighbours is lowest.
    k = np.clip(best, 1, shifts - 2)
    before, after = costs[k - 1, np.arange(count)], costs[k + 1, np.arange(count)]
    with np.errstate(invalid="ignore", divide="ignore"):
        bend = before - 2.0 * fit + after
        nudge = np.where(np.isfinite(bend) & (bend > 1e-6), 0.5 * (before - after) / bend, 0.0)
    nudge = np.clip(np.nan_to_num(nudge), -0.5, 0.5)
    found = inverse[k] + nudge * step
    answer[sure] = 1.0 / np.maximum(found[sure], 1.0 / far)
    return answer


def borne_out(u: np.ndarray, v: np.ndarray, far: np.ndarray, beyond: float, within: float,
              least: int = 3) -> np.ndarray:
    """Which of the distances measured at points (`u`, `v`) of a photo (pair_depths, nan
    where there is none) to believe: true for those, false for the rest.

    A thing that does not shift between the two cameras is far off, and so, to
    pair_depths, is a step of a staircase matched to the step above it, or a glint on
    a bare floor. Put 30 m off, it is seen through the wall from the room behind, and
    the bare floor round it goes with it. Such a match stands alone, and a far thing
    that is really there is wider than one point. So a point said to be farther than
    `beyond` is believed only if `least` others within `within` pixels of it are said
    to be too. A point nearer than `beyond` is believed as it is, as it always was.
    """
    u, v, far = (np.asarray(part, np.float64) for part in (u, v, far))
    known = np.isfinite(far)
    distant = known & (far > beyond)
    if not distant.any():
        return known
    at = np.flatnonzero(distant)
    beside = (((u[at, None] - u[None, at]) ** 2 + (v[at, None] - v[None, at]) ** 2) <= within ** 2).sum(axis=1) - 1
    doubted = np.zeros(len(far), bool)
    doubted[at[beside < least]] = True
    return known & ~doubted


def unsensed(u: np.ndarray, v: np.ndarray, sensed_u: np.ndarray, sensed_v: np.ndarray,
             within: float) -> np.ndarray:
    """Which points (`u`, `v`) of a photo the depth sensor says nothing about: true for
    those with none of its points (`sensed_u`, `sensed_v`) within `within` pixels.

    The headset's depth sensor measures what is within a few metres, bare walls
    included, and its distances come with the photo. The two cameras are left to
    measure only the rest of the photo: what is too far for the sensor, which is what
    they alone can say anything of, and it is a sixth of a run's time not to measure
    twice what the sensor has measured already.
    """
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    sensed_u, sensed_v = np.asarray(sensed_u, np.float64), np.asarray(sensed_v, np.float64)
    if not len(sensed_u):
        return np.ones(len(u), bool)
    near = ((u[:, None] - sensed_u[None, :]) ** 2 + (v[:, None] - sensed_v[None, :]) ** 2).min(axis=1)
    return near > within ** 2


def photo_share(cap: int, photos: int, times: float = 2.0, most: float = math.inf) -> float:
    """How many Gaussians a photo added later is owed, when the run is full grown: as
    many as each photo of the scan has (`cap` Gaussians over `photos` to train on),
    `times` over, and not more than `most`: a scan of ten seconds from one spot has
    thousands of Gaussians a photo, and that is not a density to carry through a house. More than the same, because the scan photographs twice a second
    whatever is in front of it, and a photo is added only from a view that has too few
    near it: each added photo stands for more of the place than a scan's does."""
    return min(times * cap / max(photos, 1), most)


def seeds_now(share: float, count: int, cap: int) -> int:
    """Of a photo's share, how many to start at once. The run adds Gaussians to those
    it has until there are `cap` of them, every part of the scene growing alike, so a
    new part started at full strength while the rest is still a fraction of its size
    would end up that much denser. It starts as far along as the rest is."""
    return int(round(share * min(1.0, count / max(cap, 1))))


def rows_left(alive: np.ndarray) -> np.ndarray | None:
    """With some Gaussians taken out of the scene (those not `alive`), the row each of
    the ones left had before, row for row: None when none is taken out, or when none
    would be left.

    Those left fill the first rows. One that is among the first rows already stays in
    its own, and the gaps there are filled, in order, with the ones left further
    down. Frames go to viewers as differences, row for row, so a viewer has only to
    be told the rows that changed hands and that the scene is shorter.
    """
    alive = np.asarray(alive, bool)
    count = int(alive.sum())
    if count == len(alive) or count == 0:
        return None
    rows = np.arange(count)
    rows[~alive[:count]] = np.flatnonzero(alive[count:]) + count
    return rows


class Shortlist:
    """Which Gaussians a viewer is sent, when it cannot draw all a scene has.

    For trying what a number of Gaussians looks like in a headset: it is sent the `most`
    that matter most (the caller says how much each one matters) and the rest stay with
    the training. It is not used unless asked for: a scene cut down this way draws
    faster and looks worse, down to separate Gaussians.

    Frames go out as differences, row for row, so each Gaussian sent keeps a row of
    its own there (a slot) from one frame to the next. It keeps the slot until it
    matters less than `HOLD` of the least that would be let in; then the slot goes to
    the one that matters most of those left out. Without that margin the ones near
    the line would change places at every frame. A row of the scene that is given to
    another Gaussian (one moved by the strategy, or put in a faint one's place) is
    still that row: the slot shows what is in it now, and is given up by the same rule.
    """

    HOLD = 0.5

    def __init__(self):
        self.slots: np.ndarray | None = None  # the scene's row in each slot (-1: none yet)

    def clear(self):
        """All of the scene fits: nothing is kept track of."""
        self.slots = None

    def moved(self, rows: np.ndarray, before: int):
        """Gaussians were taken out of a scene of `before`: `rows` is the row each one
        left had (rows_left). The slots follow theirs, and those of the ones gone are free."""
        if self.slots is None:
            return
        now = np.full(before, -1, np.int64)
        now[np.asarray(rows, np.int64)] = np.arange(len(rows))
        held = self.slots >= 0
        self.slots[held] = now[self.slots[held]]

    def pick(self, matters: np.ndarray, most: int) -> np.ndarray | None:
        """The scene's row for each of the `most` slots, given how much each Gaussian
        matters (0: not drawn at all); None when all of them fit."""
        matters = np.asarray(matters)
        count = len(matters)
        if most <= 0 or count <= most:
            self.slots = None
            return None
        if self.slots is None or len(self.slots) != most:
            # The first time: exactly the ones that matter most. One among the first
            # rows stays in the row it has, as a viewer that was sent all of them up to
            # now has it there, and the gaps are filled with the rest in order.
            top = np.argpartition(matters, count - most)[count - most:]
            slots = np.full(most, -1, np.int64)
            own = top[top < most]
            slots[own] = own
            slots[slots < 0] = np.sort(top[top >= most])
            self.slots = slots
            return slots.copy()
        slots = self.slots
        least = np.partition(matters, count - most)[count - most]
        keep = (slots >= 0) & (slots < count)
        keep[keep] = matters[slots[keep]] >= least * self.HOLD
        free = np.flatnonzero(~keep)
        if len(free):
            left = matters.astype(np.float64)
            left[slots[keep]] = -1.0
            slots[free] = np.sort(np.argpartition(left, count - len(free))[count - len(free):])
        return slots.copy()
