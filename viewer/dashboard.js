// Darkroom Backend's own page: what the headset is doing, the scene as it trains, and the
// training's figures. Everything but the scene's frames comes in one answer a second
// (GET /dash/state); the frames come as they do to a headset, but a second apart at the
// most and without the training waiting for them (/api/stream?watch=1).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PackedSplats, SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// Said with every request of this page's, so that what it asks is not taken for the headset's doing.
const PAGE = { "X-Darkroom-Page": "1" };

// ------------------------------------------------------------------ words

const WORDS = {
  en: {
    backend: "Backend", headset: "Headset", training: "Training", card: "Graphics card",
    photos: "Newest photos", photosNone: "No photos yet.", left: "left", right: "right",
    log: "The headset's log", logNone: "Nothing yet. The app sends its log as it runs.",
    viewFree: "Free", viewTop: "From above", viewHead: "Headset's view",
    layerSplats: "Gaussians", layerCameras: "Photos", layerPath: "Path", layerGrid: "Floor",
    emptyTitle: "No scene yet", emptyNote: "A scan shows here as soon as it starts to train.",
    keys: "drag: turn · right-drag: move · wheel: zoom",
    step: "Step", gaussians: "Gaussians", speed: "Speed", heldOut: "Held-out photos",
    scan: "Scan", result: "Result", table: "Table", stepsPerSecond: "steps/s",
    doing: {
      away: "Not connected", scanning: "Scanning", paused: "Scan paused", handed: "Scan handed over",
      walking: "Walking on, adding photos", watching: "Looking at the scene", idle: "Connected, idle",
    },
    note: {
      awayNever: "Nothing has come from a headset yet.", away: "Last heard from {0}.",
      scanning: "{0} photos sent so far.", paused: "{0} photos sent, none for {1}.",
      building: "The computer is working out the camera poses.", uploading: "The scan is being copied to the GPU machine.",
      starting: "Training is starting.", walking: "{0} photos added while the scene trains.",
      watchingTraining: "The scene is training as it is looked at.", watchingDone: "The scene has finished training.",
      watchingLoading: "The scan is being loaded.", idle: "The app is open and asks how things are.",
    },
    state: { idle: "Waiting for a scan", loading: "Loading the scan", training: "Training", done: "Finished",
      stopped: "Stopped", error: "Failed", offline: "Training server not reached" },
    scanState: { idle: "none", receiving: "photos coming in", building: "working out poses", uploading: "copying",
      starting: "starting", training: "training", error: "failed" },
    fact: {
      seen: "Last heard from", sentPhotos: "Photos sent", sentDepth: "Depth captures sent", sentPath: "Pieces of the path sent",
      streams: "Frame streams open", scanId: "Name", scanState: "State", scanPhotos: "Photos kept", added: "Added while training",
      waiting: "Waiting for their pose", dropped: "Dropped", withDepth: "With the sensor's distances",
      pointsFrom: "First points from", message: "What went wrong", closed: "Takes no more photos",
      final: "Held-out photos, as given", fitted: "Each first lined up", poseOnly: "Pose lined up only",
      lightOnly: "Brightness matched only", views: "Held-out photos", trainedOn: "Trained on", elapsed: "Time",
    },
    chartPsnr: "Held-out photos", chartCount: "Gaussians", seriesScan: "the scan's", seriesAdded: "added since",
    noData: "Nothing measured yet.", atStep: "step {0}",
    caption: "{0} · {1} Gaussians drawn · step {2}", frameAge: "frame {0}",
    now: "just now", seconds: "{0} s ago", minutes: "{0} min ago", hours: "{0} h ago",
    forSeconds: "{0} s", forMinutes: "{0} min", photosWord: "photos", never: "never", yes: "yes",
  },
  zh: {
    backend: "后端", headset: "头显", training: "训练", card: "显卡",
    photos: "最新照片", photosNone: "还没有照片。", left: "左", right: "右",
    log: "头显日志", logNone: "暂时没有。app 运行时会把自己的日志发过来。",
    viewFree: "自由视角", viewTop: "俯视", viewHead: "头显视角",
    layerSplats: "高斯", layerCameras: "照片位置", layerPath: "轨迹", layerGrid: "地面",
    emptyTitle: "还没有场景", emptyNote: "扫描一开始训练,就会显示在这里。",
    keys: "拖动:旋转 · 右键拖动:平移 · 滚轮:缩放",
    step: "步数", gaussians: "高斯数量", speed: "速度", heldOut: "留出照片",
    scan: "扫描", result: "结果", table: "表格", stepsPerSecond: "步/秒",
    doing: {
      away: "未连接", scanning: "正在扫描", paused: "扫描暂停中", handed: "扫描已交给电脑",
      walking: "边走边补拍", watching: "正在看场景", idle: "已连接,空闲",
    },
    note: {
      awayNever: "还没有收到过头显发来的任何东西。", away: "上次收到是{0}。",
      scanning: "已发来 {0} 张照片。", paused: "已发来 {0} 张照片,{1}没有新的了。",
      building: "电脑正在计算相机位姿。", uploading: "扫描正在复制到 GPU 机器。",
      starting: "训练正在启动。", walking: "训练期间已补拍 {0} 张。",
      watchingTraining: "场景一边训练,头显一边在看。", watchingDone: "场景已经训练完。",
      watchingLoading: "正在载入扫描。", idle: "app 开着,在询问状态。",
    },
    state: { idle: "等待扫描", loading: "正在载入扫描", training: "训练中", done: "已完成",
      stopped: "已停止", error: "失败", offline: "连不上训练服务器" },
    scanState: { idle: "无", receiving: "正在接收照片", building: "计算位姿", uploading: "复制中",
      starting: "启动中", training: "训练中", error: "失败" },
    fact: {
      seen: "上次收到", sentPhotos: "发来的照片", sentDepth: "发来的深度", sentPath: "发来的轨迹片段",
      streams: "打开的画面流", scanId: "名称", scanState: "状态", scanPhotos: "保存的照片", added: "训练期间补拍",
      waiting: "等待位姿", dropped: "丢弃", withDepth: "带传感器距离",
      pointsFrom: "初始点来自", message: "出错原因", closed: "不再接收照片",
      final: "留出照片(按给定位姿)", fitted: "每张先对齐再量", poseOnly: "只对齐位姿",
      lightOnly: "只配亮度", views: "留出照片数", trainedOn: "参加训练", elapsed: "用时",
    },
    chartPsnr: "留出照片", chartCount: "高斯数量", seriesScan: "扫描时拍的", seriesAdded: "之后补拍的",
    noData: "还没有量到数据。", atStep: "第 {0} 步",
    caption: "{0} · 画出 {1} 个高斯 · 第 {2} 步", frameAge: "画面 {0}",
    now: "刚刚", seconds: "{0} 秒前", minutes: "{0} 分钟前", hours: "{0} 小时前",
    forSeconds: "{0} 秒", forMinutes: "{0} 分钟", photosWord: "张", never: "从未", yes: "是",
  },
};

let lang = localStorage.getItem("darkroom.lang") || ((navigator.language || "").startsWith("zh") ? "zh" : "en");

function word(key, ...values) {
  let found = WORDS[lang];
  for (const part of key.split(".")) found = found?.[part];
  if (typeof found !== "string") return key;
  return found.replace(/\{(\d)\}/g, (_, index) => values[Number(index)] ?? "");
}

const number = (value) => Math.round(value).toLocaleString(lang === "zh" ? "zh-CN" : "en-US");

function ago(seconds) {
  if (seconds == null) return word("never");
  if (seconds < 3) return word("now");
  if (seconds < 90) return word("seconds", Math.round(seconds));
  if (seconds < 5400) return word("minutes", Math.round(seconds / 60));
  return word("hours", Math.round(seconds / 3600));
}

const span = (seconds) => (seconds < 90 ? word("forSeconds", Math.round(seconds)) : word("forMinutes", Math.round(seconds / 60)));

function paintWords() {
  document.documentElement.lang = lang;
  $("lang").textContent = lang === "zh" ? "English" : "中文";
  for (const element of document.querySelectorAll("[data-t]")) element.textContent = word(element.dataset.t);
}

// ------------------------------------------------------------------ the scene

const stage = $("stage");
const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false });
// The same graphics card is training the scene: this page draws at a modest size, and
// only when there is something new to show (see the drawing loop below).
renderer.setPixelRatio(1);
renderer.setClearColor(0x060606, 1);
stage.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.02, 300);
camera.position.set(0, 1.6, 3);
const spark = new SparkRenderer({ renderer, maxStdDev: Math.sqrt(5) });
scene.add(spark);

// fit: from the training's own coordinates into the room (three.js axes: y up, metres).
const fit = new THREE.Group();
const content = new THREE.Group();
scene.add(fit);
fit.add(content);
// One mesh for the session; each frame overwrites its packed array in place (the server
// sends Spark's own 16-byte layout).
const packed = new PackedSplats({ packedArray: new Uint32Array(2048 * 64 * 4), numSplats: 0 });
const mesh = new SplatMesh({ packedSplats: packed });
mesh.visible = false;
content.add(mesh);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 1.0, 0);

// Where the photos were taken, the way through them, the floor, and the headset itself.
const INK = { accent: 0x7cf3c6, dim: 0x5c5c5c, line: 0x2a2a2a, path: 0x338ced };
// Drawn over the Gaussians, but not right in front of the eye: a marker half a metre
// away or nearer would fill the picture.
function marking(color) {
  const material = new THREE.LineBasicMaterial({ color });
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace("#include <dithering_fragment>",
      "if (1.0 / gl_FragCoord.w < 0.5) discard;\n#include <dithering_fragment>");
  };
  return material;
}
const frusta = new THREE.LineSegments(new THREE.BufferGeometry(), marking(INK.accent));
const way = new THREE.Line(new THREE.BufferGeometry(), marking(INK.path));
frusta.frustumCulled = way.frustumCulled = false;
const floor = new THREE.GridHelper(40, 40, INK.dim, INK.line);
floor.material.transparent = true;
floor.material.opacity = 0.6;
scene.add(frusta, way, floor);

function headShape() {
  const group = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.19, 0.1, 0.09),
    new THREE.MeshBasicMaterial({ color: INK.accent, wireframe: true, depthTest: false }));
  const d = 0.45, w = d * Math.tan(THREE.MathUtils.degToRad(48)), h = d * Math.tan(THREE.MathUtils.degToRad(40));
  const corners = [[-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d]];
  const points = [];
  corners.forEach((corner, i) => {
    points.push(0, 0, 0, ...corner, ...corner, ...corners[(i + 1) % 4]);
  });
  const look = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position",
    new THREE.Float32BufferAttribute(points, 3)),
  new THREE.LineBasicMaterial({ color: INK.accent, transparent: true, opacity: 0.8, depthTest: false }));
  body.renderOrder = look.renderOrder = 12;
  group.add(body, look);
  group.visible = false;
  return group;
}
const head = headShape();
scene.add(head);

const view = { name: "free", info: null, key: "", said: "", metres: false, floor: 0, placed: false };
// When the scene is drawn. Something new to show (a frame, the photos' places, a layer
// switched) is drawn at once and twice more shortly after, the Gaussians being sorted
// again a moment after a change. While the view is turned by hand it is drawn thirty
// times a second; while the headset moves, five (fifteen when the view is the
// headset's own); and with nothing happening once in two seconds.
let owed = 3, turningUntil = 0, drawnAt = 0;
const touch = (draws = 3) => { owed = Math.max(owed, draws); };
controls.addEventListener("change", () => { turningUntil = performance.now() + 500; });

new ResizeObserver(() => {
  const width = stage.clientWidth, height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  touch();
}).observe(stage);

// The capture world has y down and z forward; three.js has y up and z towards the viewer.
const CAPTURE_TO_THREE = new THREE.Matrix4().makeScale(1, -1, -1);

function centre() {
  scene.updateMatrixWorld(true);
  const info = view.info;
  return info?.center ? content.localToWorld(new THREE.Vector3(...info.center)) : new THREE.Vector3(0, 1, 0);
}

const radius = () => (view.info?.radius ? view.info.radius * fit.scale.x : 3);

// Puts the scene where its scan was made, and the camera where it was scanned from.
function place(info) {
  if (!info || !info.radius) return;
  // Told again every second: nothing is done, or drawn, unless it has changed.
  const said = JSON.stringify([info.name, info.to_world, info.center, info.radius, info.floor, info.anchored]);
  if (said === view.said) return;
  view.said = said;
  const key = `${info.name}|${!!info.to_world}`;
  view.info = info;
  if (info.to_world) {
    new THREE.Matrix4().set(...info.to_world.flat()).premultiply(CAPTURE_TO_THREE)
      .decompose(fit.position, fit.quaternion, fit.scale);
    if (!info.anchored) fit.position.y += info.floor || 0; // put the scanned floor at y = 0
    content.position.set(0, 0, 0);
    view.metres = true;
  } else {
    // A scene with no scan behind it has no size or floor of its own: it is shown two metres across.
    const up = new THREE.Vector3(...(info.up || [0, 0, 1])).normalize();
    fit.position.set(0, 1, 0);
    fit.quaternion.setFromUnitVectors(up, new THREE.Vector3(0, 1, 0));
    fit.scale.setScalar(1 / info.radius);
    content.position.set(...info.center).multiplyScalar(-1);
    view.metres = false;
  }
  const middle = centre();
  floor.position.set(Math.round(middle.x), view.floor, Math.round(middle.z));
  if (key !== view.key) {
    view.key = key;
    setView("free", true);
  }
  touch();
}

function setView(name, fresh = false) {
  view.name = name;
  for (const button of $("views").children) button.setAttribute("aria-pressed", String(button.dataset.view === name));
  controls.enabled = name !== "head";
  const middle = centre(), r = radius();
  camera.near = 0.02;
  camera.fov = 60;
  if (name === "top") {
    // From high above, with everything over two metres cut away, so that a room is seen
    // into through its ceiling.
    const height = Math.max(6, 2.4 * r);
    camera.position.set(middle.x, view.floor + height, middle.z + 0.01);
    controls.target.set(middle.x, view.floor, middle.z);
    camera.near = Math.max(0.05, height - 2.0);
    camera.fov = 50;
  } else if (name === "free" && (fresh || view.placed === false)) {
    const from = view.info?.view ? content.localToWorld(new THREE.Vector3(...view.info.view)) : null;
    if (from && view.metres) {
      // From where the scan was made, towards the middle of the scene, and not steeply
      // up or down: a scan made on the spot has its middle right under it.
      camera.position.copy(from);
      const flat = Math.hypot(middle.x - from.x, middle.z - from.z);
      if (flat < 0.3) controls.target.set(from.x, from.y - 0.2, from.z - 1.5);
      else controls.target.set(middle.x, from.y + THREE.MathUtils.clamp(middle.y - from.y, -0.6 * flat, 0.6 * flat), middle.z);
    } else {
      camera.position.set(middle.x + r, middle.y + 0.6 * r, middle.z + r);
      controls.target.copy(middle);
    }
    view.placed = true;
  } else if (name === "head") {
    camera.fov = 78;
  }
  camera.updateProjectionMatrix();
  $("stage").querySelector(".keys").hidden = name === "head";
  touch();
}

for (const button of $("views").children) button.addEventListener("click", () => setView(button.dataset.view, true));
// The headset's view is there to pick once the head's poses have come.
$("views").querySelector('[data-view="head"]').disabled = true;
const LAYERS = { splats: mesh, cameras: frusta, path: way, grid: floor };
const hidden = new Set();
for (const button of $("layers").children) {
  button.addEventListener("click", () => {
    const layer = button.dataset.layer;
    if (hidden.has(layer)) hidden.delete(layer); else hidden.add(layer);
    button.setAttribute("aria-pressed", String(!hidden.has(layer)));
    showLayers();
  });
}

function showLayers() {
  mesh.visible = shown.count > 0 && !hidden.has("splats");
  frusta.visible = !hidden.has("cameras");
  way.visible = !hidden.has("path");
  floor.visible = !hidden.has("grid");
  touch();
}

// ------------------------------------------------------------------ the scene's frames

const shown = { count: 0, step: 0, run: 0, at: 0 };

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// A frame is the change since the one before: 16 byte-columns of `count` values each,
// added (mod 256) onto the rows already held. Rows past the previous count start at zero.
async function showFrame(payload, meta) {
  const count = meta.gaussians;
  const planes = await inflate(payload);
  if (planes.byteLength !== count * 16) throw new Error("frame size mismatch");
  const array = packed.ensureSplats(count);
  const rows = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  if (meta.reset) shown.count = 0;
  if (count > shown.count) rows.fill(0, shown.count * 16, count * 16);
  for (let column = 0; column < 16; column++) {
    const plane = planes.subarray(column * count, (column + 1) * count);
    for (let i = 0, at = column; i < count; i++, at += 16) rows[at] += plane[i];
  }
  Object.assign(shown, { count, step: meta.step, run: meta.run, at: performance.now() });
  packed.numSplats = count;
  packed.needsUpdate = true;
  mesh.updateVersion();
  showLayers();
}

// Reads exact byte counts from a fetch body. Returns null at a clean end of stream.
function byteReader(stream) {
  const reader = stream.getReader();
  let chunks = [], available = 0;
  return async function read(length) {
    while (available < length) {
      const { done, value } = await reader.read();
      if (done) {
        if (available === 0) return null;
        throw new Error("stream cut short");
      }
      chunks.push(value);
      available += value.byteLength;
    }
    const out = new Uint8Array(length);
    let offset = 0;
    while (offset < length) {
      const first = chunks[0];
      const take = Math.min(first.byteLength, length - offset);
      out.set(first.subarray(0, take), offset);
      offset += take;
      if (take === first.byteLength) chunks.shift();
      else chunks[0] = first.subarray(take);
    }
    available -= length;
    return out;
  };
}

// One message: "LSPL", a u32 header length, a JSON header, then `bytes` of payload.
const decoder = new TextDecoder();
async function readMessage(read) {
  const prefix = await read(8);
  if (!prefix) return null;
  if (decoder.decode(prefix.subarray(0, 4)) !== "LSPL") throw new Error("bad frame");
  const meta = JSON.parse(decoder.decode(await read(new DataView(prefix.buffer).getUint32(4, true))));
  return { meta, payload: meta.bytes ? await read(meta.bytes) : null };
}

async function followFrames() {
  const id = `page-${Math.random().toString(36).slice(2, 10)}`;
  for (;;) {
    try {
      const response = await fetch(`/api/stream?id=${id}&watch=1`, { headers: PAGE });
      if (response.status === 401) return location.reload();
      if (!response.ok) throw new Error(`stream ${response.status}`);
      const read = byteReader(response.body);
      for (;;) {
        const message = await readMessage(read);
        if (!message) throw new Error("stream closed");
        if (!message.payload) continue;
        await showFrame(message.payload, message.meta);
        // Tell the server this frame is on screen; it keeps only a few in flight.
        fetch(`/api/ack?id=${id}&run=${message.meta.run}&seq=${message.meta.seq}`, { method: "POST", headers: PAGE })
          .catch(() => {});
      }
    } catch (error) {
      await sleep(1500);
    }
  }
}

// ------------------------------------------------------------------ photos and the head

const cameras = { id: "", count: -1, asked: 0, aspect: 1, busy: false };

// A small pyramid for each photo, open towards what it looks at, and a line through them.
async function loadCameras(photos) {
  if (!photos.id || cameras.busy) return;
  if (photos.id === cameras.id && (photos.count === cameras.count || performance.now() - cameras.asked < 3000)) return;
  cameras.busy = true;
  cameras.asked = performance.now();
  try {
    const found = await (await fetch(`/scan/photos?id=${encodeURIComponent(photos.id)}`, { headers: PAGE })).json();
    const list = found.photos || [];
    const d = 0.09, h = d * Math.tan(THREE.MathUtils.degToRad((found.fov || 70) / 2)), w = h * cameras.aspect;
    const corners = [[-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d]].map((c) => new THREE.Vector3(...c));
    const lines = [], path = [];
    const at = new THREE.Vector3(), turn = new THREE.Quaternion(), a = new THREE.Vector3(), b = new THREE.Vector3();
    for (const photo of list) {
      at.fromArray(photo.p);
      turn.fromArray(photo.q);
      path.push(at.x, at.y, at.z);
      for (let i = 0; i < 4; i++) {
        a.copy(corners[i]).applyQuaternion(turn).add(at);
        b.copy(corners[(i + 1) % 4]).applyQuaternion(turn).add(at);
        lines.push(at.x, at.y, at.z, a.x, a.y, a.z, a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
    frusta.geometry.dispose();
    frusta.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(lines, 3));
    way.geometry.dispose();
    way.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(path, 3));
    Object.assign(cameras, { id: photos.id, count: photos.count });
    touch();
  } catch (error) {
    // no photos for this scene on this computer
  } finally {
    cameras.busy = false;
  }
}

// The head's poses [t_ms, px, py, pz, qx, qy, qz, qw] as they came, played a little
// behind so that there are always two to go between.
const trail = [];
const HEAD_BEHIND_MS = 1300;
let clock = null; // the headset's milliseconds less this page's
const headAt = new THREE.Vector3(), headTurn = new THREE.Quaternion(), headTo = new THREE.Quaternion();

function takePoses(rows) {
  if (!rows.length) return;
  if (trail.length && rows[0][0] < trail[trail.length - 1][0] - 5000) {
    trail.length = 0; // the headset's clock has started again
    clock = null;
  }
  for (const row of rows) if (!trail.length || row[0] > trail[trail.length - 1][0]) trail.push(row);
  if (trail.length > 2400) trail.splice(0, trail.length - 2400);
  $("views").querySelector('[data-view="head"]').disabled = false;
  const lead = trail[trail.length - 1][0] - performance.now();
  if (clock === null || lead > clock) clock = lead;
}

// Moves the headset's shape to where the head is now. True while it is moving.
function moveHead(now) {
  if (!trail.length || clock === null) {
    head.visible = false;
    return false;
  }
  const at = now + clock - HEAD_BEHIND_MS, last = trail[trail.length - 1];
  let i = trail.length - 1;
  while (i > 0 && trail[i][0] > at) i -= 1;
  const a = trail[i], b = trail[Math.min(i + 1, trail.length - 1)];
  const k = b[0] > a[0] ? Math.min(1, Math.max(0, (at - a[0]) / (b[0] - a[0]))) : 0;
  headAt.set(a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k, a[3] + (b[3] - a[3]) * k);
  headTurn.set(a[4], a[5], a[6], a[7]).slerp(headTo.set(b[4], b[5], b[6], b[7]), k);
  const stale = at - last[0] > 4000;
  const moved = head.position.distanceToSquared(headAt) > 1e-8 || head.quaternion.angleTo(headTurn) > 1e-4;
  head.position.copy(headAt);
  head.quaternion.copy(headTurn);
  head.visible = view.name !== "head";
  for (const part of head.children) part.material.color.setHex(stale ? INK.dim : INK.accent);
  if (view.name === "head") {
    camera.position.copy(headAt);
    camera.quaternion.copy(headTurn);
  }
  return moved && !stale;
}

renderer.setAnimationLoop(() => {
  const now = performance.now(), since = now - drawnAt;
  const moving = moveHead(now);
  const every = now < turningUntil ? 33 : owed > 0 ? 160 : moving ? (view.name === "head" ? 66 : 200) : 2000;
  if (since < every) return;
  drawnAt = now;
  if (owed > 0) owed -= 1;
  if (view.name !== "head") controls.update();
  renderer.render(scene, camera);
});

// ------------------------------------------------------------------ charts

const SVG = "http://www.w3.org/2000/svg";
const make = (name, attributes = {}, parent = null) => {
  const element = name === "svg" || parent instanceof SVGElement ? document.createElementNS(SVG, name) : document.createElement(name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (parent) parent.append(element);
  return element;
};

function ticks(low, high, most = 4) {
  const spread = high - low || 1;
  const rough = spread / most, power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => spread / s <= most) || 10 * power;
  const out = [];
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-6; value += step) out.push(Number(value.toFixed(6)));
  return out;
}

const short = (value) => (value >= 1e6 ? `${(value / 1e6).toFixed(1)}M` : value >= 1e4 ? `${Math.round(value / 1e3)}k`
  : value >= 1e3 ? `${(value / 1e3).toFixed(1)}k` : String(Math.round(value * 10) / 10));

// A line chart of one measure against the training's steps: one axis, a legend when
// there are two series, a crosshair with the values under the pointer, and a table.
class Chart {
  constructor(element, { title, unit, format, fromZero = false }) {
    Object.assign(this, { element, title, unit, format, fromZero, series: [], pointer: null });
    element.innerHTML = "";
    const header = make("header", {}, element);
    this.heading = make("h3", {}, header);
    this.unitLabel = make("span", { class: "unit" }, header);
    this.legend = make("div", { class: "legend" }, header);
    this.plot = make("div", { class: "plot" }, element);
    this.svg = make("svg", { role: "img" }, this.plot);
    this.tip = make("div", { class: "tip", hidden: "" }, this.plot);
    this.none = make("div", { class: "none" }, element);
    this.details = make("details", { class: "table" }, element);
    this.summary = make("summary", {}, this.details);
    this.table = make("table", {}, this.details);
    this.svg.addEventListener("pointermove", (event) => {
      this.pointer = event.clientX - this.svg.getBoundingClientRect().left;
      this.hover();
    });
    this.svg.addEventListener("pointerleave", () => { this.pointer = null; this.hover(); });
    new ResizeObserver(() => this.draw()).observe(this.plot);
  }

  update(series, xMax) {
    this.series = series.filter((one) => one.points.length > 0);
    this.xMax = xMax;
    this.draw();
  }

  draw() {
    const { svg, series } = this;
    this.heading.textContent = word(this.title);
    this.unitLabel.textContent = this.unit;
    this.summary.textContent = word("table");
    const some = series.length > 0;
    this.plot.hidden = !some;
    this.details.hidden = !some;
    this.none.hidden = some;
    this.none.textContent = word("noData");
    this.legend.innerHTML = "";
    if (!some) return;
    if (series.length > 1) {
      for (const one of series) {
        const item = make("span", {}, this.legend);
        make("i", { style: `background:${one.colour}` }, item);
        item.append(word(one.name));
      }
    }
    const width = Math.max(220, this.plot.clientWidth), height = 120;
    const box = { left: 36, right: width - 10, top: 8, bottom: height - 18 };
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.innerHTML = "";
    const values = series.flatMap((one) => one.points.map((p) => p[1]));
    let low = this.fromZero ? 0 : Math.min(...values), high = Math.max(...values);
    if (high - low < 1e-9) { high += 1; if (!this.fromZero) low -= 1; }
    const pad = (high - low) * 0.08;
    high += pad;
    if (!this.fromZero) low -= pad;
    const xMax = Math.max(this.xMax || 0, ...series.flatMap((one) => one.points.map((p) => p[0])), 1);
    const x = (value) => box.left + (value / xMax) * (box.right - box.left);
    const y = (value) => box.bottom - ((value - low) / (high - low)) * (box.bottom - box.top);
    Object.assign(this, { x, y, box, xMax, width });
    for (const value of ticks(low, high)) {
      make("line", { class: value === 0 && this.fromZero ? "base" : "grid", x1: box.left, x2: box.right, y1: y(value), y2: y(value) }, svg);
      make("text", { x: box.left - 6, y: y(value) + 3.5, "text-anchor": "end" }, svg).textContent = short(value);
    }
    make("line", { class: "base", x1: box.left, x2: box.right, y1: box.bottom, y2: box.bottom }, svg);
    for (const value of [0, xMax / 2, xMax]) {
      make("text", { x: x(value), y: height - 4, "text-anchor": value === 0 ? "start" : value === xMax ? "end" : "middle" }, svg)
        .textContent = short(value);
    }
    for (const one of series) {
      const d = one.points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
      make("path", { class: "series", d, stroke: one.colour }, svg);
      const end = one.points[one.points.length - 1];
      make("circle", { class: "at", cx: x(end[0]), cy: y(end[1]), r: 3.5, fill: one.colour }, svg);
    }
    this.marks = make("g", {}, svg);
    this.fill();
    this.hover();
  }

  // The values under the pointer: a hairline, a dot on each line, and what they are.
  hover() {
    const { marks, series, tip } = this;
    if (!marks) return;
    marks.innerHTML = "";
    if (this.pointer === null || !series.length) {
      tip.hidden = true;
      return;
    }
    const scale = this.width / Math.max(1, this.svg.clientWidth);
    const wanted = ((this.pointer * scale - this.box.left) / (this.box.right - this.box.left)) * this.xMax;
    const steps = [...new Set(series.flatMap((one) => one.points.map((p) => p[0])))];
    const step = steps.reduce((best, s) => (Math.abs(s - wanted) < Math.abs(best - wanted) ? s : best), steps[0]);
    make("line", { class: "cross", x1: this.x(step), x2: this.x(step), y1: this.box.top, y2: this.box.bottom }, marks);
    tip.innerHTML = "";
    make("small", {}, tip).textContent = word("atStep", number(step));
    for (const one of series) {
      const point = one.points.find((p) => p[0] === step);
      if (!point) continue;
      make("circle", { class: "at", cx: this.x(step), cy: this.y(point[1]), r: 4, fill: one.colour }, marks);
      const line = make("div", {}, tip);
      make("i", { style: `background:${one.colour}` }, line);
      line.append(`${this.format(point[1])}${series.length > 1 ? `  ${word(one.name)}` : ""}`);
    }
    tip.hidden = false;
    const left = this.x(step) / scale;
    tip.style.left = `${Math.min(Math.max(0, left + 10), this.plot.clientWidth - tip.offsetWidth)}px`;
  }

  // The same figures as a table: the last ten steps measured.
  fill() {
    const { table, series } = this;
    table.innerHTML = "";
    const header = make("tr", {}, table);
    make("th", {}, header).textContent = word("step");
    for (const one of series) make("th", {}, header).textContent = series.length > 1 ? word(one.name) : word(this.title);
    const steps = [...new Set(series.flatMap((one) => one.points.map((p) => p[0])))].sort((a, b) => a - b).slice(-10);
    for (const step of steps.reverse()) {
      const row = make("tr", {}, table);
      make("td", {}, row).textContent = number(step);
      for (const one of series) {
        const point = one.points.find((p) => p[0] === step);
        make("td", {}, row).textContent = point ? this.format(point[1]) : "–";
      }
    }
  }
}

const charts = {
  psnr: new Chart($("chartPsnr"), { title: "chartPsnr", unit: "dB", format: (v) => `${v.toFixed(2)} dB` }),
  count: new Chart($("chartCount"), { title: "chartCount", unit: "", format: (v) => number(v), fromZero: true }),
};

// ------------------------------------------------------------------ what is said

function facts(element, rows) {
  element.innerHTML = "";
  for (const [label, value] of rows) {
    if (value === undefined || value === null || value === "") continue;
    make("dt", {}, element).textContent = word(`fact.${label}`);
    make("dd", {}, element).textContent = value;
  }
}

function sign(element, kind) {
  element.className = `sign ${kind}`;
  element.textContent = { good: "✓", live: "●", warning: "▲", critical: "✕", off: "○" }[kind];
}

function pill(id, kind, value) {
  const element = $(id);
  if (kind) sign(element.querySelector(".sign"), kind);
  element.querySelector(".value").textContent = value;
}

let last = null; // the newest answer of /dash/state
let logKey = "";
const photoShown = { left: "", right: "", strip: "" };

function paintHeadset(state) {
  const { headset, scan, training } = state;
  const doing = headset.doing;
  const live = doing !== "away";
  const glyph = $("glyph");
  glyph.className = `glyph${live ? " live" : ""}${["scanning", "walking"].includes(doing) ? " beat" : ""}`;
  glyph.textContent = { away: "○", scanning: "◉", paused: "◎", handed: "⇪", walking: "◉", watching: "◈", idle: "●" }[doing] || "●";
  $("doing").textContent = word(`doing.${doing}`);
  const photoAge = headset.sent.photo?.age;
  const topup = scan.topup || {};
  $("doingNote").textContent = {
    away: headset.seen == null ? word("note.awayNever") : word("note.away", ago(headset.seen)),
    scanning: word("note.scanning", number(headset.photos)),
    paused: word("note.paused", number(headset.photos), span(photoAge || 0)),
    handed: word(`note.${["building", "uploading", "starting"].includes(scan.state) ? scan.state : "building"}`),
    walking: word("note.walking", number(topup.added || 0)),
    watching: word(training.state === "done" ? "note.watchingDone" : training.state === "loading" ? "note.watchingLoading" : "note.watchingTraining"),
    idle: word("note.idle"),
  }[doing] || "";
  facts($("headsetFacts"), [
    ["seen", ago(headset.seen)],
    ["sentPhotos", headset.sent.photo ? number(headset.sent.photo.count) : null],
    ["sentDepth", headset.sent.depth ? number(headset.sent.depth.count) : null],
    ["sentPath", headset.sent.path ? number(headset.sent.path.count) : null],
    ["streams", headset.streams ? String(headset.streams) : null],
  ]);
  pill("pillHeadset", live ? "live" : "off", word(`doing.${doing}`));

  // Its log, newest first, with the time each line came.
  const lines = headset.log || [];
  const key = `${lines.length}|${lines.slice(-3).map((line) => line[1]).join("|")}|${lang}`;
  $("logNone").hidden = lines.length > 0;
  if (key !== logKey) {
    logKey = key;
    const list = $("log");
    list.innerHTML = "";
    for (const [age, text] of [...lines].reverse()) {
      const item = make("li", {}, list);
      make("time", {}, item).textContent = new Date(Date.now() - age * 1000).toLocaleTimeString([], { hour12: false });
      item.append(text);
    }
  }
}

function paintPhotos(photos) {
  const latest = [...(photos.latest || [])].reverse(); // newest first
  $("photosNone").hidden = latest.length > 0;
  $("photosSome").hidden = latest.length === 0;
  if (!latest.length) return;
  const url = (name) => `/scan/photo?id=${encodeURIComponent(photos.id)}&name=${name}`;
  const picked = new Set();
  for (const side of ["left", "right"]) {
    const found = latest.find((photo) => photo.name.startsWith(side));
    const image = $(side === "left" ? "photoLeft" : "photoRight");
    image.parentElement.hidden = !found;
    if (found) {
      picked.add(found.name);
      if (photoShown[side] !== url(found.name)) image.src = photoShown[side] = url(found.name);
    }
  }
  const rest = latest.filter((photo) => !picked.has(photo.name)).slice(0, 6);
  const key = rest.map((photo) => photo.name).join("|") + photos.id;
  if (key !== photoShown.strip) {
    photoShown.strip = key;
    $("strip").innerHTML = "";
    for (const photo of rest) make("img", { src: url(photo.name), alt: "", loading: "lazy" }, make("div", {}, $("strip")));
  }
}

function paintTraining(state) {
  const { training, scan, photos, card } = state;
  const stateName = training.state || "offline";
  const kind = { training: "live", loading: "live", done: "good", error: "critical", offline: "critical" }[stateName] || "off";
  sign($("trainSign"), kind);
  $("trainState").textContent = word(`state.${stateName}`) + (training.error ? `: ${training.error}`.slice(0, 160) : "");
  pill("pillTraining", kind, word(`state.${stateName}`));
  const active = ["loading", "training", "done", "stopped"].includes(stateName);
  const step = training.step || 0, most = training.max_steps || 0;
  $("bar").style.width = active && most ? `${Math.min(100, (100 * step) / most)}%` : "0";
  $("tileStep").innerHTML = "";
  $("tileStep").append(active ? number(step) : "–");
  if (active && most) make("em", {}, $("tileStep")).textContent = ` / ${number(most)}`;
  $("tileCount").textContent = active && training.gaussians ? number(training.gaussians) : "–";
  $("tileSpeed").innerHTML = "";
  $("tileSpeed").append(stateName === "training" && training.steps_per_sec ? training.steps_per_sec.toFixed(0) : "–");
  if (stateName === "training" && training.steps_per_sec) make("em", {}, $("tileSpeed")).textContent = ` ${word("stepsPerSecond")}`;
  const checks = training.checks || [];
  const final = training.final;
  const held = final?.psnr ?? checks.filter((check) => check[2] != null).slice(-1)[0]?.[2];
  $("tilePsnr").innerHTML = "";
  $("tilePsnr").append(active && held != null ? held.toFixed(1) : "–");
  if (active && held != null) make("em", {}, $("tilePsnr")).textContent = " dB";

  charts.psnr.update([
    { name: "seriesScan", colour: "var(--series-1)", points: checks.filter((c) => c[2] != null).map((c) => [c[0], c[2]]) },
    { name: "seriesAdded", colour: "var(--series-2)", points: checks.filter((c) => c[3] != null).map((c) => [c[0], c[3]]) },
  ], most);
  charts.count.update([
    { name: "chartCount", colour: "var(--series-1)", points: (training.shape || []).map((row) => [row[0], row[1]]) },
  ], most);

  const topup = scan.topup;
  facts($("scanFacts"), [
    ["scanId", scan.id || training.config?.scene],
    // A scan's own state stays at "training" when the training has ended: say how it ended.
    ["scanState", scan.state === "training" && ["done", "stopped", "error"].includes(stateName)
      ? word(`state.${stateName}`) : word(`scanState.${scan.state || "idle"}`)],
    ["scanPhotos", photos.count ? number(photos.count) : scan.frames ? number(scan.frames) : null],
    ["added", topup ? number(topup.added) : null],
    ["waiting", topup && topup.waiting ? number(topup.waiting) : null],
    ["dropped", topup && topup.dropped ? number(topup.dropped) : null],
    ["withDepth", topup && topup.with_depth ? number(topup.with_depth) : null],
    ["closed", topup && !topup.open ? topup.reason || word("yes") : null],
    ["pointsFrom", scan.points_from],
    ["message", scan.message],
  ]);

  $("finalCard").hidden = !final;
  if (final) {
    const fitted = final.fitted || {};
    const dB = (value) => (value == null ? null : `${value.toFixed(2)} dB`);
    facts($("finalFacts"), [
      ["final", dB(final.psnr)], ["fitted", dB(fitted.psnr)], ["poseOnly", dB(fitted.pose_only)],
      ["lightOnly", dB(fitted.light_only)], ["views", final.views != null ? number(final.views) : null],
      ["trainedOn", final.trained_on != null ? number(final.trained_on) : null],
      ["elapsed", training.elapsed ? span(training.elapsed) : null],
    ]);
  }

  $("pillCard").hidden = !card;
  if (card) {
    pill("pillCard", "", `${card.name.replace(/^NVIDIA\s+|GeForce\s+/g, "")} · ${card.busy.toFixed(0)}% · `
      + `${(card.used_mb / 1024).toFixed(1)} / ${(card.total_mb / 1024).toFixed(1)} GB · ${card.temperature.toFixed(0)}°C`);
  }

  // The scene itself: where it sits, and nothing at all when there is no run.
  if (training.scene?.radius) place(training.scene);
  const none = !active || shown.count === 0;
  $("empty").hidden = !none;
  if (!active && shown.count) {
    shown.count = 0;
    packed.numSplats = 0;
    packed.needsUpdate = true;
    mesh.updateVersion();
    showLayers();
  }
  const caption = $("caption");
  caption.hidden = none;
  if (!none) {
    caption.innerHTML = "";
    const name = make("b", {}, caption);
    name.textContent = training.config?.scene || "";
    caption.append(word("caption", "", number(shown.count), number(shown.step)));
  }
}

function paint() {
  if (!last) return;
  paintHeadset(last);
  paintPhotos(last.photos);
  paintTraining(last);
}

async function followState() {
  let after = 0;
  for (;;) {
    try {
      const response = await fetch(`/dash/state?after=${after}`, { headers: PAGE, cache: "no-store" });
      if (response.status === 401) return location.reload();
      if (!response.ok) throw new Error(`state ${response.status}`);
      last = await response.json();
      const poses = last.headset.poses || [];
      takePoses(poses);
      if (poses.length) after = poses[poses.length - 1][0];
      paint();
      loadCameras(last.photos);
    } catch (error) {
      last = { headset: { doing: "away", seen: null, sent: {}, streams: 0, photos: 0, log: [] }, scan: { state: "idle" },
        training: { state: "offline" }, photos: { id: "", count: 0, latest: [] }, card: null };
      paint();
    }
    await sleep(1000);
  }
}

$("photoLeft").addEventListener("load", (event) => {
  const image = event.target;
  if (image.naturalHeight) cameras.aspect = image.naturalWidth / image.naturalHeight;
});
$("lang").addEventListener("click", () => {
  lang = lang === "zh" ? "en" : "zh";
  localStorage.setItem("darkroom.lang", lang);
  paintWords();
  paint();
});

paintWords();
showLayers();
followState();
followFrames();
// For looking into from the browser's console.
window.darkroomPage = { THREE, renderer, scene, camera, controls, mesh, packed, view, shown, trail, charts, setView };
