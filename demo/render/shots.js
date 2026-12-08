// Draws single frames of a recorded training run (.lspl) for shots.py: the Gaussians as
// they were at a training step, seen from a camera that is given, with the photos of the
// scan and the markers where they were taken. Everything that moves is decided in
// shots.py; this page only draws what it is told and hands the picture back.
import * as THREE from "three";
import { PackedSplats, SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const query = new URLSearchParams(location.search);
const WIDTH = Number(query.get("w")) || 1920, HEIGHT = Number(query.get("h")) || 1080;

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(WIDTH, HEIGHT);
renderer.setClearColor(0x000000, 1);
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, WIDTH / HEIGHT, 0.02, 200);
scene.add(camera);
// Nothing is drawn until its splats are sorted for the camera: shots.py waits for that.
const spark = new SparkRenderer({ renderer, autoUpdate: false, enableLod: false, maxPixelRadius: 2048 });
scene.add(spark);

// The training world (COLMAP's axes, its own units) inside the headset's world (metres,
// y up), as viewer/main.js places a scan in "room" mode.
const fit = new THREE.Group();
scene.add(fit);
const packed = new PackedSplats({ packedArray: new Uint32Array(2048 * 64 * 4), numSplats: 0 });
const mesh = new SplatMesh({ packedSplats: packed });
fit.add(mesh);
const CAPTURE_TO_THREE = new THREE.Matrix4().makeScale(1, -1, -1);

// ---------------------------------------------------------------- the recording

const decoder = new TextDecoder();
function byteReader(stream) {
  const reader = stream.getReader();
  let chunks = [], available = 0;
  return async function read(length) {
    while (available < length) {
      const { done, value } = await reader.read();
      if (done) {
        if (available === 0) return null;
        throw new Error("recording cut short");
      }
      chunks.push(value);
      available += value.byteLength;
    }
    const out = new Uint8Array(length);
    let offset = 0;
    while (offset < length) {
      const head = chunks[0];
      const take = Math.min(head.byteLength, length - offset);
      out.set(head.subarray(0, take), offset);
      offset += take;
      if (take === head.byteLength) chunks.shift();
      else chunks[0] = head.subarray(take);
    }
    available -= length;
    return out;
  };
}
async function readMessage(read) {
  const prefix = await read(8);
  if (!prefix) return null;
  if (decoder.decode(prefix.subarray(0, 4)) !== "LSPL") throw new Error("bad frame");
  const headerLength = new DataView(prefix.buffer).getUint32(4, true);
  const meta = JSON.parse(decoder.decode(await read(headerLength)));
  return { meta, payload: meta.bytes ? await read(meta.bytes) : null };
}
async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const HALF = new Float32Array(65536); // every 16-bit float, worked out once
for (let i = 0; i < 65536; i++) {
  const sign = i & 0x8000 ? -1 : 1, exponent = (i >> 10) & 31, fraction = i & 1023;
  HALF[i] = sign * (exponent === 0 ? fraction * 2 ** -24
    : exponent === 31 ? (fraction ? NaN : Infinity) : (1 + fraction / 1024) * 2 ** (exponent - 15));
}

const run = { url: "", read: null, abort: null, next: null, ended: false, intro: null, meta: null,
  rows: new Uint8Array(0), count: 0, cut: null, opacity: 1, dirty: false, toWorld: null };

async function open(url) {
  run.abort?.abort();
  run.abort = new AbortController();
  const response = await fetch(url, { signal: run.abort.signal });
  if (!response.ok) throw new Error(`recording ${response.status}`);
  Object.assign(run, { url, read: byteReader(response.body), next: null, ended: false, meta: null, count: 0 });
  const first = await readMessage(run.read);
  if (first?.meta.type !== "intro") throw new Error("a recording starts with its intro");
  run.intro = first.meta;
  const info = first.meta.scene;
  run.toWorld = new THREE.Matrix4().set(...info.to_world.flat()).premultiply(CAPTURE_TO_THREE);
  run.toWorld.decompose(fit.position, fit.quaternion, fit.scale);
  if (!info.anchored) fit.position.y += info.floor;
  return { scene: info, config: first.meta.config };
}

// A frame is the change since the one before: 16 byte-columns, added onto the rows held.
async function apply(message) {
  const count = message.meta.gaussians;
  const planes = await inflate(message.payload);
  if (planes.byteLength !== count * 16) throw new Error("frame size mismatch");
  if (run.rows.byteLength < count * 16) {
    const grown = new Uint8Array(Math.ceil(count * 1.3) * 16);
    grown.set(run.rows.subarray(0, run.count * 16));
    run.rows = grown;
  }
  const rows = run.rows;
  if (message.meta.reset) run.count = 0;
  if (count > run.count) rows.fill(0, run.count * 16, count * 16);
  for (let column = 0; column < 16; column++) {
    const plane = planes.subarray(column * count, (column + 1) * count);
    for (let i = 0, at = column; i < count; i++, at += 16) rows[at] += plane[i];
  }
  run.count = count;
  run.meta = message.meta;
  run.dirty = true;
}

// Brings the Gaussians to the last frame recorded at or before `step`. Only forwards:
// an earlier step opens the recording again from its start.
async function seek(url, step) {
  if (url !== run.url || (run.meta && step < run.meta.step)) await open(url);
  for (;;) {
    if (!run.next && !run.ended) {
      do { run.next = await readMessage(run.read); } while (run.next && !run.next.payload);
      if (!run.next) run.ended = true;
    }
    if (!run.next || (run.meta && run.next.meta.step > step)) break;
    await apply(run.next);
    run.next = null;
  }
  return run.meta;
}

// Hands the rows to the renderer: those above `cut` metres (the ceiling, for a view from
// above) switched off, and all of them faded by `opacity`.
function commit() {
  const count = run.count;
  const array = packed.ensureSplats(Math.max(count, 1));
  const out = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  out.set(run.rows.subarray(0, count * 16));
  if (run.cut != null || run.opacity < 1) {
    const e = run.toWorld.elements, rows = run.rows, cut = run.cut ?? Infinity, fade = run.opacity;
    for (let i = 0, at = 0; i < count; i++, at += 16) {
      const x = HALF[rows[at + 4] | (rows[at + 5] << 8)], y = HALF[rows[at + 6] | (rows[at + 7] << 8)],
        z = HALF[rows[at + 8] | (rows[at + 9] << 8)];
      const height = e[1] * x + e[5] * y + e[9] * z + e[13];
      out[at + 3] = height > cut ? 0 : Math.round(rows[at + 3] * fade);
    }
  }
  packed.numSplats = count;
  packed.needsUpdate = true;
  mesh.updateVersion();
  run.dirty = false;
}

// ---------------------------------------------------------------- photos and markers

let photos = [], fov = 73, photoBase = "";
const textures = new Map();
const loader = new THREE.TextureLoader();
async function texture(name, small = false) {
  const key = (small ? "s:" : "") + name;
  if (!textures.has(key)) {
    const loaded = await loader.loadAsync(`${photoBase}/${name}`);
    loaded.colorSpace = THREE.SRGBColorSpace;
    if (small) { // a photo standing in the scene is a few hundred pixels at most
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 320;
      canvas.getContext("2d").drawImage(loaded.image, 0, 0, 320, 320);
      loaded.dispose();
      const reduced = new THREE.CanvasTexture(canvas);
      reduced.colorSpace = THREE.SRGBColorSpace;
      textures.set(key, reduced);
    } else {
      textures.set(key, loaded);
    }
  }
  return textures.get(key);
}

// The photo the camera stands at, over everything: as wide as the photo's field of view.
// Two of them, so that one photo can give way to the next.
const photoPlanes = [0, 1].map((layer) => {
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({ transparent: true, depthTest: false, depthWrite: false, toneMapped: false }));
  plane.renderOrder = 900 + layer;
  plane.frustumCulled = false;
  plane.visible = false;
  camera.add(plane);
  return plane;
});

// Where photos were taken: the marker the headset app and the viewer draw.
const markers = new THREE.Group();
scene.add(markers);
const markerGeometry = new THREE.ConeGeometry(0.022, 0.04, 4).rotateX(-Math.PI / 2).rotateZ(Math.PI / 4);
const markerMaterials = [0x7cf3c6, 0xffc857].map((color) => new THREE.MeshBasicMaterial(
  { color, wireframe: true, depthTest: false, transparent: true }));
// The photos themselves, each standing in front of where it was taken.
const cards = new THREE.Group();
scene.add(cards);
const cardGeometry = new THREE.PlaneGeometry(1, 1);
const trail = new THREE.Line(new THREE.BufferGeometry(),
  new THREE.LineBasicMaterial({ color: 0x7cf3c6, transparent: true, opacity: 0.55, depthTest: false }));
trail.frustumCulled = false;
trail.renderOrder = 940;
scene.add(trail);

async function setPhotos(base, list, lens, cardCount) {
  photoBase = base; photos = list; fov = lens;
  markers.clear(); cards.clear();
  const points = [];
  for (const [index, photo] of photos.entries()) {
    const marker = new THREE.Mesh(markerGeometry, markerMaterials[photo.added ? 1 : 0]);
    marker.position.fromArray(photo.p);
    marker.quaternion.fromArray(photo.q);
    marker.renderOrder = 950;
    marker.visible = false;
    markers.add(marker);
    points.push(new THREE.Vector3().fromArray(photo.p));
    if (index < cardCount) {
      const card = new THREE.Mesh(cardGeometry, new THREE.MeshBasicMaterial(
        { map: await texture(photo.name, true), transparent: true, side: THREE.DoubleSide, toneMapped: false }));
      card.quaternion.fromArray(photo.q);
      card.userData.at = new THREE.Vector3().fromArray(photo.p);
      card.userData.ahead = new THREE.Vector3(0, 0, -1).applyQuaternion(card.quaternion);
      card.visible = false;
      cards.add(card);
    }
  }
  trail.geometry.setFromPoints(points);
  trail.geometry.setDrawRange(0, 0);
  return photos.length;
}

const smooth = (k) => k <= 0 ? 0 : k >= 1 ? 1 : k * k * (3 - 2 * k);

// ---------------------------------------------------------------- one frame

// frame: { url, step, cut, splats (0..1), camera: {p, q, fov}, photos: [{name, opacity}, (one over it)],
//          markers: {shown, size, fresh}, cards: {shown, far, opacity, hold, rest}, trail }
// `shown` may be a fraction: the last one is still growing.
async function draw(frame) {
  if (frame.url) {
    const cut = frame.cut ?? null, opacity = frame.splats ?? 1;
    await seek(frame.url, frame.step ?? 0);
    if (run.dirty || cut !== run.cut || opacity !== run.opacity) {
      run.cut = cut; run.opacity = opacity;
      commit();
    }
    mesh.visible = opacity > 0;
  } else {
    mesh.visible = false;
  }
  camera.position.fromArray(frame.camera.p);
  camera.quaternion.fromArray(frame.camera.q);
  camera.fov = frame.camera.fov;
  camera.updateProjectionMatrix();

  const m = frame.markers ?? { shown: 0 };
  markers.children.forEach((marker, i) => {
    const k = smooth(m.shown - i);
    marker.visible = k > 0;
    // A marker comes up larger and settles, so that it is seen arriving.
    // One the camera stands in would fill the picture with its edges: it comes up as the camera leaves it.
    const clear = smooth((marker.position.distanceTo(camera.position) - 0.3) / 0.3);
    marker.visible = k * clear > 0;
    marker.scale.setScalar((m.size ?? 1) * k * clear * (1 + (m.fresh ?? 0) * smooth(1 - (m.shown - i) / 6)));
  });
  trail.visible = !!frame.trail;
  trail.geometry.setDrawRange(0, Math.max(0, Math.min(photos.length, Math.floor(m.shown))));

  const c = frame.cards ?? { shown: 0 };
  const far = c.far ?? 0.3, side = 2 * far * Math.tan(THREE.MathUtils.degToRad(fov) / 2);
  cards.children.forEach((card, i) => {
    // A photo comes up full size where it was taken, is held while the next few arrive,
    // and settles to `rest` of that: a thumbnail left at its marker.
    const age = c.shown - i;
    const settled = c.hold != null ? smooth((age - c.hold) / 4) : 0;
    const k = smooth(age) * (1 - (1 - (c.rest ?? 1)) * settled);
    card.visible = k > 0 && (c.opacity ?? 1) > 0;
    card.position.copy(card.userData.at).addScaledVector(card.userData.ahead, far * k);
    card.scale.setScalar(side * k);
    card.material.opacity = c.opacity ?? 1;
    card.renderOrder = 100 + i;
  });

  const shown = frame.photos ?? [];
  for (const [layer, plane] of photoPlanes.entries()) {
    const p = shown[layer];
    plane.visible = !!p && p.opacity > 0;
    if (!plane.visible) continue;
    plane.material.map = await texture(p.name);
    plane.material.opacity = p.opacity;
    plane.material.needsUpdate = true;
    plane.position.set(0, 0, -1);
    plane.scale.setScalar(2 * Math.tan(THREE.MathUtils.degToRad(fov) / 2));
  }

  scene.updateMatrixWorld(true);
  if (mesh.visible) await spark.update({ scene, camera });
  renderer.render(scene, camera);
  return { step: run.meta?.step ?? 0, gaussians: run.count, elapsed: run.meta?.elapsed ?? 0 };
}

const picture = (type = "image/png", quality = 0.95) => renderer.domElement.toDataURL(type, quality);

window.shots = { open, seek, setPhotos, draw, picture,
  gpu: () => {
    const gl = renderer.getContext(), info = gl.getExtension("WEBGL_debug_renderer_info");
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "unknown";
  } };
window.shotsReady = true;
