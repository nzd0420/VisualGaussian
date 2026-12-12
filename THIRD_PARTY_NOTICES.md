# Third-party notices

The licenses below apply to the identified third-party components and the code adapted from them.

## Browser viewer

| Component | Included portion | License and copyright notice |
| --- | --- | --- |
| [three.js r180](https://github.com/mrdoob/three.js/tree/r180) | Modules and add-ons in `viewer/vendor/three/` | [MIT](viewer/vendor/licenses/three-r180.txt) |
| [Spark 2.4.0](https://github.com/sparkjsdev/spark/tree/v2.4.0) | `viewer/vendor/spark.module.js` | [MIT](viewer/vendor/licenses/spark-2.4.0.txt) |
| [fflate 0.8.2](https://github.com/101arrowz/fflate/tree/v0.8.2) | Compression code identified by the released Spark source map | [MIT](viewer/vendor/licenses/fflate-0.8.2.txt) |
| [Rolldown 1.2.9](https://www.npmjs.com/package/rolldown/v/1.2.9) | Module runtime emitted into Spark | [MIT](viewer/vendor/licenses/rolldown-1.2.9.txt) |
| [Vite 8.3.0](https://www.npmjs.com/package/vite/v/8.3.0) | Inline worker wrapper emitted into Spark | [MIT](viewer/vendor/licenses/vite-8.3.0.txt) |
| [vite-plugin-arraybuffer 0.1.4](https://www.npmjs.com/package/vite-plugin-arraybuffer/v/0.1.4) | Base64 decoder emitted into Spark | [MIT and package attribution](viewer/vendor/licenses/vite-plugin-arraybuffer-0.1.4.txt) |
| [Spark Rust and WebAssembly dependencies](https://github.com/sparkjsdev/spark/tree/v2.4.0/rust) | Embedded WebAssembly and JavaScript bindings in Spark | [Component licenses and notices](viewer/vendor/licenses/spark-wasm.txt) |

## Headset app

| Component | Included portion | License and copyright notice |
| --- | --- | --- |
| [ZXing.Net 0.16.11](https://github.com/micjahn/ZXing.Net) | `app/Assets/Plugins/zxing.dll`, the netstandard2.0 build from its NuGet package, unmodified: reads the pairing QR code | [Apache-2.0](app/Assets/Plugins/zxing-LICENSE.txt); [notice](app/Assets/Plugins/zxing-NOTICE.txt) |

## Programs fetched at setup

Darkroom Backend downloads these the first time it runs. They are not in this repository or in the exe.

| Program | Use | License |
| --- | --- | --- |
| [COLMAP 4.2.1](https://github.com/colmap/colmap/releases/tag/4.2.1) | The Windows build without CUDA, unmodified, run as a separate program by `scripts/refine.py` to correct a scan's camera poses from its photos | BSD-3-Clause, with the notices in [its repository](https://github.com/colmap/colmap) |

## Adapted source code

| Upstream | Darkroom files and changes | License and copyright notice |
| --- | --- | --- |
| [Spark 2.4.0](https://github.com/sparkjsdev/spark/tree/v2.4.0) | `app/Assets/Darkroom/Splats.shader` ports the splat projection from GLSL to Unity HLSL. `server/live_server.py` packs splats in Spark's format using PyTorch. | [MIT](viewer/vendor/licenses/spark-2.4.0.txt) |
| [gsplat 1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) | `server/live_server.py` and `demo/render/render_walk.py` adapt initialization, training, and MCMC operations for incremental capture and recorded walkthroughs. | [Apache-2.0](viewer/vendor/licenses/gsplat-1.5.3.txt) |
| [quest-3d-reconstruction at `f5f3130`](https://github.com/samuelm2/quest-3d-reconstruction/tree/f5f3130) | `scripts/quest_to_colmap.py` and `scripts/webxr_scan.py` adapt the headset lens-pose conversion for Darkroom's coordinate systems. | [MIT](viewer/vendor/licenses/quest-3d-reconstruction-f5f3130.txt) |
