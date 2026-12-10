# 网页版

[English](web-viewer.md) | 简体中文

Darkroom 最初是一个网页:Quest 的浏览器在 WebXR 会话里扫描房间并在原位显示重建,不用安装应用,也不用连线。头显这一端后来由 `app/` 里的原生 app 取代([headset-app.zh-CN.md](headset-app.zh-CN.md)),此后网页没有再在头显上运行过。它仍然在 `viewer/` 里,它所依赖的后端也就是 app 现在对接的后端:`scripts/dev_proxy.py` 接收扫描并生成训练场景,`server/live_server.py` 训练并把高斯推回来。这里记录网页版的原理和运行方法。

## 工作原理

```text
Quest 浏览器 (WebXR 网页)  ──►  一台电脑: scripts/dev_proxy.py  ──SSH──►  GPU 机器: server/live_server.py
  扫描,显示结果                  生成训练场景,                              用 gsplat 训练,
                                转发 /api                                  推流高斯
```

**扫描。** 网页在 AR 会话中用 `getUserMedia` 读取左右两个透视相机(1728×1728,每秒 30 帧),每个相机大约每半秒拍一张。同时每个 AR 帧记录一次头部位姿,约每秒 90 次。头转得太快或追踪暂停时不拍照。

**从照片到训练场景,不用 COLMAP。** `scripts/webxr_scan.py` 为每张照片算出相机位姿:把头部位姿插值到照片的时间戳,再结合该相机的镜头位置和内参。这些标定数据是头显自己报告的(`scripts/quest_cameras.json`)。结果写成 COLMAP 工作区并上传。整个过程不运行任何运动恢复结构(SfM)。

**原位出现,不需要对齐。** 位姿来自之后用于显示的同一个 AR 会话,所以训练出的高斯本来就在观看端的坐标系里。它们出现在真实物体所在的位置,大小也是真实的。

**训练。** `server/live_server.py` 是一个精简的 [gsplat](https://github.com/nerfstudio-project/gsplat) 训练循环。使用 MCMC 致密化策略把高斯数量控制在上限以内(默认 30 万),这是一体机头显能渲染的规模。

**推流。** 每 20 步,服务器在 GPU 上把全部高斯打包成 [Spark](https://sparkjs.dev/) 渲染器内部使用的格式(每个高斯 16 字节),观看端收到后不用解析就能直接上传到显卡。实际传输的是与上一帧的差值,按列排列后压缩,体积约为原始帧的三分之一。

**链路慢也不滞后。** 观看端每画完一帧就向服务器确认。服务器只允许大约一秒的帧在途,并根据链路状况调整这个窗口。所以连接慢的时候,看到的是更少但更新的帧,画面不会越来越落后于训练。

每个环节的细节见 [pipeline.zh-CN.md](pipeline.zh-CN.md)。

## 头显里的操作

| 按键 | 作用 |
|---|---|
| 扳机 | 开始扫描;再扣一次结束并开始训练 |
| B / Y | 在真实房间和重建结果之间切换,经过黑场渐变 |
| A / X | 在房间尺度和桌面全息之间切换 |
| 按下摇杆 | 重置:停止训练,清空一切,准备新的扫描 |
| 握把 | 移动全息模型,或平移需要手动对齐的房间尺度场景 |
| 双手握把 | 缩放全息模型,或旋转那种场景 |

在当前 AR 会话里扫描的场景本来就和真实房间对齐,所以握把不会移动它,不会被误触弄歪。

扫描时,视野前方的信息板显示已拍的照片数,每张照片的拍摄位置会留下一个小标记。重建结果的第一帧到达时,真实房间被隐藏,此后两者不会叠在一起显示。隐藏的办法是在观看者周围放一个黑色球壳,因为 three.js 在 AR 会话里总是把背景清成透明。

同一个页面也能在桌面浏览器里用:鼠标拖动旋转,或者以第一人称沿着扫描时走过的路径移动。

想在电脑上看头显里的画面,就在电脑上打开 `http://localhost:8090/mirror.html`(或点页面上的 "headset view")。页面开着时,头显会从左侧透视相机的位置渲染场景,叠在这个相机拍到的画面上,每秒约 8 次以 512 像素的 JPEG 发回。两者的对齐方式和头显里一样:看得到真实房间的地方是房间,显示重建的地方是重建。没有打开这个页面时,头显不会多渲染、多发送任何东西。

## 实测数据

训练用的是 RTX 3080 Ti。GPU 机器在另一个大洲,链路约 1.2 MB/s。

| | |
|---|---|
| 扫描 | 走动 75 秒得到约 105 张照片,其中 2 张没有对应的头部位姿 |
| 扫描结束到出现第一批高斯 | 大约半分钟,主要花在上传上(没有精确计时) |
| 训练速度 | 每秒 50 到 100 步,取决于高斯数量 |
| 一次 138 张照片的扫描,15000 步 | 留出视角 PSNR 26.1 dB |
| 走动扫描一个房间(约 4.7 × 2.5 米) | 10000 步后 23.6 dB;1500 步时 18.9 dB |
| 传输的帧大小 | 原始帧的 30–43% |
| 实时刷新,前 1000 步 | 每秒 5 次(每 20 步一帧) |
| 实时刷新,之后 | 每秒 1.5–2 次,受链路限制 |

照片时间戳与对应头部位姿之间的延迟用 `scripts/calibrate_scan.py` 测过:偏移在 0 到 30 毫秒之间时留出视角 PSNR 持平,再大就下降(0 毫秒时 18.9 dB,60 毫秒时 17.8 dB,120 毫秒时 16.9 dB)。

## 运行方法

一共涉及三台机器:头显、你手边的一台电脑、以及一台这台电脑能通过 SSH 访问的 NVIDIA GPU 机器。

**在 GPU 机器上**建一个项目文件夹,里面放:

- `activate.sh`:一个激活 Python 环境的脚本,环境里装好 PyTorch、gsplat 1.5 和 `fused-ssim`;
- `gsplat/examples`:gsplat 的 examples 目录(用它的 COLMAP 解析器)。

**在电脑上**填写它的位置:

```bash
cp scripts/local.env.example scripts/local.env     # 然后在里面设置 GPU_HOST 和 GPU_DIR
```

`scripts/local.env` 不进入版本库。接着开三个终端:

```bash
scripts/deploy.sh                # 把 server/ 拷到 GPU 机器并启动
```

```bash
scripts/tunnel.sh                # 本地 8765 端口 -> 训练服务
```

```bash
python3 scripts/dev_proxy.py     # 观看页面,在 http://localhost:8090
```

**头显**必须从安全来源打开页面。可以用 USB 连接(开启开发者模式):

```bash
adb reverse tcp:8090 tcp:8090
```

然后在 Quest 浏览器里打开 `http://localhost:8090`;也可以通过公网 HTTPS 隧道无线使用:

```bash
cloudflared tunnel --url http://localhost:8090
```

然后打开它输出的地址。知道这个地址的人都能使用页面,用完请关闭隧道。在页面上点 **Enable scanning** 并允许使用相机,再点 **Enter AR**。

页面请求的是 `unbounded`(无边界)参考空间:头显不要求设置边界,走多远都会持续追踪,不需要任何设置。不支持它的浏览器会退回 `local-floor`,这时边界仍然有效:请设为房间边界(Roomscale)并画得大一些,因为走出边界会暂停 AR 会话,暂停期间拍的照片没有头部位姿。

`scripts/quest_cameras.json` 是我们这台头显的镜头标定。读取另一台头显的标定:

```bash
adb shell dumpsys media.camera
```

把 50 号和 51 号相机的 `android.lens.intrinsicCalibration`、`poseTranslation` 和 `poseRotation` 填进去,`width` 和 `height` 填这组内参对应的尺寸(`android.sensor.info.preCorrectionActiveArraySize`)。浏览器给出的画面若宽高比不同(例如方形传感器出 4:3 的流),按中心裁剪处理。

### 只用一台电脑

如果电脑本身就有 NVIDIA 显卡,就不需要 GPU 机器、SSH 和隧道:训练服务器和观看端跑在同一台电脑上,扫描直接从 `scenes/` 训练,不用上传。已在 Windows 11 + RTX 4060 笔记本显卡(8 GB)上跑通。gsplat 有 Python 3.10、PyTorch 2.4 的 Windows 预编译包,不需要编译:

```bash
conda create -n darkroom python=3.10
conda activate darkroom
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl
pip install "numpy<2" opencv-python scikit-learn imageio tqdm pillow git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
```

`fused-ssim` 可以不装:没有它时服务器用 PyTorch 写的同一个 SSIM。另外装上 `pip install cryptography`,用来生成下面的证书。然后用

```bash
python scripts/run_local.py      # 打印 https://<这台电脑的地址>:8090
```

启动两个服务。页面以 HTTPS 在局域网里提供,证书是自签名的,第一次运行时生成,存在 `certs/`。头显连同一个 Wi-Fi,在 Quest 浏览器里打开打印出来的地址,第一次点过证书警告(高级 → 继续前往),之后就是安全页面:WebXR 和透视相机都能用,不需要数据线。Windows 会询问是否允许 Python 接受连接,请允许。同一网络里的其他人也能打开这个页面,包括扫描的照片。`python scripts/run_local.py --usb` 则只提供 `http://localhost:8090`,用于数据线加 `adb reverse tcp:8090 tcp:8090`。

### 获取场景的其他方式

任何去畸变后的 COLMAP 工作区(包含 `images/` 和 `sparse/`)都可以训练和观看:放进 GPU 机器上的 `scenes` 文件夹,或者写在 `EXTRA_SCENES` 里。不是在当前会话里扫描的场景以桌面全息显示,或者按房间尺度显示后手动对齐。

也可以在 Quest 3 或 3S 上用 [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture) 录制,然后在装有 Python、`numpy` 和 `opencv-python` 的电脑上转换:

```bash
scripts/pull_capture.sh                                   # 最新的一段录制 -> captures/
```

```bash
python scripts/quest_to_colmap.py captures/20261114_153012 --check
```

转换脚本的位姿来自头显的追踪,初始点来自头显的深度图,不运行 COLMAP。结束时它会比较左右相机在同一批 3D 点上看到的颜色;加 `--check` 还会把点画到几张照片上。

### 录制与回放

在页面上勾选 "Record each run and replay it when it finishes"。这次训练的所有帧会录在 GPU 机器上,后台拷到 `recordings/`,再从本地以每秒 15 帧回放。回放不需要 GPU 机器,可以当离线保底。一段 3000 步的录像有 70 到 120 MB。

## 局限

- **没有用深度。** 扫描时读取头显的深度传感器,用来显示实时点云并作为训练的初始点,这部分代码已经写好但默认关闭(地址后加 `?depth` 可开启):请求深度传感会让我们这台头显的 AR 会话无法启动。目前训练从沿视线随机撒的点开始。
- **画质。** 扫描结果在 23 到 26 dB 之间:能认出来,近看文字可读,细节偏软。头部位姿直接使用追踪结果,没有做优化。
- **离 GPU 太远。** 我们的 GPU 在另一个大洲。照片要将近一分钟才能传过去,训练后期每秒只能回传一两帧。
- **只在一次会话内有效。** 一次扫描只在它所在的 AR 会话内自动对齐。退出再进入 AR 后需要手动对齐。
- 只在一台 Quest 3S 和一台 Quest 3 上运行过。
