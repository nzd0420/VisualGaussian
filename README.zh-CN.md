# Darkroom

[English](README.md) | 简体中文

用 Meta Quest 扫描你所在的房间,然后看着它的 3D Gaussian Splatting 重建在你周围原位、按真实大小一点点成形。

扣下扳机,四处看看。头显通过透视相机拍照,并记下每张照片拍摄时头部的位置。GPU 服务器开始训练,每 20 步把高斯传回头显:一团模糊的光斑出现在真实的桌子、椅子和墙所在的位置,然后逐渐变清晰。真实房间被压成黑色,所以你身处其中的,只是模型到目前为止学到的东西。按下 B 键,真实房间回到原处,可以直接对照。

头显上的一切都在一个网页里,不用安装应用,也不用连线。

由 Yann 和 Zidong 在 Stanford XR 主办的黑客松 [Immerse the Bay 2026](https://immersethebay.org/) 上用 36 小时完成。

## 为什么做这个

3D Gaussian Splatting 通常是个黑盒:上传照片,等待,得到一个场景。但最有意思的其实是优化过程本身。几万个模糊的小团块不断移动、分裂、变锐利,直到同时与每一张照片吻合。Darkroom 把这个过程放到房间尺度上,放在扫描者本人周围,让它在发生的时候就能被看到。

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

每个环节的细节见 [docs/pipeline.zh-CN.md](docs/pipeline.zh-CN.md)。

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

### 只用一台电脑,常开,任何网络都能访问

这台电脑也可以代替云实例:一直开着,头显在任何 Wi-Fi 下都通过同一个固定的 HTTPS 地址访问它。[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) 把本机的一个端口发布成 `https://<电脑名>.<tailnet>.ts.net`,证书是 Quest 浏览器信任的。安装 Tailscale 并登录,然后像在云实例上一样启动两个服务(见下一节):

```bash
python scripts/run_local.py --public      # 在 6006 端口提供普通 HTTP,要求令牌
```

```bash
tailscale funnel --bg 6006
```

第一次运行时 `tailscale funnel` 会打印一个链接,用来为你的 tailnet 启用 Funnel;之后 `tailscale funnel status` 会显示地址,重启后不变。在 Tailscale 的设置里打开 Run unattended,这样即使没有人登录这个 app,它也保持连接。和云实例一样,每个请求都必须带访问令牌(`scripts/local.env` 里的 `ACCESS_TOKEN`,第一次运行时生成)。Windows 询问是否允许 Python 接受连接时点取消:Funnel 从本机访问这个端口,局域网不需要访问。

要让它一直在线,先在电源选项里设置接通电源时从不睡眠、合上盖子时不采取任何操作,再用 darkroom 环境的 `python.exe` 运行:

```bash
python scripts/always_on.py install
```

它在你的"启动"文件夹里放一个文件,每次登录后最小化启动 `scripts/always_on.py run`。它先结束之前的运行留在 6006 和 8765 端口上的进程,启动 `run_local.py --public`,每 30 秒检查一次这两个端口,连续三次不通或者进程一退出,就全部重新启动。它运行期间 Windows 不会因空闲而睡眠。日志在 `logs/always_on.log`;`python scripts/always_on.py uninstall` 删除它。它只在你登录后运行:重启后要登录一次。

它还负责让代码保持最新:每分钟问一次 GitHub,这里检出的分支有没有新提交。有,并且此刻没有扫描在上传、没有场景在训练(训练完的场景会留十分钟),它就取下新提交(只做快进)并在新代码上重启后端:往那个分支推送,这台电脑运行的东西就跟着变。本地有自己的提交或有冲突改动时不动它,并写进日志。`always_on.py run --no-update` 不更新代码。

在 RTX 4060 笔记本显卡上,经 Funnel 地址运行 `synthetic_scan.py`(40 张照片,1500 步):每秒训练 42 步,显存约 0.6 GB,留出视角 PSNR 15.4 dB;76 帧边生成边到达,间隔中位数 0.44 秒。

### 放在云 GPU 实例上,对公网开放

还是这两个服务,跑在租来的 GPU 实例上,由服务商把实例的一个端口发布成 HTTPS 地址(AutoDL 是 6006 端口,在"自定义服务"里):

```bash
python scripts/run_local.py --public      # 在 6006 端口提供普通 HTTP,交给网关
```

在自己的电脑上,把实例的 SSH 地址写进 `scripts/local.env`(`CLOUD_HOST`、`CLOUD_PORT`)后,一个脚本就能把项目拷过去、首次运行时建好 Python 环境(`scripts/setup_cloud.sh`:沿用镜像自带的 PyTorch,并编译 gsplat),再启动上面那条命令:

```bash
scripts/deploy_cloud.sh
```

训练服务器仍只监听 `127.0.0.1`,对外只有观看端的服务器,而且每个请求都必须带访问令牌。第一次运行时会生成一个,写进 `scripts/local.env` 的 `ACCESS_TOKEN`。浏览器只问一次,之后存在 Cookie 里;app 则发送 `Authorization: Bearer <令牌>`。这是单用户的一个令牌:同一时间仍然只有一次训练,拿到令牌的人能看到所有扫描。

`python3 scripts/synthetic_scan.py <地址>` 可以不用头显检查一台运行中的服务器:它把一次光线追踪合成的扫描送进同一条上传、转换、训练、帧流的链路,并报告收到了什么。

按这种方式在 AutoDL 的 RTX 3080 Ti 实例(中国西部)上运行,用上面的自检测得:

| | |
|---|---|
| 训练,80 张照片,3000 步,在实例本机自检 | 22 秒(每秒 116 步);151 帧全部送达 |
| 经过网关 | 令牌校验、登录页、帧流都正常;帧是边生成边到达的,没有被缓冲 |
| 从另一个大洲的电脑到该实例:往返延迟 | 210–240 毫秒;新建一个 HTTPS 连接要 0.65–0.9 秒 |
| 从实例下载 | 经网关 1.2 MB/s;实时帧流约 0.4 MB/s |
| 向实例上传 | 12–56 kB/s(同一台电脑向附近的服务器上传是 2.9 MB/s) |

上传速度决定了实例应该放在哪里:一次 105 张照片的扫描约 18 MB,按这个速度要 5 到 25 分钟。GPU 应该租在和头显同一个大洲。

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

## 目录结构

```text
server/
  live_server.py        训练循环、帧打包、推流、录制、HTTP API(运行在 GPU 机器上)
viewer/
  index.html, main.js   WebXR 网页:扫描、实时显示、回放、交互
  camtest.html          检查头显浏览器提供什么:AR 里的相机、深度
  vendor/               three.js r180 和 Spark 2.4.0,头显不依赖 CDN
scripts/                运行在中间那台电脑上的部分
  dev_proxy.py          提供观看页面、转发 /api、接收扫描、提供录像
  webxr_scan.py         照片和头部位姿 -> COLMAP 工作区 -> 上传 -> 启动训练
  quest_cameras.json    我们那台 Quest 3 的镜头标定
  deploy.sh, tunnel.sh  在 GPU 机器上启动服务;转发它的端口
  run_local.py          在同一台电脑上同时启动训练服务器和观看端
  always_on.py          在 Windows 上让 run_local.py --public 一直运行:登录时启动,崩溃后重启
  deploy_cloud.sh       把项目拷到云 GPU 实例并在那里以公网模式启动
  setup_cloud.sh        (在实例上运行)建立它的 Python 环境
  synthetic_scan.py     向运行中的服务器发送一次光线追踪合成的扫描:不用头显的自检
  app_check.py          在 Unity 编辑器里对着一台服务器运行头显 app 的渲染器
  config.sh             共用设置,从 local.env 读取(见 local.env.example)
  calibrate_scan.py     在一次录下的扫描上测量相机与位姿的时间差
  pull_capture.sh       把 OpenQuestCapture 的录制从头显拷出
  quest_to_colmap.py    OpenQuestCapture 录制 -> COLMAP 工作区
docs/
  pipeline.zh-CN.md     逐环节讲解整个流程
app/                    头显 app,一个 Unity 工程(进行中,见"头显 app"一节)
  Assets/Darkroom/      Splats.shader、SplatCloud.cs:绘制推流来的高斯,带排序
                        SplatLayer.cs、SplatComposite.shader:高斯画在较小的单独画布上,再叠到眼睛的画面上
                        LsplStream.cs:帧流;DarkroomViewer.cs:把它们接在一起
                        Scanner.cs:扫描(照片、头部轨迹以及它们的发送)
                        Headset.cs:地面高度追踪、高斯绘制大小、隐藏边界;Hud.cs:状态面板
                        Controls.cs:按键和渐变;Backdrop.shader:黑场
                        Panel.cs、Panel.shader:带背景的文字面板
                        Menu.cs:菜单、设置和询问;Settings.cs
  Assets/Editor/        ProjectSetup.cs:从命令行配置成 Quest 构建并打包
                        StreamCapture.cs:app_check.py 背后的命令行自检
                        PanelPreview.cs:不用头显生成面板的预览图
demo/                   演示视频是怎么做的:分镜、离线渲染、剪辑
```

运行项目不需要 `demo/`,说明见 [demo/README.md](demo/README.md)。

## 头显 app

`app/` 是头显的原生 app,用来取代头显上的网页。它能扫描,也能显示训练结果:跟随同一条帧流,解码同样的 16 字节高斯,用和 Spark 相同的投影方式绘制,并由一个 Burst 任务从后往前排序。开着透视时,它显示真实房间或者按真实大小立在原处的重建结果,两者不叠加。

| 按键 | 作用 |
|---|---|
| 扳机 | 开始扫描;再扣一次结束并开始训练 |
| B / Y | 在真实房间和重建结果之间切换,经过黑场渐变 |
| 按下摇杆 | 重置:停止训练,忘掉场景 |
| A / X | 收起状态面板,再按一次显示 |
| 菜单键(左手柄) | 打开和关闭菜单 |

**边走边补拍。** 扫描开始训练之后,你可以接着走进它没拍到的房间,什么键都不用按。从上一张照片的位置走出 0.15 米之后,只要头部所在的视角附近照片太少,app 就自己拍一张,最多每 450 毫秒一对,视野右下角会闪一下小标记。已有的每张照片(扫描时的和之后补的)离这个视角越近、朝向越一致,算得越多(0.3 米以外或朝向差 60 度以上不算),加在一起,所以起决定作用的是照片的密度:大约每走 0.15 米一张,和慢慢走着扫描时一样密。原地转头不拍:这样的照片看到了新方向,却没有可以判断远近的视差,用它们建出来的东西会悬在空中。每张照片连同它前后那一段头部轨迹发给服务器;服务器在这次扫描自己的坐标系里算出它的位姿,加进正在进行的训练。照片里还没建出来的地方,以及建错了的地方(隔着一堵还没建出来的墙看到的是后面那间房),沿视线生成新的高斯,距离由头显的两个相机量出来:把这张照片和另一个相机同一时刻拍的那张(相隔 6 厘米)对比;白墙量不出来,就取离它最近的、量得出来的边缘的距离。每多一张参加训练的照片,训练加长 60 步,并且分到的高斯是扫描里一张照片的一倍半,但不超过 2,000 个:设置 30 万、扫描里有 240 张照片参加训练时,每张 1,875 个。为新照片生成的高斯从起始学习率的 30% 开始、逐步降下来;原有的高斯保持它们已经降到的学习率,所以已经建好的部分和不加照片的训练一样稳,只有新的部分在成形。最后一张照片之后,训练再跑半个普通训练的长度。场景最多涨到设置值的四倍;再往后,新地方的高斯从全场最淡的那些里挪过来,所以走多远都一样,最后到的地方和最先扫的地方一样密。于是你走到哪里,场景就长到哪里,第一间房继续训练。在已经扫过的房间里看来看去几乎不会拍,站在一处不拍,怎么转头都不拍:要拍到一个地方,就在那里走动。训练结束之后同样可以:这次训练会接着跑。菜单里的"边走边补拍"可以关掉和打开,状态面板上有已加入的照片数。遇到还没有这项功能的旧服务器,app 会发现并且不发补拍照片。

菜单或询问开着的时候不拍照,关掉后的一秒多也不拍,扫描中和补拍时都一样:这时指着它的那只手举在相机前面,手柄会被拍进照片,进而被建进场景。

app 要说的话都显示在带深色背景的面板上,这样无论背后是真实房间、黑场还是高斯都看得清。状态面板显示正在做什么、做到哪一步。菜单里有按键能做的所有事,外加面前的桌面全息、连接检测和设置:训练步数、高斯上限、每次扫描的照片数、画面清晰度上限、是否显示帧率和耗时、中文或英文。右手柄射出一条线指向菜单,扣扳机选中;线没有指在任何一项上时,扣扳机什么也不选。

会结束一项任务的操作都不会一按就生效,因为扳机太容易误触。结束扫描、在有场景正在训练或显示时开始新扫描、重置、退出 app,都会先询问,弹出的面板和菜单一样、也只有这一种回答方式:用射线指向"确认"或"取消"再扣扳机。没有任何按键能直接回答,所以不看着按不出结果;十二秒不回答视为取消。扫描发送期间扳机不起作用。

app 启动后先检查连接,之后一直检查:它区分"完全没有网络"、"服务器不应答"和"访问令牌被拒",在状态面板上说明是哪一种、该怎么办,并且在没有可用服务器时不会开始扫描。

已在 Quest 3 上试过:按键的切换和上表一致,真实房间能透出来。开着透视并显示重建结果时,300,000 个高斯里有 180,000 个在视野内,保持每秒 72 帧,每帧 GPU 耗时 8.8 毫秒(最高 10.0)。网页端有的"用握把移动和缩放全息模型"这里还没有。

**扫描**发给服务器的内容和网页端一样,所以服务器用同样的办法把它变成训练场景:两个透视相机的照片,每个相机约每 450 毫秒一张(头转得比每秒 40 度快时不拍;站着不动、眼前这个视角已经拍过时也不拍,移动 0.1 米或转 10 度后再拍),以及每一帧的头部位姿。Unity 的 OpenXR Meta 包能给图像、内参和时间戳,但不给相机位姿,所以位姿仍然由头部轨迹加上 `scripts/quest_cameras.json` 里的镜头位置算出。app 把每张照片的内参随照片一起发送;头部位姿按 WebXR 的坐标轴发出,相对 Unity 翻转了 z。拍照不受链路快慢影响,照片在后台发送,每张最多试八次,失败后先停一下再试,所以链路断一阵子也不会丢照片。头部轨迹只发送每张照片前后的那一小段:一次十分钟的扫描如果发送全部位姿有好几兆,在慢链路上要传几分钟,这期间看起来什么都没发生。如果相机两秒半没有给出新画面(比如头显休眠之后),就重新启动相机。每拍一张照片,就在拍摄位置留下一个线框小棱锥,指向当时头部的朝向。**钉在房间上。** 头显的坐标系是它自己的,它会改:认出以前建过图的地方,或者把两张地图接起来(穿过一扇门的时候最常见),它报出的所有位置会一下子整体转一个角度、挪一段距离。按固定坐标画的场景就会在一帧之间歪到一边,此后补拍的照片也和扫描不在同一个坐标系里。所以开始扫描时 app 在原地建一个空间锚点(`Room.cs`),头显会让它一直对着真实房间里的同一点;发给服务器的头部位姿和画出来的场景都相对这个锚点。坐标系动了多少,日志里会写。app 上次启动之前训练的场景没有锚点,仍按头显的坐标系画。

状态面板浮在视野下方、眼睛前面,按 A 或 X 收起,再按一次显示;开始扫描时会自动显示。它不挂在手柄上:抬手去看它,手柄就进了照片。

用它做的头几次扫描,室外,Quest 3:31 秒 60 张照片,之后 63 秒 106 张。第二次训练 7000 步,在它的 14 个留出视角上达到 17.2 dB。后来一次 399 张照片的扫描训练 15,000 步,在 50 个留出视角上达到 29.8 dB。

"记下头部位姿"和"这个位姿所对应的时刻"之间的时间差,是在这次扫描上用 `scripts/calibrate_scan.py` 测的:它对每个候选值重建一遍,各训练 5000 步:

| 时间差 | -20 毫秒 | 0 | 15 | 30 | 45 | 60 | 80 |
|---|---|---|---|---|---|---|---|
| 留出视角 PSNR(dB) | 14.67 | 15.38 | 15.95 | 16.05 | 15.68 | 15.08 | 14.06 |

过这些点的抛物线在 26 毫秒附近取到最高,12 到 42 毫秒之间离最高点不超过 0.2 dB;app 取 27。每个候选值只训练 2000 步时形状相同,但 0 到 45 毫秒之间是平顶:模型还糊着的时候分不出"好位姿"和"还行的位姿"。那次扫描拍照时头部转速的中位数是每秒 34 度,而且基本朝一个方向转;时间差只在转速变化的地方才显现出来,所以来回转头的扫描能把它定得更准。还有一处是借来的:镜头位置用的是另一台 Quest 3 的,这一台自己报告的数值与之相差约一毫米、二十分之一度。

**PSNR 的量法随之改了。** 扫描里每八个时刻留出一个,两个相机在同一时刻拍的两张照片现在一起留出。以前,一张留出的照片在训练集里有它来自另一个相机、相距 6 厘米的"孪生"照片,而且训练过程中显示的数字只来自两个留出视角(现在仍然如此:那个数字是给人看着用的)。可以依据的数字是 `/api/status` 里的 `final`,在一次训练结束后对全部留出视角计算。在上面那次扫描上,旧量法得到 20.8 dB,新量法是 17.2。"实测数据"一节的数字是改动之前测的,对网页端的扫描同样偏高。

**保持帧率。** 画高斯的开销按像素算,随着场景训练、随着人走近物体而增长。每只眼睛按满分辨率(1680×1760)画时,那个 399 张照片的场景在视野内有 133,000 个高斯时每帧 GPU 要 25 到 33 毫秒,每秒 32 帧;155,000 个时要 76 到 92 毫秒。所以高斯的绘制大小会自动调节:连续 1.2 秒帧来得晚就降一档(100、85、70、60、50%),连续五秒 GPU 只用掉半帧左右的时间就升一档,不超过设置的上限。这是拿清晰度换流畅,而且只换重建画面的:高斯画在一张单独的画布上(双眼左右并排),再叠到眼睛的画面上,眼睛的画面始终是满分辨率,所以面板和文字在 50% 时和 100% 时一样清楚。(最初的做法是把整只眼睛的画面缩小,结果场景一重,菜单就看不清了。)在 100% 时这样绕一道不改变任何像素。另有两处节省不换任何东西:一个面片用四个顶点加六个索引,而不是六个顶点;完全在视野外的高斯在排序时就被留下,不再交给 GPU 逐个丢弃,在自检的视角里这是 114,000 个中的 62,000 个。`scripts/app_check.py` 把同一帧按两种方式各画一遍(再经单独画布画第三遍),只要有一个像素不同就判失败;剔除的第一版改变了其中 200,000 个像素,最多相差 30 级,原因是留下一部分高斯改变了排序键所覆盖的深度范围,从而改变了其余高斯的先后顺序。这两处在头显上到底省了多少还没有测。设置里的"测量绘制开销"会用三种画面大小、再用一半的高斯各画一遍,用来判断 GPU 的时间是花在填充像素上,还是花在计算每个高斯上。

透视来自 Unity 的 OpenXR Meta 包:相机上挂一个 AR Camera Manager,相机背景的 alpha 设为 0,并打开 OpenXR 功能 "Meta Quest: Camera (Passthrough)"、"Meta Quest: Session" 和 "Composition Layers Support"。少了最后一项,app 能运行,但房间一直是黑的:透视层根本没有被提交。另外打开了 "Meta Quest: Boundary Visibility",app 会请求头显隐藏游戏边界:它本来就是让人看着真实房间在里面走动的,游戏用的网格只会碍事。头显只在显示透视时才同意隐藏,这也包括只看重建结果的那个视图(一张黑幕挡住了房间):在那个视图里走动要小心。出于同样的原因,app 没有 "Made with Unity" 启动画面:它出现在透视之前,停留多久,边界就显示多久。头显自己的加载画面也设成了以真实房间为背景。

在 Quest 3 上(72 Hz,每只眼睛 1176×1232,即满分辨率的 0.7 倍,和网页端一致),从第一帧起跟随云实例上一次 5000 步的合成扫描训练:

| | |
|---|---|
| 整个训练过程的帧率 | 44 秒里每一秒都是 72 帧满帧;没有一帧超过 14 毫秒 |
| 每帧 GPU 耗时 | 视野内 24,500 个高斯时 1.7 毫秒;131,000 个时 10.9 毫秒(共持有 300,000 个) |
| 一帧新数据拷入并上传到 GPU | 300,000 个高斯时 0.9 毫秒 |
| 从开始排序到新顺序生效 | 两帧(28 毫秒) |

用数据线连着头显,从命令行构建并安装:

```bash
cp app/Assets/Resources/darkroom.example.json app/Assets/Resources/darkroom.json   # 然后填好
UNITY=/Applications/Unity/Hub/Editor/6000.6.9f1/Unity.app/Contents/MacOS/Unity
$UNITY -batchmode -projectPath app -buildTarget Android -quit -executeMethod Darkroom.EditorTools.ProjectSetup.Configure
$UNITY -batchmode -projectPath app -buildTarget Android -executeMethod Darkroom.EditorTools.ProjectSetup.BuildAndroid
adb install -r app/Build/darkroom.apk
```

第一条把工程配置成 Quest 构建(OpenXR、Vulkan、场景),只需要一次;第二条生成 APK,首次约三分钟,之后约二十秒。app 每秒把这些数字写一次日志:`adb logcat -s Unity | grep darkroom`。

`python3 scripts/app_check.py` 从命令行对着一台服务器运行它:训练一次合成扫描,跟随帧流,再把渲染结果和同一房间的光线追踪图比较。在 Apple M3 上跟随云实例的一次 3000 步训练:281,553 个高斯,其中约 115,000 个在视野内,排序 4.7 毫秒;这么大的一帧在工作线程上解压并应用需要 30 毫秒;墙面与光线追踪图的一致程度为 20.3 dB(服务器对同一模型自测的留出视角 PSNR 是 21.9 dB;如果场景被镜像,这个数会是 8.6)。

## API

训练服务器:

| 路由 | 作用 |
|---|---|
| `GET /api/status` | 状态、步数、高斯数量、loss,以及每一帧的历史记录 |
| `POST /api/start` | `{"scene": "...", "max_steps": 7000, "cap": 300000, "pace": false, "record": false}` |
| `POST /api/views` | `{"scene": "...", "views": [...]}`:给正在进行的训练(以 `"grow": true` 启动)追加带位姿的照片 |
| `POST /api/stop` | 停止当前训练 |
| `POST /api/reset` | 停止并丢弃这次训练,观看端不再有内容可显示 |
| `GET /api/stream?id=V` | 观看端 `V` 的帧流 |
| `POST /api/ack?id=V&run=R&seq=N` | 观看端 `V` 已画完第 `R` 次训练的第 `N` 帧 |
| `GET /api/recordings`、`GET /api/recording/NAME` | 已完成的录像;下载其中一段(支持 `Range`) |

`scripts/dev_proxy.py` 额外提供:

| 路由 | 作用 |
|---|---|
| `POST /scan/frame?id=&side=&n=&t=&w=&h=` | 一次扫描中的一张照片(请求体是 JPEG) |
| `POST /scan/finish?id=` | 头部位姿记录;随后开始转换、上传和训练(选项里 `"topup": true`:之后还会有照片) |
| `POST /scan/path?id=` | 这次扫描训练期间:一段头部轨迹 `{"poses": [...]}`。此后用 `/scan/frame` 发来的照片由它得到位姿并加入训练;回复已加入多少张 |
| `GET /scan/status`、`POST /scan/reset` | 这次扫描进行到哪一步;放弃它 |
| `GET /recordings/NAME.lspl` | 本地录像,用于回放 |
| `POST /mirror/frame` | 头显画面的一帧 JPEG;回复是否有人在看 |
| `GET /mirror/stream`, `GET /mirror/status` | 头显画面的 MJPEG 流;帧计数(请求它即算作在看) |
| `GET /mirror/lens?w=&h=` | 左侧透视相机在头上的位置和视场角 |
| `POST /login` | 设了访问令牌时:登录页的表单(`token=`),写入 Cookie |

设了 `ACCESS_TOKEN` 后,其余所有路由对不带令牌的请求一律回 401。

帧流和录像文件都是一串消息:四个字节 `LSPL`,小端 u32 的头部长度,JSON 头部,然后是 `bytes` 字节的数据。数据解压后是 16 列、每列 `gaussians` 个字节;把它们逐字节加到上一帧对应的行上(模 256),就得到新的一帧。`"pace": true` 会让训练等待观看端,保证每 20 步都实时显示,代价是训练时间大约变成三倍。

## 局限

- **没有用深度。** 扫描时读取头显的深度传感器,用来显示实时点云并作为训练的初始点,这部分代码已经写好但默认关闭(地址后加 `?depth` 可开启):请求深度传感会让我们这台头显的 AR 会话无法启动。目前训练从沿视线随机撒的点开始。
- **画质。** 扫描结果在 23 到 26 dB 之间:能认出来,近看文字可读,细节偏软。头部位姿直接使用追踪结果,没有做优化。
- **离 GPU 太远。** 我们的 GPU 在另一个大洲。照片要将近一分钟才能传过去,训练后期每秒只能回传一两帧。
- **只在一次会话内有效。** 一次扫描只在它所在的 AR 会话内自动对齐。退出再进入 AR 后需要手动对齐。
- 只在一台 Quest 3S 和一台 Quest 3 上运行过。

## 致谢

- [gsplat](https://github.com/nerfstudio-project/gsplat):可微分的高斯光栅化和致密化
- [Spark](https://github.com/sparkjsdev/spark):在 three.js 和 WebXR 中渲染高斯
- [three.js](https://threejs.org/)
- [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture):第一条跑通的流程就建立在它的录制数据和镜头位姿约定之上

本仓库中的全部代码都是在黑客松期间编写的。早期测试用到了 GPU 机器上已有的 gsplat 安装和三个比赛前用手机拍摄的测试场景,两者都不在本仓库中。

## 第三方代码

`viewer/vendor/` 中打包的 three.js r180 和 Spark 2.4.0 保留各自的 MIT 许可证。
