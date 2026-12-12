# Darkroom

[English](README.md) | 简体中文

用 Meta Quest 3 扫描你所在的房间,然后看着它的 3D Gaussian Splatting 重建在你周围原位、按真实大小一点点成形。接着往前走,场景跟着你走到的地方长大。

扣下扳机,四处看看。头显通过透视相机拍照,并记下每张照片拍摄时头部的位置。一台带 GPU 的电脑开始训练,每 20 步把高斯传回头显:一团模糊的光斑出现在真实的桌子、椅子和墙所在的位置,然后逐渐变清晰。真实房间被压成黑色,所以你身处其中的,只是模型到目前为止学到的东西。按下 B 键,真实房间回到原处,可以对照着看。

扫描开始训练之后,你可以走出它拍到的房间,什么键都不用按。哪里照片太少,app 就自己拍;新照片直接加入正在进行的训练,下一间房从雾里长出来,第一间房继续变清晰。

计算机视觉课程项目,由 Yann 和 Zidong 完成。

## 为什么做这个

3D Gaussian Splatting 通常是个黑盒:上传照片,等待,得到一个场景。但最有意思的其实是优化过程本身。几万个模糊的小团块不断移动、分裂、变锐利,直到同时与每一张照片吻合。Darkroom 把这个过程放到房间尺度上,放在扫描者本人周围,让它在发生的时候就能被看到。

## 工作原理

```text
Quest 3: app/ 里的原生 app (Unity)            一台带 NVIDIA 显卡的电脑
  两个透视相机的照片,                   ──►  scripts/dev_proxy.py: 位姿 -> 训练场景,立刻开始
  以及每张照片拍摄时头部的位置                server/live_server.py: 用 gsplat (MCMC) 训练
  在房间原位画出高斯                    ◄──  每 20 步: 全部高斯,只传差值
                                              scripts/refine.py: 同时由 COLMAP 校正位姿
```

**扫描。** app 大约每 450 毫秒用两个透视相机各拍一张;头转得比每秒 40 度快时不拍,已经拍过的视角不再拍。同时每一帧记录一次头部位姿。

**从照片到训练场景,不用等。** `scripts/webxr_scan.py` 为每张照片算出相机位姿:照片时间戳那一刻的头部位姿,再结合该相机的镜头位置和内参。这些标定数据是头显自己报告的:app 从它所在的那台头显上读出来,随每张照片发送(`scripts/quest_cameras.json` 是我们那台的,给不带这些数据的发送方用)。结果写成 COLMAP 工作区,训练就从它开始。从扫描结束到第一批高斯出现,中间不跑运动恢复结构(SfM)。

**原位出现,不需要对齐。** 位姿来自之后用于显示的同一套追踪,所以训练出的高斯本来就在观看端的坐标系里。它们出现在真实物体所在的位置,大小也是真实的。头显有时会整体移动自己的坐标系(认出一个去过的地方,或把两张地图接起来时),所以开始扫描时建一个空间锚点,把场景固定在真实房间上。

**训练。** `server/live_server.py` 是一个精简的 [gsplat](https://github.com/nerfstudio-project/gsplat) 训练循环。MCMC 致密化策略把高斯数量控制在上限以内(默认 30 万),这是一体机头显画得动的量。

**推流。** 每 20 步,服务器在 GPU 上把全部高斯打包成每个 16 字节。真正传输的是和上一帧的差值,按列排列后压缩,约为原始大小的三分之一。观看端每画完一帧确认一次,服务器只让大约一秒的帧在路上,所以慢链路上看到的是更少但更新的帧,而不是越落越远。

**边走边补拍。** 扫描之后拍的照片,连同它前后那一小段头部轨迹一起发给服务器,在扫描自己的坐标系里得到位姿,加入正在进行的训练,训练相应加长 60 步。照片看到的地方还没建出来时,沿它的视线生成新的高斯:几米以内用头显深度传感器在那里量到的距离(随照片一起发来),更远的用头显的两个相机互相量出来。远到两个相机也分不出的(大约 20 米以外),放在 30 米处。一个地方是靠在里面走动拍下来的:大约每走 0.15 米一张,原地转头不拍。

**高斯不比场景用得上的多。** 高斯多过场景用得上的数量时,走过几个房间的训练两次化成了雾:策略不断把实心的高斯对半分,好给淡掉的腾位置。所以近乎透明的高斯占到一半时不再新增,每次最多搬动在用高斯的二十分之一,新照片先用已经淡掉的高斯。

**位姿和亮度跟着场景一起学。** 头显的追踪在一路走下来的过程中会漂,相机每张照片的曝光也各不相同。扫描的每个时刻有一个小的相机修正,每张照片每个颜色有一个增益和一个偏移,都和高斯从同一个损失里学。右相机相对左相机的安装位置也这样学:在我们那台头显上,它和头显自己报的值最多差十分之一度,戴得越久差得越少。

**同时根据照片校正位姿。** 照片自己比头显更清楚它是从哪里拍的。照片上传的同时,[COLMAP](https://github.com/colmap/colmap) 提取特征,并把每张照片和头显位姿说的"附近的照片"匹配;扫描开始训练后,它用这些位姿三角化出点、做平差(两个相机当作一个固定的双目架,`scripts/refine.py`)。第一次的结果,场景刚开始成形,训练整个拿来用。之后训练自己已经稳定下来的相机不动,只从 COLMAP 取"其余每台相机(之后补拍的、留出来测量用的)相对它前后那些相机在哪里":长距离行走时 COLMAP 算出的整体形状和头显的相差几厘米,每次重算还不一样,正在训练的场景跟不上这种整体挪动。边走边补时,每多出五分之一再算一次。训练不等这些;电脑上没有 COLMAP 时,照旧按头显的位姿训练。同一次校正还量得出照片的时间戳和实际拍摄时刻差多少,这个数换一台头显不一定相同:差到 8 毫秒以上时,之后的照片按修正后的时刻取位姿。

各部分的细节:

- [docs/headset-app.zh-CN.md](docs/headset-app.zh-CN.md):头显 app,在它上面测到的数字,以及每个做法的原因
- [docs/pipeline.zh-CN.md](docs/pipeline.zh-CN.md):从一张照片到一帧高斯,逐环节讲解
- [docs/api.zh-CN.md](docs/api.zh-CN.md):两个服务的接口和帧格式
- [docs/deployment.zh-CN.md](docs/deployment.zh-CN.md):让后端一直在线,放在自己的电脑上或租来的实例上
- [docs/web-viewer.zh-CN.md](docs/web-viewer.zh-CN.md):项目最初的 WebXR 网页版
- [docs/online-reconstruction-plan.zh-CN.md](docs/online-reconstruction-plan.zh-CN.md):边走边补拍的设计,以及每个数字背后的实验
- [docs/development-history.zh-CN.md](docs/development-history.zh-CN.md):项目的开发历程和遇到的困难

## 头显里的操作

| 按键 | 作用 |
|---|---|
| 扳机 | 开始扫描;再扣一次结束并开始训练 |
| B / Y | 在真实房间和重建结果之间切换,经过黑场渐变 |
| 按下摇杆 | 重置:停止训练,忘掉场景 |
| A / X | 收起状态面板,再按一次显示 |
| 菜单键(左手柄) | 打开和关闭菜单 |

状态面板浮在视野下方,显示正在做什么、做到哪一步。菜单里有按键能做的全部操作、放在面前桌面上的全息缩小版、连接检查和设置:训练步数、高斯上限、一次扫描最多多少张照片、画面最高多清晰、中文或英文。会结束任务的操作都不是一按就生效:结束扫描、重新开始、重置、退出,都先询问。

## 实测数据

都在 Quest 3 上。扫描里每八个时刻留出一个不参加训练,两个相机的照片一起留出;数字是训练结束时对全部留出照片算的。

| | |
|---|---|
| 头显里的绘制 | 持有 30 万个高斯、18 万个在视野内时每秒 72 帧;每帧 GPU 8.8 毫秒 |
| 一次 399 张照片的扫描,15,000 步 | 50 个留出视角上 29.8 dB |
| 一条楼道,扫描后接着走:567 张照片,其中 391 张是路上补拍的 | 35,460 步,125,410 个高斯,72 个留出视角上 26.9 dB |
| 一套有几个房间的住处,扫描后接着走:790 张照片,其中 662 张是补拍的 | 49,680 步,295,630 个高斯,23.2 dB;每张留出照片先和场景对齐再量是 25.6 dB |
| 室内走了 25 分钟,边走边训练,带深度传感器(app 2.1,2026 年 12 月 12 日):1,501 张照片,其中 1,319 张是补拍的 | 48 分钟 76,240 步,470,442 个高斯,188 个留出视角上 25.1 dB;先对齐再量是 28.6 dB;头显里大部分时间每秒 72 帧,最低 49 |
| 一次 242 张照片的扫描重放,同时根据照片校正位姿 | 32 个留出视角上 26.4 dB,不校正 23.7 dB;每张先对齐再量,两者都是 30.4 dB |
| 同一次扫描,头显位姿人为随机加上 1° 和 2 厘米的误差 | 23.9 dB,不校正 21.3 dB;每张先对齐再量 29.5 dB,不校正 27.3 dB |
| 那次 25 分钟的行走按实际节奏重放,同时校正位姿 | 188 个留出视角上 25.8 dB,不校正 24.8 dB;每张先对齐再量 28.5 和 28.6 dB;训练 53 分钟,不校正 51 分钟 |
| 在 RTX 4060 笔记本显卡(8 GB)上训练 | 上面两次行走每秒 23 到 25 步;40 张照片的合成扫描每秒 42 步 |
| 传输的一帧 | 原始大小的 30% 到 43% |

前两次行走是重放:把头显上一次真实行走的照片,按当时拍摄的节奏重新交给训练器(`POST /scan/again`),用的是现在的设置。第三次是头显和笔记本当晚实际跑出来的。最后三行也是重放。扫描的那两行是四倍速、训练量是 app 的四分之一,数字只能互相比,不能和上面几行比;行走的那一行是按实际节奏、app 的训练量。

## 运行方法

两样东西:后端,跑在一台带 NVIDIA 显卡的电脑上;app,装在 Quest 3 上。app 构建时不认识任何电脑:它通过看电脑上显示的二维码绑定到那台电脑,以后在菜单里用同样的办法换绑到另一台。

**Windows 上的快捷办法。** `darkroom-backend.exe` 把后端做成了一个程序(`launcher/`;由 GitHub 工作流构建,每个版本的 Release 里和 `darkroom.apk` 放在一起)。在带 NVIDIA 显卡的电脑上双击它:第一次会下载它自己的 Python 环境、PyTorch 和 gsplat(下载约 3 GB,占用约 6 GB,放在 `%LOCALAPPDATA%\Darkroom`),以及 COLMAP(120 MB);之后它启动两个服务并保持运行,带你用自己的账号配置 [Tailscale Funnel](https://tailscale.com/kb/1223/funnel),检查地址能从外部连通,并在"绑定头显"里显示配对二维码。给头显装上 `darkroom.apk`,打开,看向二维码即可。

**手动搭后端。** 已在 Windows 11 + RTX 4060 笔记本显卡上跑通。gsplat 有 Python 3.10、PyTorch 2.4 的 Windows 预编译包,不需要编译:

```bash
conda create -n darkroom python=3.10
conda activate darkroom
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl
pip install "numpy<2" opencv-python scikit-learn imageio tqdm pillow git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
```

`fused-ssim` 可以不装:没有它时服务器用 PyTorch 写的同一个 SSIM。[COLMAP](https://github.com/colmap/colmap/releases) 也可以不装(试过的是 4.2.1,不带 CUDA 的版本就够):`colmap` 在 `PATH` 上,或者 `DARKROOM_COLMAP` 指向这个程序时,扫描在训练的同时根据照片校正位姿;没有它,就按头显的位姿训练。然后启动两个服务,并用 [Tailscale Funnel](https://tailscale.com/kb/1223/funnel) 给它们一个头显在任何网络下都能访问的地址:

```bash
python scripts/run_local.py --public      # 在 6006 端口提供普通 HTTP,要求访问令牌
```

```bash
tailscale funnel --bg 6006                # 给这个端口一个固定的 HTTPS 地址
```

第一次运行会生成一个访问令牌,写进 `scripts/local.env` 的 `ACCESS_TOKEN`;`tailscale funnel status` 显示地址。每个请求都必须带令牌。一个令牌对应一个用户:同一时间只有一个训练,拿到令牌的人能看到所有扫描。其余的在 [docs/deployment.zh-CN.md](docs/deployment.zh-CN.md):每次登录自动启动、崩溃后重启、自己取新提交,以及改放在租来的 GPU 实例上。

不用头显检查一个运行中的后端:向它发送一次光线追踪合成的扫描,走的是同样的上传、转换、训练和帧流:

```bash
ACCESS_TOKEN=... python3 scripts/synthetic_scan.py https://<它的地址>
```

**app。** 需要 Unity 6000.7.0f1,头显开着开发者模式并用数据线连上(下面是 macOS 上编辑器的路径;Windows 上是 `C:\Program Files\Unity\Hub\Editor\6000.7.0f1\Editor\Unity.exe`):

```bash
UNITY=/Applications/Unity/Hub/Editor/6000.7.0f1/Unity.app/Contents/MacOS/Unity
$UNITY -batchmode -projectPath app -buildTarget Android -quit -executeMethod Darkroom.EditorTools.ProjectSetup.Configure
$UNITY -batchmode -projectPath app -buildTarget Android -executeMethod Darkroom.EditorTools.ProjectSetup.BuildAndroid
adb install -r app/Build/darkroom.apk
```

第一条 Unity 命令把工程配置成 Quest 构建(OpenXR、Vulkan、场景),只需要一次;第二条打出 APK。APK 里不带任何地址和令牌:第一次打开时它用头显的左相机找配对二维码,读到后记住;菜单里的"电脑"可以重新找一个。手动启动的后端用 `python scripts/pair_code.py` 显示二维码(需要 `pip install segno`)。app 每秒记一次它的数字:`adb logcat -s Unity | grep darkroom`。

**你自己的地址和令牌不进 git。** `scripts/local.env` 和 `app/darkroom.json`(只给 Unity 编辑器用的服务器地址,编辑器里没有相机可以扫码)都不被跟踪。配对二维码里也有令牌:不要把它的照片发到网上。在要推送的克隆里,打开那个拒绝带着它们推送的钩子:

```bash
git config core.hooksPath scripts/hooks
```

## 目录结构

```text
app/                    头显 app,一个 Unity 工程
  Assets/Darkroom/      Scanner.cs:扫描,以及行走时补拍的照片
                        Depth.cs、DepthRead.shader:深度传感器量到的东西,随每张照片发出
                        LensPose.cs:每个相机在这台头显里的位置
                        Pairing.cs:头显和哪台电脑配合,从二维码里读
                        HeadTrack.cs:照片那一刻头在哪里
                        Room.cs:把场景固定在房间上的空间锚点
                        LsplStream.cs:帧流;ServerStatus.cs:训练的状态
                        SplatCloud.cs、Splats.shader:绘制推流来的高斯,带排序
                        SplatLayer.cs、SplatComposite.shader:高斯画在较小的单独画布上,再叠到眼睛的画面上
                        DarkroomViewer.cs:把它们接在一起
                        Headset.cs:地面高度追踪、高斯绘制大小、隐藏边界
                        Controls.cs:按键和渐变;Backdrop.shader:黑场
                        Hud.cs:状态面板;Menu.cs:菜单、设置和询问;Settings.cs
                        Panel.cs、Panel.shader:带背景的文字面板
  Assets/Plugins/       zxing.dll:读二维码的 ZXing.Net
  Assets/Editor/        ProjectSetup.cs:从命令行配置成 Quest 构建并打包
                        PairingCheck.cs:不用头显检查二维码识别
                        StreamCapture.cs:app_check.py 背后的命令行自检
                        PanelPreview.cs:不用头显生成面板的预览图
launcher/
  darkroom_backend.py   把后端做成一个 Windows 程序:环境、服务、Tailscale、配对二维码
server/
  live_server.py        训练循环、帧打包、推流、录制、HTTP API
  growth.py             边训练边长大的场景:不需要 GPU 的部分
scripts/
  dev_proxy.py          接收扫描、转发 /api、检查访问令牌、提供网页版
  webxr_scan.py         照片和头部位姿 -> COLMAP 工作区 -> 启动训练
  refine.py             训练的同时,由 COLMAP 根据照片校正扫描的位姿
  quest_cameras.json    我们那台 Quest 3 的镜头标定,给没带标定的照片用
  run_local.py          在同一台电脑上启动两个服务
  always_on.py          在 Windows 上让 run_local.py --public 一直运行并保持最新
  pair_code.py          头显绑定电脑用的二维码
  synthetic_scan.py     向运行中的服务器发送一次光线追踪合成的扫描:不用头显的自检
  growth_check.py       growth.py 的检查,任何装了 numpy 的电脑都能跑
  app_check.py          在 Unity 编辑器里对着一台服务器运行 app 的渲染器
  pose_check.py         把一次扫描的位姿和照片画面本身(特征匹配)对照
  calibrate_scan.py     在一次录下的扫描上测量相机与位姿的时间差
  deploy_cloud.sh, setup_cloud.sh    把后端放到云 GPU 实例上
  deploy.sh, tunnel.sh, config.sh    网页版经 SSH 使用另一台 GPU 机器时的配置
  pull_capture.sh, quest_to_colmap.py    OpenQuestCapture 录制 -> COLMAP 工作区
  local.env.example     复制成 local.env:你自己的地址和访问令牌(不被跟踪)
  hooks/pre-push        拒绝带着你的地址或令牌的推送
viewer/                 项目最初的 WebXR 网页版(docs/web-viewer.zh-CN.md)
  vendor/               three.js r180 和 Spark 2.4.0
docs/                   见"工作原理"
demo/                   演示素材是怎么做的:离线渲染、镜头、剪辑
```

运行项目不需要 `demo/`,说明见 [demo/README.md](demo/README.md)。

## 局限

- **画质。** 走过几个房间的场景在留出照片上是 23 到 27 dB:能认出来,细节偏软。位姿和亮度的学习大约值其中 0.6 dB。根据照片校正位姿,在我们这台头显上把相机放对了,场景的清晰度没有变,因为那部分误差已经被学习吸收。留出照片和场景对齐之后还差的那部分,大半是它自己的曝光;其余的糊来自哪里还没有找到。
- **漂移。** 相隔几秒拍的两张照片,位姿和画面相差 0.6 度;相隔八分钟的相差 1.2 度。一次 25 分钟的行走上,头显给的相机位置和 COLMAP 算出的整体形状相差中位数 2 到 3 厘米,最差的十分之一 4 到 5 厘米。场景留在头显的坐标里。
- **根据照片的校正只在重放里跑过。** 它跑的是保留下来的扫描重新交给训练器,没有在头显实时扫描时跑过;Darkroom Backend 2.1 里也没有它。"追踪比我们这台差的头显"只是人为造的:把一次保留的扫描的位姿弄坏。
- **电脑慢,场景就稀。** 一张新照片分到多少起始高斯,取决于它到达时场景已经长到多大,而这取决于训练跑得多快。同一次行走,处理器被别的事占着的时候,最后的高斯少了四分之一,结果低 0.35 dB。
- **只在一次运行内有效。** 场景只在 app 运行期间固定在房间上。退出再进来,头显的坐标系就是新的。
- **室外。** 重放过一次室外的行走:留出照片 19.0 dB,同样的训练量下楼道是 27.5、大厅是 23.3(三者都只训练了 app 实际设置的四分之一)。大半是天空和云的照片、逆光的树冠最差,14 到 16 dB,而且把这样的照片先和场景对齐再量也没有用:会动的云、细碎的枝叶、无穷远的天空,场景本身建不出来。这需要给天空单独一层,目前没有。
- **单用户。** 一个访问令牌,同一时间一个训练。
- **深度传感器信到多远,是个初值。** 服务器在 4 米以内用传感器的距离,更远的用两个相机量。在头显上,传感器和第三种量法在 3 米以内相差 1% 到 2%;更远处的点太少,说明不了什么。传感器带来的好处在数字上看不出来:那次 25 分钟的行走当作没带深度重放,是 24.8 dB,带深度也是 24.8 dB。
- 只在一台 Quest 3 上运行过;之前的网页版还在一台 Quest 3S 上运行过。"照片是在时间戳之前 16 毫秒拍的"和两个相机之间的夹角,都是在这一台上量的;每次由 COLMAP 校正的扫描都会重新量这两样。

## 致谢

- [gsplat](https://github.com/nerfstudio-project/gsplat):可微分的高斯光栅化和致密化
- [Spark](https://github.com/sparkjsdev/spark):在 three.js 和 WebXR 中渲染高斯,以及它的 16 字节格式
- [three.js](https://threejs.org/)
- [COLMAP](https://github.com/colmap/colmap):在扫描训练的同时,根据照片校正头显给的位姿
- [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture):第一条跑通的流程就建立在它的录制数据和镜头位姿约定之上

早期测试用到了一台 GPU 机器上已有的 gsplat 安装和三个用手机拍摄的测试场景,两者都不在本仓库中。

## 第三方代码

[第三方声明](THIRD_PARTY_NOTICES.md)列出了随浏览器客户端分发的库、打包依赖和改编代码的许可证及版权声明。
