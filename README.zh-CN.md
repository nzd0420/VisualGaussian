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
```

**扫描。** app 大约每 450 毫秒用两个透视相机各拍一张;头转得比每秒 40 度快时不拍,已经拍过的视角不再拍。同时每一帧记录一次头部位姿。

**从照片到训练场景,不用等。** `scripts/webxr_scan.py` 为每张照片算出相机位姿:照片时间戳那一刻的头部位姿,再结合该相机的镜头位置和内参。这些标定数据是头显自己报告的:app 从它所在的那台头显上读出来,随每张照片发送(`scripts/quest_cameras.json` 是我们那台的,给不带这些数据的发送方用)。结果写成 COLMAP 工作区,训练就从它开始。从扫描结束到第一批高斯出现,中间不跑运动恢复结构(SfM)。

**原位出现,不需要对齐。** 位姿来自之后用于显示的同一套追踪,所以训练出的高斯本来就在观看端的坐标系里。它们出现在真实物体所在的位置,大小也是真实的。头显有时会整体移动自己的坐标系(认出一个去过的地方,或把两张地图接起来时),所以开始扫描时建一个空间锚点,把场景固定在真实房间上。

**训练。** `server/live_server.py` 是一个精简的 [gsplat](https://github.com/nerfstudio-project/gsplat) 训练循环。MCMC 致密化策略让一次扫描最多有 30 万个高斯(默认值),这是一体机头显画得动的量;扫描之后接着走,额度按补拍的照片数增加。

**推流。** 每 20 步,服务器在 GPU 上把全部高斯打包成每个 16 字节。真正传输的是和上一帧的差值,按列排列后压缩,约为原始大小的三分之一。观看端每画完一帧确认一次,服务器只让大约一秒的帧在路上,所以慢链路上看到的是更少但更新的帧,而不是越落越远。

**边走边补拍。** 扫描之后拍的照片,连同它前后那一小段头部轨迹一起发给服务器,在扫描自己的坐标系里得到位姿,加入正在进行的训练,训练相应加长 60 步。照片看到的地方还没建出来时,沿它的视线生成新的高斯:几米以内用头显深度传感器在那里量到的距离(随照片一起发来),更远的用头显的两个相机互相量出来。远到两个相机也分不出的(大约 20 米以外),放在 30 米处。一个地方是靠在里面走动拍下来的:大约每走 0.15 米一张,原地转头不拍。

**场景用得上多少高斯,就有多少。** 策略每次新增二十分之一,加到照片给的额度为止:扫描本身 30 万,之后每张补拍的照片最多再给 2,000,此外没有固定的上限。淡掉的高斯直接从场景里删除,所以场上有多少就是在用多少。gsplat 原本的做法是把淡掉的搬到实心高斯旁边、把那个实心的对半分;高斯多过场景用得上的数量时,走过几个房间的训练两次这样化成了雾。另外,每个高斯为自己的不透明度和大小付的代价(没用的高斯就是靠它淡掉的)不再随高斯总数变;gsplat 的算法是总数越少、每个付得越多。2026 年 12 月 13 日之前的做法是淡掉的留在原地、近乎透明的占到一半就不再新增:长距离行走时场景在几千步后就停止增长,而且越往后,已有的高斯里真正在用的越少。

**位姿和亮度跟着场景一起学。** 头显的追踪在一路走下来的过程中会漂,相机每张照片的曝光也各不相同。扫描的每个时刻有一个小的相机修正,每张照片每个颜色有一个增益和一个偏移,都和高斯从同一个损失里学。右相机相对左相机的安装位置也这样学:在我们那台头显上,它和头显自己报的值最多差十分之一度,戴得越久差得越少。

**根据照片校正位姿:试过,拿掉了。** 有一天的时间,[COLMAP](https://github.com/colmap/colmap) 在训练旁边运行,把根据照片本身算出的相机交给正在进行的训练。在我们这台头显上,它让相机更接近照片实际拍摄的位置,而场景的清晰度和上面的学习已经做到的一样(242 张照片的扫描 30.4 dB 对 30.4 dB,25 分钟的行走 28.5 dB 对 28.6 dB,都是每张留出照片先和场景对齐再量)。它只对一次人为弄坏位姿的扫描有用(每个时刻随机加 1° 和 2 厘米),而头显扫出来的数据里没有出现过这种情况。所以它不在现在运行的系统里;量到的数字见 [docs/pipeline.zh-CN.md](docs/pipeline.zh-CN.md)。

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

## 电脑上的面板

后端有一个自己的页面:在 Darkroom Backend 的窗口里点"打开面板",或者在运行服务的那台电脑上打开 `http://localhost:6006/dashboard.html`。

![一次合成的两个房间的扫描正在训练时的面板](docs/dashboard.jpg)

(图里是 `scripts/synthetic_scan.py` 像头显一样发来的一次合成扫描,两个房间,正走进第二个房间。日志里的三行是手动发的:模拟的头显没有自己的日志。)

- **头显正在做什么:** 根据它发来的请求判断:正在扫描、扫描暂停、扫描已交给电脑、边走边补拍、正在看场景、空闲,或者没有连接。同时显示刚到的照片和 app 自己的日志。
- **训练中的场景:** 三维显示,用的是头显收到的同一条帧流:可以自由转动,可以从上往下看(天花板被切掉),也可以跟着头显的视角看。每张照片的拍摄位置、走过的路线、头显此刻所在的位置都画在里面。
- **训练的各项数字:** 步数、高斯数量、速度、留出照片的 PSNR 随训练的变化(扫描时拍的和之后补拍的分开),以及训练结束时的结果。中英文可切换。

它和训练用的是同一块显卡,所以画得很省:场景最多一秒更新一帧,没有变化就不重画。一次 242 张照片的扫描,全程开着面板重放:留出照片 23.7 dB,每张先对齐再量 30.4 dB,353,300 个高斯;不开面板是 23.9、30.5 和 354,507,差别和两次重放之间本来的波动一样大。

## 实测数据

都在 Quest 3 上。扫描里每八个时刻留出一个不参加训练,两个相机的照片一起留出;数字是训练结束时对全部留出照片算的。

| | |
|---|---|
| 头显里的绘制 | 持有 30 万个高斯、18 万个在视野内时每秒 72 帧;每帧 GPU 8.8 毫秒 |
| 一次 399 张照片的扫描,15,000 步 | 50 个留出视角上 29.8 dB |
| 一条楼道,扫描后接着走:567 张照片,其中 391 张是路上补拍的 | 35,460 步,125,410 个高斯,72 个留出视角上 26.9 dB |
| 一套有几个房间的住处,扫描后接着走:790 张照片,其中 662 张是补拍的 | 49,680 步,295,630 个高斯,23.2 dB;每张留出照片先和场景对齐再量是 25.6 dB |
| 室内走了 25 分钟,边走边训练,带深度传感器(app 2.1,2026 年 12 月 12 日):1,501 张照片,其中 1,319 张是补拍的 | 48 分钟 76,240 步,470,442 个高斯,188 个留出视角上 25.1 dB;先对齐再量是 28.6 dB;头显里大部分时间每秒 72 帧,最低 49 |
| 那次 25 分钟的行走按实际节奏重放 | 51 分钟里 84,240 步,458,613 个高斯,188 个留出视角上 24.8 dB;每张先对齐再量 28.6 dB |
| 在 RTX 4060 笔记本显卡(8 GB)上训练 | 上面两次行走每秒 23 到 25 步;40 张照片的合成扫描每秒 42 步 |
| 传输的一帧 | 原始大小的 30% 到 43% |

前两次行走是重放:把头显上一次真实行走的照片,按当时拍摄的节奏重新交给训练器(`POST /scan/again`),用的是 2026 年 12 月 12 日时的设置。第三次是头显和笔记本当晚实际跑出来的。最后三行也是重放。扫描的那两行是四倍速、训练量是 app 的四分之一,数字只能互相比,不能和上面几行比;行走的那一行是按实际节奏、app 的训练量。

以上都是 2026 年 12 月 13 日之前量的。那天改了"一个场景有多少高斯"的规则(见上面"场景用得上多少高斯,就有多少")。六次保留的扫描在改动前后各重放一遍(四倍速、四分之一的训练量;留出照片每张先和场景对齐再量,高斯数是结束时的):

| | 改动前 | 改动后 |
|---|---|---|
| 242 张照片的扫描 | 30.4 dB,35.4 万个高斯 | 30.1 dB,25.2 万 |
| 304 张照片的扫描 | 29.6 dB,37.0 万 | 29.3 dB,24.3 万 |
| 一套有几个房间的住处,790 张 | 25.1 dB,16.9 万 | 25.4 dB,40.4 万 |
| 一次 11 分钟的室内行走,1,032 张 | 27.2 dB,16.4 万 | 28.7 dB,36.6 万 |
| 那次 25 分钟的行走,1,501 张 | 28.1 dB,18.5 万 | 29.7 dB,50.4 万 |
| 一次室外的行走,1,380 张 | 21.2 dB,51.0 万 | 21.6 dB,78.4 万 |

改动前这些高斯里有一半到四分之三近乎透明,改动后约六分之一。几次行走的训练时间多了 15% 到 37%。两次扫描低的 0.3 dB 来自重放的训练量太少:按 app 自己的训练量,242 张的那次扫描改动前是 30.9 dB,改动后是 30.8 dB。

长距离行走在 app 自己的训练量下,提升比四分之一训练量时更大,代价也更大。那次 25 分钟的行走按实际节奏重放(同上表那一行):每张留出照片先对齐再量是 31.2 dB,改动前是 28.6;按给定位姿量是 25.3 dB,改动前是 24.8。结束时 772,877 个高斯,途中最多到过 1,175,943 个;84,240 步用了 93 分钟,改动前是 51 分钟。每种各跑一次;其余的见 [docs/pipeline.zh-CN.md](docs/pipeline.zh-CN.md)。

## 运行方法

两样东西:后端,跑在一台带 NVIDIA 显卡的电脑上;app,装在 Quest 3 上。app 构建时不认识任何电脑:它通过看电脑上显示的二维码绑定到那台电脑,以后在菜单里用同样的办法换绑到另一台。

**Windows 上的快捷办法。** `darkroom-backend.exe` 把后端做成了一个程序(`launcher/`;由 GitHub 工作流构建,每个版本的 Release 里和 `darkroom.apk` 放在一起)。在带 NVIDIA 显卡的电脑上双击它:第一次会下载它自己的 Python 环境、PyTorch 和 gsplat(下载约 3 GB,占用约 6 GB,放在 `%LOCALAPPDATA%\Darkroom`);之后它启动两个服务并保持运行,带你用自己的账号配置 [Tailscale Funnel](https://tailscale.com/kb/1223/funnel),检查地址能从外部连通,并在"绑定头显"里显示配对二维码。给头显装上 `darkroom.apk`,打开,看向二维码即可。

**手动搭后端。** 已在 Windows 11 + RTX 4060 笔记本显卡上跑通。gsplat 有 Python 3.10、PyTorch 2.4 的 Windows 预编译包,不需要编译:

```bash
conda create -n darkroom python=3.10
conda activate darkroom
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl
pip install "numpy<2" opencv-python scikit-learn imageio tqdm pillow git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
```

`fused-ssim` 可以不装:没有它时服务器用 PyTorch 写的同一个 SSIM。然后启动两个服务,并用 [Tailscale Funnel](https://tailscale.com/kb/1223/funnel) 给它们一个头显在任何网络下都能访问的地址:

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

第一条 Unity 命令把工程配置成 Quest 构建(OpenXR、Vulkan、场景),只需要一次;第二条打出 APK。APK 里不带任何地址和令牌:第一次打开时它用头显的左相机找配对二维码,读到后记住;菜单里的"电脑"可以重新找一个。手动启动的后端用 `python scripts/pair_code.py` 显示二维码(需要 `pip install segno`);后端自己的面板在 `http://localhost:6006/dashboard.html`,第一次打开要输一次令牌。app 每秒记一次它的数字:`adb logcat -s Unity | grep darkroom`。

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
                        Resources/SplatProject.compute:每个高斯落在哪,每帧算一次
                        SplatLayer.cs、SplatComposite.shader:高斯画在较小的单独画布上,再叠到眼睛的画面上
                        DarkroomViewer.cs:把它们接在一起
                        Headset.cs:地面高度追踪、高斯绘制大小、隐藏边界、GPU 档位
                        Controls.cs:按键和渐变;Backdrop.shader:黑场
                        Hud.cs:状态面板;Menu.cs:菜单、设置和询问;Settings.cs
                        Panel.cs、Panel.shader:带背景的文字面板
  Assets/Darkroom/Icon/ app 的图标(Android 要的几层);launcher/make_icon.py 画出来的
  Assets/Plugins/       zxing.dll:读二维码的 ZXing.Net
  Assets/Editor/        ProjectSetup.cs:从命令行配置成 Quest 构建并打包
                        PairingCheck.cs:不用头显检查二维码识别
                        StreamCapture.cs:app_check.py 背后的命令行自检
                        RenderCheck.cs:render_check.py 背后的那个
                        PanelPreview.cs:不用头显生成面板的预览图
launcher/
  darkroom_backend.py   把后端做成一个 Windows 程序:环境、服务、Tailscale、配对二维码
  darkroom.ico          它的图标;make_icon.py 画出来的,app 的图标也是它画
server/
  live_server.py        训练循环、帧打包、推流、录制、HTTP API
  growth.py             边训练边长大的场景:不需要 GPU 的部分
scripts/
  dashboard.py          后端自己的面板要的数据:头显在做什么、显卡状态
  dev_proxy.py          接收扫描、转发 /api、检查访问令牌、提供网页版
  webxr_scan.py         照片和头部位姿 -> COLMAP 工作区 -> 启动训练
  quest_cameras.json    我们那台 Quest 3 的镜头标定,给没带标定的照片用
  run_local.py          在同一台电脑上启动两个服务
  always_on.py          在 Windows 上让 run_local.py --public 一直运行并保持最新
  pair_code.py          头显绑定电脑用的二维码
  synthetic_scan.py     向运行中的服务器发送一次光线追踪合成的扫描:不用头显的自检
  growth_check.py       growth.py 的检查,任何装了 numpy 的电脑都能跑
  app_check.py          在 Unity 编辑器里对着一台服务器运行 app 的渲染器
  render_check.py       在编辑器里把保存的场景按 app 的两种画法各画一遍并对比
  pose_check.py         把一次扫描的位姿和照片画面本身(特征匹配)对照
  calibrate_scan.py     在一次录下的扫描上测量相机与位姿的时间差
  deploy_cloud.sh, setup_cloud.sh    把后端放到云 GPU 实例上
  deploy.sh, tunnel.sh, config.sh    网页版经 SSH 使用另一台 GPU 机器时的配置
  pull_capture.sh, quest_to_colmap.py    OpenQuestCapture 录制 -> COLMAP 工作区
  local.env.example     复制成 local.env:你自己的地址和访问令牌(不被跟踪)
  hooks/pre-push        拒绝带着你的地址或令牌的推送
viewer/                 dashboard.html、dashboard.js:后端自己的面板,给电脑屏幕看的
                        其余:项目最初的 WebXR 网页版(docs/web-viewer.zh-CN.md)
  vendor/               three.js r180 和 Spark 2.4.0
docs/                   见"工作原理"
demo/                   演示素材是怎么做的:离线渲染、镜头、剪辑
```

运行项目不需要 `demo/`,说明见 [demo/README.md](demo/README.md)。

## 局限

- **画质。** 走过几个房间的场景在留出照片上是 23 到 27 dB:能认出来,细节偏软。位姿和亮度的学习大约值其中 0.6 dB。留出照片和场景对齐之后还差的那部分,大半是它自己的曝光;其余的糊来自哪里还没有找到。
- **漂移。** 相隔几秒拍的两张照片,位姿和画面相差 0.6 度;相隔八分钟的相差 1.2 度。一次 25 分钟的行走上,头显给的相机位置和 COLMAP 根据照片算出的整体形状相差中位数 2 到 3 厘米,最差的十分之一 4 到 5 厘米。
- **追踪比我们这台差的头显。** 训练对每个时刻位姿的学习,吸收得了我们这台头显的误差(五分之一到三分之一度)。人为加在一次保留扫描上的随机 1° 和 2 厘米,它吸收不了:那次扫描只到 27.3 dB(每张留出照片先对齐再量),原样是 30.4 dB。COLMAP 在训练旁边运行时把它带回到 29.5 dB;但头显扫出来的数据里没有一次需要它,所以还是拿掉了。别的头显会不会需要,没有试过。
- **面板没有在戴着头显时看过。** 它只在重放的扫描和一台模拟的头显(`scripts/synthetic_scan.py`)上试过:后者像 app 一样发照片、深度和头部轨迹,但不发 app 的日志,也不会按按钮。"头显在做什么"是根据它发来的请求判断的,所以开着但什么都不发的头显会显示为空闲。
- **"一个场景有多少高斯"的规则才改了一天**(2026 年 12 月 13 日),只在六次保留扫描的重放上跑过,没有在戴着头显时跑过。长距离行走结束时在用的高斯是以前的几倍,训练也更久:25 分钟那次行走按 app 的训练量,以前 51 分钟的训练现在要 93 分钟,途中高斯超过一百万。**这么多高斯头显画不流畅。** 把走了 15 分钟的大厅(训练到那一步是 1,126,279 个高斯)直接挂到头显上(`POST /api/show`),画面降到一半大小,每秒只有 13 到 16 帧:从佩戴者站过的位置看,每个像素要涂 265 遍,时间就花在涂像素上。场景本身是对的,用较少的高斯训练的版本在头显里已经不成场景。从 3.4 起,app 会向头显申请 GPU 的最高档,并在只显示训练完的重建时关掉透视(不关的话 Quest 3 把 GPU 限在 640 MHz 里的 456 MHz),这个大厅于是到了每秒 18 到 20 帧。就停在这里;一路上量了什么、试了什么,见 [docs/headset-app.zh-CN.md](docs/headset-app.zh-CN.md)。室外很少有高斯淡掉,除了照片给的额度没有别的东西拦着场景增长:室外那次行走的重放涨到了 99.6 万个高斯,多用了三分之一的时间,换来 0.3 dB。
- **电脑慢,场景就稀。** 一张新照片分到多少起始高斯,取决于它到达时场景已经长到多大,而这取决于训练跑得多快。同一次行走,处理器被别的事占着的时候,最后的高斯少了四分之一,结果低 0.35 dB。
- **只在一次运行内有效。** 场景只在 app 运行期间固定在房间上。退出再进来,头显的坐标系就是新的。
- **室外。** 重放过一次室外的行走:留出照片 19.0 dB,同样的训练量下楼道是 27.5、大厅是 23.3(三者都只训练了 app 实际设置的四分之一)。大半是天空和云的照片、逆光的树冠最差,14 到 16 dB,而且把这样的照片先和场景对齐再量也没有用:会动的云、细碎的枝叶、无穷远的天空,场景本身建不出来。这需要给天空单独一层,目前没有。
- **单用户。** 一个访问令牌,同一时间一个训练。
- **深度传感器信到多远,是个初值。** 服务器在 4 米以内用传感器的距离,更远的用两个相机量。在头显上,传感器和第三种量法在 3 米以内相差 1% 到 2%;更远处的点太少,说明不了什么。传感器带来的好处在数字上看不出来:那次 25 分钟的行走当作没带深度重放,是 24.8 dB,带深度也是 24.8 dB。
- 只在一台 Quest 3 上运行过;之前的网页版还在一台 Quest 3S 上运行过。"照片是在时间戳之前 16 毫秒拍的"和两个相机之间的夹角,都是在这一台上量的。夹角每次扫描都会重新学;16 毫秒不再重新量。

## 致谢

- [gsplat](https://github.com/nerfstudio-project/gsplat):可微分的高斯光栅化和致密化
- [Spark](https://github.com/sparkjsdev/spark):在 three.js 和 WebXR 中渲染高斯,以及它的 16 字节格式
- [three.js](https://threejs.org/)
- [COLMAP](https://github.com/colmap/colmap):头显的位姿、两个相机的标定和照片的时间戳,都是拿它算出的结果对照着量的;它不在现在运行的系统里
- [OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture):第一条跑通的流程就建立在它的录制数据和镜头位姿约定之上

早期测试用到了一台 GPU 机器上已有的 gsplat 安装和三个用手机拍摄的测试场景,两者都不在本仓库中。

## 第三方代码

[第三方声明](THIRD_PARTY_NOTICES.md)列出了随浏览器客户端分发的库、打包依赖和改编代码的许可证及版权声明。
