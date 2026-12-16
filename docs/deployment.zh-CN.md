# 让后端一直在线

[English](deployment.md) | 简体中文

README 的"运行方法"在一台带显卡的电脑上启动两个服务。这里是让它们一直在线、头显在任何网络下都能访问的两种做法:就放在那台电脑上,或者放在租来的 GPU 实例上。

## Windows 上的快捷办法:Darkroom Backend

`darkroom-backend.exe` 做的就是下一节里手动做的事。它由 `.github/workflows/backend-exe.yml` 在 GitHub 的 Windows 机器上用 PyInstaller 从 `launcher/darkroom_backend.py` 构建,服务器的代码打在里面;打版本标签时会附到对应的 Release。在一台带 NVIDIA 显卡、驱动较新的电脑上双击它:

1. **环境,只做一次。** 在 `%LOCALAPPDATA%\Darkroom` 里准备 Python 3.10 环境、CUDA 12.4 的 PyTorch 2.4.1、gsplat 1.5.3 和 README 里列的其它依赖:下载约 3 GB,占用约 6 GB。它从 GitHub 下载 [uv](https://github.com/astral-sh/uv) 来安装这些包,PyTorch 来自 download.pytorch.org,gsplat 的预编译包和 examples 文件夹、pycolmap 来自 GitHub。不需要编译,也不改动电脑上别的东西:删掉那个文件夹就全部移除。
2. **服务。** 用它自己那份代码启动 `scripts/always_on.py run --no-update`:两个服务,停了会重新拉起,并让 Windows 不休眠。访问令牌在第一次启动时生成,留在那个文件夹里。关掉窗口,服务就停;勾选"开机自动启动"后每次登录都会打开它。
3. **Tailscale。** 窗口里的"Tailscale 配置教程"列出四步(安装、用自己的账号登录、为 6006 端口打开 Funnel、地址能从外部连通),每完成一步自动打勾,打开 Funnel 有一个按钮。地址是你自己的,重启后不变。
4. **绑定。** "绑定头显"显示带着这个地址和令牌的二维码。头显 app 对所有电脑都是同一个,用相机读它。
5. **面板。** "打开面板"在浏览器里打开后端自己的页面:头显正在做什么、训练中的场景(三维显示,带每张照片的拍摄位置)、训练的各项数字。窗口先向服务器要一个只能用一次的 key,再让浏览器带着它打开,所以不用输入令牌,令牌也不出现在任何地址里。页面在这台电脑上(`http://127.0.0.1:6006/dashboard.html`);从公网地址打开时和别的请求一样要令牌。它和训练用的是同一块显卡,所以只在有新内容时才重画,最多一秒一帧。

它不会自己更新:新版本就是一个新的 exe,环境和扫描过的东西都保留。如果 6006 端口上已经有一个不是它自己启动的后端,它不会去动,窗口里会说明:先把那个停掉(如果设置过开机启动,运行 `python scripts/always_on.py uninstall`)。

工作流会在 GitHub 的 Windows 机器(没有 NVIDIA 显卡)上构建 exe 并试跑首次安装:环境装得出来,gsplat 编译好的部分能加载。2.1 的 exe 在一台带 NVIDIA 显卡的电脑上运行过(RTX 4060 笔记本,2026 年 12 月 12 日):头显用二维码和它配对,一次 25 分钟的行走训练完成。

## 只用一台电脑,常开,任何网络都能访问

一台带 NVIDIA 显卡的电脑(环境按 README 装好)可以一直开着,头显在任何 Wi-Fi 下都通过同一个固定的 HTTPS 地址访问它。[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) 把本机的一个端口发布成 `https://<电脑名>.<tailnet>.ts.net`,证书是 Quest 浏览器信任的。安装 Tailscale 并登录,然后像在云实例上一样启动两个服务(见下一节):

```bash
python scripts/run_local.py --public      # 在 6006 端口提供普通 HTTP,要求令牌
```

```bash
tailscale funnel --bg 6006
```

第一次运行时 `tailscale funnel` 会打印一个链接,用来为你的 tailnet 启用 Funnel,然后停在那里等,直到你在浏览器里启用之后才自己接着做完;之后 `tailscale funnel status` 会显示地址,重启后不变。在 Tailscale 的设置里打开 Run unattended,这样即使没有人登录这个 app,它也保持连接。和云实例一样,每个请求都必须带访问令牌(`scripts/local.env` 里的 `ACCESS_TOKEN`,第一次运行时生成)。Windows 询问是否允许 Python 接受连接时点取消:Funnel 从本机访问这个端口,局域网不需要访问。

要让它一直在线,先在电源选项里设置接通电源时从不睡眠、合上盖子时不采取任何操作,再用 darkroom 环境的 `python.exe` 运行:

```bash
python scripts/always_on.py install
```

它在你的"启动"文件夹里放一个文件,每次登录后最小化启动 `scripts/always_on.py run`。它先结束之前的运行留在 6006 和 8765 端口上的进程,启动 `run_local.py --public`,每 30 秒检查一次这两个端口,连续三次不通或者进程一退出,就全部重新启动。它运行期间 Windows 不会因空闲而睡眠。日志在 `logs/always_on.log`;`python scripts/always_on.py uninstall` 删除它。它只在你登录后运行:重启后要登录一次。

它还负责让代码保持最新:每分钟问一次 GitHub,这里检出的分支有没有新提交。有,并且此刻没有扫描在上传、没有场景在训练(训练完的场景会留十分钟),它就取下新提交(只做快进)并在新代码上重启后端:往那个分支推送,这台电脑运行的东西就跟着变。本地有自己的提交或有冲突改动时不动它,并写进日志。`always_on.py run --no-update` 不更新代码。

在 RTX 4060 笔记本显卡上,经 Funnel 地址运行 `synthetic_scan.py`(40 张照片,1500 步):每秒训练 42 步,显存约 0.6 GB,留出视角 PSNR 15.4 dB;76 帧边生成边到达,间隔中位数 0.44 秒。

## 放在云 GPU 实例上,对公网开放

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
