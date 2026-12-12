# API

[English](api.md) | 简体中文

训练服务器:

| 路由 | 作用 |
|---|---|
| `GET /api/status` | 状态、步数、高斯数量、loss,以及每一帧的历史记录 |
| `POST /api/start` | `{"scene": "...", "max_steps": 7000, "cap": 300000, "pace": false, "record": false}` |
| `POST /api/views` | `{"scene": "...", "views": [...]}`:给正在进行的训练(以 `"grow": true` 启动)追加带位姿的照片 |
| `POST /api/poses` | `{"scene": "...", "poses": [[name, R, C], ...], "seat": [...]}`:这次训练的照片实际是从哪里拍的,由照片本身算出(`scripts/refine.py`)。`R` 是九个数,相机到世界,按行;`C` 是相机中心,用的是场景给定时的坐标系;`seat` 是右相机相对左相机的安装位置,用于没有列出的照片。交来的是 COLMAP 的相机原样,整体对在头显的相机上。还没有任何相机稳定下来的训练原样用;之后,已经按照片放置过的相机和拿到位姿后训练过十次的相机不动,其余的(之后补拍的、留出的)按照片算出的相对关系放进时间上最近的已稳定相机之间;照片还没进训练的,等它进来时用 |
| `POST /api/stop` | 停止当前训练 |
| `POST /api/reset` | 停止并丢弃这次训练,观看端不再有内容可显示 |
| `GET /api/runs` | 最近十次训练的结果:每次结束时的状态,存在录像旁边的 `summaries.jsonl` 里,重置之后仍然查得到 |
| `GET /api/stream?id=V` | 观看端 `V` 的帧流;加 `&centres=box` 时,有盒子的训练按盒子发位置(见下) |
| `POST /api/ack?id=V&run=R&seq=N` | 观看端 `V` 已画完第 `R` 次训练的第 `N` 帧 |
| `GET /api/recordings`、`GET /api/recording/NAME` | 已完成的录像;下载其中一段(支持 `Range`) |

`scripts/dev_proxy.py` 额外提供:

| 路由 | 作用 |
|---|---|
| `POST /scan/frame?id=&side=&n=&t=&w=&h=` | 一次扫描中的一张照片(请求体是 JPEG)。可选:`fx`、`fy`、`cx`、`cy`,相机对这张照片的内参;`head`,拍摄那一刻的头部位姿 `px,py,pz,qx,qy,qz,qw`;`lt` 和 `lr`,相机在发送方这台头显里的位置:Android 的镜头位姿,平移 `x,y,z`(米)和旋转 `x,y,z,w`(不带时服务器用 `scripts/quest_cameras.json`;扫描状态里的 `lens_pose` 说明用的是哪个);`age` 和 `exp`,相机对这张照片自己的说法,单位毫秒:发送方拿到照片时按时间戳算它有多旧,以及曝光了多久(随照片存为 `stamp_age_ms` 和 `exposure_ms`)。被拒绝的照片得到 400,正文是原因,服务器不留下它的任何东西:`already received` 表示这张照片在之前的一次尝试里已经收到;其他原因的,改正后可以重发。`n` 是时刻的编号:两个相机在同一时刻拍的两张照片用同一个 `n` 发送,存成 `left_<n>.jpg` 和 `right_<n>.jpg`。发送方的编号与此不符时(同一个 `n` 下的两张照片按 `t` 相差超过 5 毫秒),服务器以时间为准:照片存到它真正同伴的编号下,或单独给一个编号,`frames.jsonl` 里它那一行用 `sent_as` 记下发来时的编号 |
| `POST /scan/depth?id=&t=` | 一次扫描中 `t` 那一刻头显深度传感器量到的东西:房间里的点,float32 的 x、y、z,三个数一个点,坐标系和头部轨迹相同。扫描从这些点开始训练,之后补拍的照片也按它们放新高斯 |
| `POST /scan/finish?id=` | 头部位姿记录;随后开始转换、上传和训练(选项里 `"topup": true`:之后还会有照片) |
| `POST /scan/path?id=` | 这次扫描训练期间:一段头部轨迹 `{"poses": [...]}`。此后用 `/scan/frame` 发来的照片由它得到位姿并加入训练;回复已加入多少张 |
| `POST /scan/again?id=` | 用留下的数据把一次扫描重新训练一遍,训练期间补拍的照片也算上:全部照片从头训练(场景 `<id>-all`),或者带 `{"walk": true}` 按当时的经过重放,后来的每张照片在它拍摄的时刻加入(`<id>-walk`)。可带 `"steps"`、`"cap"`、`"speed"`、`"later_latency_ms"`(补拍照片另用一个时间差)、`"depth": false`(当作这次扫描没带深度)、`"refine": false`(相机位姿按头显给的,不根据照片校正;`"watch"`:照常计算并报告,但不交给训练)和 `"train"`(原样交给训练服务器的选项) |
| `GET /scan/photos?id=` | 左相机每张照片和它得到的位姿;`&latency_ms=` 换一个时间差试 |
| `GET /scan/status`、`POST /scan/reset` | 这次扫描进行到哪一步,带 `topup`(之后补拍的照片)和 `cameras`(根据照片校正相机的结果:COLMAP 定位了多少张、每台相机相对前后邻居离头显给的位置有多远(`moved_mm`、`turned_deg`:中位数和九成以内)、COLMAP 的整体形状离头显的有多远(`apart_mm`)、右相机相对左相机的安装位置;`moment` 里是照片实际比时间戳晚拍了多少毫秒 `later_ms`、这个数准到多少 `sure_to_ms`,`used` 表示之后的照片是否已按它取位姿:相差 8 毫秒以上、准到 2 毫秒以内才用);放弃它 |
| `GET /recordings/NAME.lspl` | 本地录像,用于回放 |
| `POST /mirror/frame` | 头显画面的一帧 JPEG;回复是否有人在看 |
| `GET /mirror/stream`, `GET /mirror/status` | 头显画面的 MJPEG 流;帧计数(请求它即算作在看) |
| `GET /mirror/lens?w=&h=` | 左侧透视相机在头上的位置和视场角 |
| `POST /login` | 设了访问令牌时:登录页的表单(`token=`),写入 Cookie |

设了 `ACCESS_TOKEN` 后,其余所有路由对不带令牌的请求一律回 401。

帧流和录像文件都是一串消息:四个字节 `LSPL`,小端 u32 的头部长度,JSON 头部,然后是 `bytes` 字节的数据。数据解压后是 16 列、每列 `gaussians` 个字节;把它们逐字节加到上一帧对应的行上(模 256),就得到新的一帧。`"pace": true` 会让训练等待观看端,保证每 20 步都实时显示,代价是训练时间大约变成三倍。

高斯的位置是三个 16 位浮点数,精度是到原点距离的两千分之一:5 米处 3 毫米,30 米处 15 毫米。会补拍照片的训练,人走多远场景就有多大,所以对提出要求的观看端(`centres=box`,app 就是这样),帧的头部带 `"centres": [x, y, z, step]`,每个位置改成三个 16 位无符号整数:角点 + step × 整数。盒子是绝大多数高斯所在范围的两倍大,高斯靠近盒子边缘之前一直不换,所以每个位置的精度都是盒子边长的 65536 分之一,50 米的场景不到 1 毫米。没提要求的观看端和录像,仍然是浮点数。
