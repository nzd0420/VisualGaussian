using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR;

namespace Darkroom
{
    /// <summary>
    /// The status panel: what the app is doing and how far it has got. It floats low in
    /// the view, in front of the eyes, and A (or X) puts it away and brings it back. It is
    /// never on a controller: a hand raised to read it would be in the photos, which are
    /// taken all the while a scan is made and a scene is added to. Starting a scan brings
    /// it back, as it is the only feedback a scan has.
    ///
    /// Frame rate and timings are on it only when asked for in the settings, but they go to
    /// the log once a second regardless (`adb logcat -s Unity`), so they can be read from a
    /// computer while someone wears the headset.
    /// </summary>
    public sealed class Hud : MonoBehaviour
    {
        [SerializeField] Panel panel;
        [SerializeField] DarkroomViewer viewer;
        [SerializeField] Controls controls;
        [SerializeField] Scanner scanner;
        [SerializeField] Transform head;

        InputAction showButton;
        bool shown = true, wasScanning, wasPairing;

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly FrameTiming[] timings = new FrameTiming[1];
        readonly List<Panel.Row> rows = new List<Panel.Row>();
        float since, worst, cpuMs, gpuMs, logAt, fps, worstShown, refresh;
        int frames;

        void OnEnable()
        {
            showButton = new InputAction("status panel", InputActionType.Button, "<XRController>/primaryButton");
            showButton.performed += _ =>
            {
                if (Menu.HasInput) return;
                shown = !shown;
                Debug.Log($"[darkroom] status panel {(shown ? "shown" : "put away")}");
            };
            showButton.Enable();
        }

        void OnDisable()
        {
            showButton?.Dispose();
        }

        void Place()
        {
            if (head == null || transform.parent == head) return;
            transform.SetParent(head, false);
            // Low in the view and leaning back a little, out of the way of the room.
            transform.localPosition = new Vector3(0f, -0.2f, 0.8f);
            transform.localRotation = Quaternion.Euler(20f, 0f, 0f);
            transform.localScale = Vector3.one * 0.85f;
        }

        void Update()
        {
            Place();
            Measure();
            bool scanning = scanner != null && scanner.State == Scanner.Phase.Scanning;
            if (scanning && !wasScanning) shown = true;
            wasScanning = scanning;
            // Looking for a computer's code is said on this panel and nowhere else.
            if (Pairing.Active && !wasPairing) shown = true;
            wasPairing = Pairing.Active;
            if (panel == null) return;
            if (shown) Compose(panel, viewer, controls, scanner, fps, refresh, gpuMs);
            else panel.Hide();
        }

        void Measure()
        {
            SubsystemManager.GetSubsystems(displays);
            XRDisplaySubsystem display = displays.Count > 0 ? displays[0] : null;
            float frame = Time.unscaledDeltaTime;
            since += frame;
            frames++;
            worst = Mathf.Max(worst, frame);
            FrameTimingManager.CaptureFrameTimings();
            if (FrameTimingManager.GetLatestTimings(1, timings) > 0)
            {
                cpuMs = (float)timings[0].cpuFrameTime;
                gpuMs = (float)timings[0].gpuFrameTime;
            }
            if (since < 0.5f) return;

            fps = frames / since;
            worstShown = worst * 1000f;
            if (display != null) display.TryGetDisplayRefreshRate(out refresh);
            if (Time.unscaledTime >= logAt)
            {
                logAt = Time.unscaledTime + 1f;
                SplatCloud cloud = viewer != null ? viewer.Cloud : null;
                FrameHeader shown = viewer != null ? viewer.LastFrame : null;
                string state = viewer != null ? viewer.Status.state : "";
                string error = viewer != null && viewer.Stream != null ? viewer.Stream.Error : "";
                string showing = viewer == null || !viewer.HasScene ? "no scene: the real room"
                    : viewer.Table ? "table top"
                    : controls != null && !controls.WantsReconstruction ? "the real room" : "reconstruction";
                string scan = scanner == null ? ""
                    : scanner.State != Scanner.Phase.Idle ? $"   {scanner.State} {scanner.Photos} photos ({scanner.Sent} sent) {scanner.ServerStep}"
                    : scanner.Adding ? $"   adding: {scanner.MoreTaken} taken, {scanner.MoreSent} sent, {scanner.Added} in the training"
                    : "";
                Debug.Log($"[darkroom] {fps:F0} fps of {refresh:F0}   worst frame {worstShown:F0} ms   "
                    + $"cpu {cpuMs:F1} ms   gpu {gpuMs:F1} ms | "
                    + (cloud == null ? "no scene" : $"{cloud.Drawn:N0} of {cloud.Count:N0} Gaussians   "
                        + $"sort {cloud.SortMs:F1} ms   upload {cloud.UploadMs:F1} ms")
                    + " | " + (shown != null ? $"step {shown.step}   " : "waiting for the server   ")
                    + state + (error.Length > 0 ? "   " + error : "") + "   |   " + showing + scan
                    + $" | eye {EyeSize(display)}, Gaussians at {Headset.RenderPercent}%"
                    + (viewer != null && viewer.Layer != null && viewer.Layer.Frames > 1
                        ? $", a picture in {viewer.Layer.Frames} frames ({viewer.Layer.PerFrame:N0} Gaussians a frame)" : ""));
            }
            since = 0f;
            frames = 0;
            worst = 0f;
        }

        static string EyeSize(XRDisplaySubsystem display)
        {
            if (display == null || !display.running) return "no headset display";
            var camera = Camera.main;
            return camera != null ? $"{camera.pixelWidth}x{camera.pixelHeight}" : "no camera";
        }

        /// <summary>Fill the status panel from the app's state.</summary>
        void Compose(Panel target, DarkroomViewer viewer, Controls controls, Scanner scanner,
            float fps, float refresh, float gpuMs)
        {
            rows.Clear();
            string title, footer;
            bool scanning = scanner != null && scanner.State != Scanner.Phase.Idle;
            if (scanning)
            {
                title = scanner.State == Scanner.Phase.Scanning ? Settings.Say("Scanning", "正在扫描")
                    : Settings.Say("Preparing the scan", "正在准备扫描");
                if (scanner.State == Scanner.Phase.Scanning)
                {
                    rows.Add(Panel.Row.Text($"{scanner.Photos}", Settings.Say("photos", "张照片"), large: true));
                    rows.Add(Panel.Row.Bar((float)scanner.Photos / Settings.MaxPhotos));
                    rows.Add(Panel.Row.Text(Settings.Say("Sent to the server", "已发到服务器"), $"{scanner.Sent}"));
                    if (scanner.Lost > 0) rows.Add(Panel.Row.Text(Settings.Say("Not sent", "未能发送"), $"{scanner.Lost}", dim: true));
                    // The depth sensor's captures, or why there are none: the photos go
                    // either way, and it is as well to know which before walking a place.
                    if (scanner.DepthSent > 0) rows.Add(Panel.Row.Text(Settings.Say("Depth", "深度"), $"{scanner.DepthSent}"));
                    else if (scanner.DepthTrouble.Length > 0) rows.Add(Panel.Row.Text(Settings.Say("Depth", "深度"), scanner.DepthTrouble, dim: true));
                    footer = scanner.TooFast ? Settings.Say("Turning too fast: slow down", "转得太快了,慢一点")
                        : scanner.Full ? Settings.Say("Enough photos: pull the trigger", "照片够了,扣扳机结束")
                        : scanner.Held ? Settings.Say("No photos while this is asked", "询问期间不拍照")
                        : scanner.Repeating ? Settings.Say("This view is taken: move on\nTrigger: finish", "这里拍过了,换个位置\n扳机:结束")
                        : Settings.Say("Move slowly around things\nTrigger: finish", "绕着物体慢慢移动\n扳机:结束");
                }
                else
                {
                    bool sending = scanner.State == Scanner.Phase.Sending;
                    rows.Add(Panel.Row.Text(sending ? $"{scanner.Sent} / {scanner.Photos}" : ServerStep(scanner.ServerStep),
                        sending ? Settings.Say("photos sent", "张已发送") : "", large: sending));
                    rows.Add(Panel.Row.Bar(sending && scanner.Photos > 0 ? (float)scanner.Sent / scanner.Photos : 1f));
                    footer = Settings.Say("The scene will appear around you\nThumbstick press: give up",
                        "场景会出现在你周围\n按下摇杆:放弃");
                }
            }
            else if (Pairing.Active)
            {
                // Nothing else is said while a code is looked for: the wearer is looking
                // at a computer's screen, not at a scene.
                bool paired = viewer != null && viewer.Bound;
                title = Settings.Say("Pair with a computer", "绑定电脑");
                rows.Add(Panel.Row.Text(Settings.Say("Looking for the QR code", "正在找二维码"), "", large: true));
                if (paired && Pairing.Computer.Length > 0)
                {
                    rows.Add(Panel.Row.Text(Settings.Say("Paired now with", "当前绑定"), Pairing.Computer, dim: true));
                }
                footer = PairingAdvice();
                if (paired) footer += Settings.Say("\nMenu, Computer: keep the one you have", "\n菜单里再选\"电脑\":保留现在的绑定");
            }
            else
            {
                ServerStatus status = viewer != null ? viewer.Status : new ServerStatus();
                FrameHeader shown = viewer != null ? viewer.LastFrame : null;
                bool has = viewer != null && viewer.HasScene;
                var link = viewer != null ? viewer.Connection : DarkroomViewer.Link.Checking;
                bool connected = link == DarkroomViewer.Link.Ok;
                // A scan has gone to the server and nothing of its scene has come yet: that
                // is neither "ready" nor "no scene". And a run that stopped on an error says so.
                bool awaiting = !has && connected && ((scanner != null && scanner.Handed)
                    || status.state == "training" || status.state == "loading");
                bool failed = !has && connected && !awaiting && status.state == "error";
                title = !has && link == DarkroomViewer.Link.Checking ? Settings.Say("Checking the connection", "正在检查连接")
                    : !has && !connected ? Settings.Say("No connection", "没有连接")
                    : awaiting ? Settings.Say("Training", "正在训练")
                    : failed ? Settings.Say("Training failed", "训练失败")
                    : !has ? Settings.Say("Ready", "就绪")
                    : status.state == "training" ? Settings.Say("Training", "正在训练")
                    : status.state == "done" ? Settings.Say("Trained", "训练完成")
                    : Settings.Say("Scene", "场景");
                if (has && shown != null)
                {
                    int max = Mathf.Max(status.max_steps, shown.step, 1);
                    rows.Add(Panel.Row.Text($"{shown.step:N0}", Settings.Say($"of {max:N0} steps", $"/ {max:N0} 步"), large: true));
                    rows.Add(Panel.Row.Bar((float)shown.step / max));
                    rows.Add(Panel.Row.Text(Settings.Say("Gaussians", "高斯数量"), $"{shown.gaussians:N0}"));
                    if (shown.psnr > 0f) rows.Add(Panel.Row.Text("PSNR", $"{shown.psnr:F1} dB"));
                    if (scanner != null && scanner.Adding)
                    {
                        rows.Add(Panel.Row.Text(Settings.Say("Photos added", "补拍加入"),
                            Settings.WalkOn ? $"{scanner.Added}" : Settings.Say($"{scanner.Added}, paused", $"{scanner.Added},已暂停")));
                    }
                    else if (scanner != null && scanner.AddingEnded.Length > 0)
                    {
                        rows.Add(Panel.Row.Text(Settings.Say("No more photos", "不再补拍"), scanner.AddingEnded, dim: true));
                    }
                    string showing = viewer.Table ? Settings.Say("Table top", "桌面全息")
                        : controls != null && !controls.WantsReconstruction ? Settings.Say("The real room", "真实房间")
                        : Settings.Say("Reconstruction", "重建结果");
                    rows.Add(Panel.Row.Text(Settings.Say("Showing", "当前显示"), showing));
                    if (!connected) rows.Add(Panel.Row.Text(Settings.Say("Server", "服务器"), LinkWords(viewer), dim: true));
                    footer = scanner != null && scanner.Adding && Settings.WalkOn
                        ? Settings.Say("Walk on: new places are added by themselves\nA: put this away   B/Y: room or reconstruction", "继续走:新地方会自动加入\nA:收起面板   B/Y:真实房间 / 重建")
                        : Settings.Say("A: put this away   B/Y: room or reconstruction\nMenu button: menu", "A:收起面板   B/Y:真实房间 / 重建\n菜单键:菜单");
                }
                else
                {
                    if (awaiting)
                    {
                        rows.Add(Panel.Row.Text(Settings.Say("Waiting for the first frame", "等待第一帧"), "", large: true));
                        rows.Add(Panel.Row.Text(Settings.Say("Server", "服务器"), LinkWords(viewer)));
                        footer = Settings.Say("The scene will appear around you\nThumbstick press: give up",
                            "场景会出现在你周围\n按下摇杆:放弃");
                    }
                    else if (failed)
                    {
                        rows.Add(Panel.Row.Text(Settings.Say("The server stopped on an error", "服务器训练时出错"), "", large: true));
                        if (status.Fault.Length > 0) rows.Add(Panel.Row.Text(status.Fault, "", dim: true));
                        footer = Settings.Say("Trigger: scan again\nThumbstick press: clear this", "扳机:重新扫描\n按下摇杆:清除");
                    }
                    else if (connected)
                    {
                        rows.Add(Panel.Row.Text(Settings.Say("No scene yet", "还没有场景")));
                        rows.Add(Panel.Row.Text(Settings.Say("Server", "服务器"), LinkWords(viewer)));
                        footer = Settings.Say("Trigger: scan this place\nMenu button: menu", "扳机:扫描这里\n菜单键:菜单");
                    }
                    else
                    {
                        // What is wrong in large letters, what to do about it below, and the
                        // system's own words last, in small print: they can be long.
                        rows.Add(Panel.Row.Text(LinkWords(viewer), "", large: link != DarkroomViewer.Link.Checking));
                        footer = LinkAdvice(link);
                        if (viewer != null && viewer.ConnectionError.Length > 0) footer += "\n" + viewer.ConnectionError;
                    }
                }
            }
            if (scanner != null && scanner.Note.Length > 0 && !Pairing.Active) footer = scanner.Note;
            if (Settings.Performance)
            {
                rows.Add(Panel.Row.Text($"{fps:F0} / {refresh:F0} fps", $"GPU {gpuMs:F1} ms", dim: true));
                rows.Add(Panel.Row.Text(Settings.Say("Gaussians drawn at", "高斯绘制大小"),
                    $"{Headset.RenderPercent}% / {Settings.RenderPercent}%", dim: true));
                if (viewer != null && viewer.Layer != null && viewer.Layer.Frames > 1)
                {
                    rows.Add(Panel.Row.Text(Settings.Say("Scene drawn anew", "重建画面更新"),
                        Settings.Say($"every {viewer.Layer.Frames} frames", $"每 {viewer.Layer.Frames} 帧一次"), dim: true));
                }
                SplatCloud cloud = viewer != null ? viewer.Cloud : null;
                if (cloud != null && cloud.Count > 0)
                {
                    rows.Add(Panel.Row.Text(Settings.Say($"{cloud.Drawn:N0} in view", $"视野内 {cloud.Drawn:N0}"),
                        Settings.Say($"sort {cloud.SortMs:F0} ms", $"排序 {cloud.SortMs:F0} ms"), dim: true));
                }
            }
            target.Show(title, rows, footer);
        }

        /// <summary>The connection in a few words.</summary>
        public static string LinkWords(DarkroomViewer viewer)
        {
            switch (viewer != null ? viewer.Connection : DarkroomViewer.Link.Checking)
            {
                case DarkroomViewer.Link.Ok:
                    return Settings.Say($"connected, {viewer.RoundTripMs:F0} ms", $"已连接,{viewer.RoundTripMs:F0} 毫秒");
                case DarkroomViewer.Link.Unpaired: return Settings.Say("Not paired with a computer", "还没有绑定电脑");
                case DarkroomViewer.Link.NoNetwork: return Settings.Say("No network", "没有网络");
                case DarkroomViewer.Link.NoServer: return Settings.Say("Server not reached", "服务器连不上");
                case DarkroomViewer.Link.Refused: return Settings.Say("Access refused", "访问被拒绝");
                default: return Settings.Say("Checking...", "检查中…");
            }
        }

        static string PairingAdvice()
        {
            return Pairing.Trouble.Length > 0 ? Pairing.Trouble
                : Settings.Say("Run Darkroom Backend on a computer, press \"Pair a headset\" there\nand look at the QR code it shows",
                    "在电脑上运行 Darkroom Backend,点\"绑定头显\"\n然后看向它显示的二维码");
        }

        static string LinkAdvice(DarkroomViewer.Link link)
        {
            switch (link)
            {
                case DarkroomViewer.Link.Unpaired:
                    return PairingAdvice();
                case DarkroomViewer.Link.NoNetwork:
                    return Settings.Say("Connect the headset to Wi-Fi", "请把头显连上 Wi-Fi");
                case DarkroomViewer.Link.NoServer:
                    return Settings.Say("The network is up, the server does not answer\nIs it running? Is a VPN needed?",
                        "网络是通的,但服务器没有回应\n服务器开着吗?需要开 VPN 吗?");
                case DarkroomViewer.Link.Refused:
                    return Settings.Say("The server does not accept this app's access token", "服务器不接受这个 app 的访问令牌");
                default:
                    return Settings.Say("Asking the server...", "正在询问服务器…");
            }
        }

        static string ServerStep(string step)
        {
            switch (step)
            {
                case "building": return Settings.Say("Working out camera poses", "正在计算相机位姿");
                case "uploading": return Settings.Say("Copying to the GPU", "正在拷到 GPU");
                case "starting": return Settings.Say("Loading on the GPU", "GPU 正在加载");
                case "path": return Settings.Say("Sending the head's path", "正在发送头部轨迹");
                case "sent": return Settings.Say("Waiting for the server", "等待服务器处理");
                default: return step.Length > 0 ? step : Settings.Say("Waiting", "等待中");
            }
        }
    }
}
