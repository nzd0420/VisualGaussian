using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

namespace Darkroom
{
    /// <summary>
    /// The menu, the settings, and the questions the app asks before it ends something, all
    /// on one panel. The menu button on the left controller opens it in front of the wearer
    /// and closes it. While it is open the right controller points a line at it, the row
    /// under the line lights up, and the trigger picks that row. With the line off every
    /// row the trigger picks nothing. Only when a controller's aim cannot be read does the
    /// thumbstick move the highlight instead. Everything on the buttons is here as well,
    /// so nobody has to remember which is which.
    ///
    /// A question (`Ask`) is how a task is kept from being cut short by a stray press:
    /// finishing a scan, giving one up, starting over a scene, resetting, leaving. It is
    /// answered the same way and no other: point at "confirm" or "cancel" and pull the
    /// trigger. No button answers it, so nothing pressed without looking can. Unanswered,
    /// it goes away as a no.
    /// </summary>
    public sealed class Menu : MonoBehaviour
    {
        const float Distance = 0.75f;    // from the eyes, where it opens
        const float AskSeconds = 12f;    // an unanswered question is a no
        const float DeafSeconds = 0.35f; // after opening, before the trigger picks a row

        enum Page { Main, Settings, Question }

        [SerializeField] Panel panel;
        [SerializeField] DarkroomViewer viewer;
        [SerializeField] Controls controls;
        [SerializeField] Scanner scanner;
        [SerializeField] Transform head, pointer;
        [SerializeField] LineRenderer line;

        static Menu instance;

        readonly List<Panel.Row> rows = new List<Panel.Row>();
        readonly List<Action> actions = new List<Action>();
        InputAction menuButton, pick, stick;
        Page page;
        int highlighted = -1;
        float stickAt, askUntil, openedAt;
        string askTitle = "", askDetail = "";
        Action askYes;

        /// <summary>The panel is open: the trigger and the buttons belong to it.</summary>
        public static bool IsOpen { get; private set; }

        /// <summary>
        /// The panel is open, or closed only this instant: the press that closed it is still
        /// being handed round, and must not also be taken as a button of the app's.
        /// </summary>
        public static bool HasInput => IsOpen || Time.unscaledTime - closedAt < 0.4f;

        static float closedAt = -10f;

        /// <summary>
        /// Ask the wearer before doing something that ends a task. `yes` runs only if they
        /// confirm. With no menu in the scene (the editor) it just runs.
        /// </summary>
        public static void Ask(string title, string detail, Action yes)
        {
            if (instance == null)
            {
                yes();
                return;
            }
            instance.Question(title, detail, yes);
        }

        void OnEnable()
        {
            instance = this;
            menuButton = Button("<XRController>{LeftHand}/menu", Toggle);
            menuButton.AddBinding("<XRController>{LeftHand}/menuButton");
            pick = Button("<XRController>/triggerPressed", Pick);
            stick = new InputAction("highlight", InputActionType.Value, "<XRController>/thumbstick");
            stick.Enable();
            Close();
        }

        static InputAction Button(string control, Action pressed)
        {
            var action = new InputAction(control, InputActionType.Button, control);
            action.performed += _ => pressed();
            action.Enable();
            return action;
        }

        void OnDisable()
        {
            menuButton?.Dispose();
            pick?.Dispose();
            stick?.Dispose();
            IsOpen = false;
            if (instance == this) instance = null;
        }

        void Toggle()
        {
            if (IsOpen) Close();
            else Open(Page.Main);
        }

        void Open(Page which)
        {
            page = which;
            highlighted = -1;
            if (!IsOpen) openedAt = Time.unscaledTime;
            if (!IsOpen && head != null)
            {
                // Where the wearer is looking, upright, a little below eye level.
                Vector3 ahead = Vector3.ProjectOnPlane(head.forward, Vector3.up);
                ahead = ahead.sqrMagnitude > 1e-4f ? ahead.normalized : Vector3.forward;
                transform.position = head.position + ahead * Distance + Vector3.down * 0.08f;
                transform.rotation = Quaternion.LookRotation(ahead, Vector3.up);
            }
            IsOpen = true;
            panel.gameObject.SetActive(true);
        }

        void Close()
        {
            if (IsOpen) closedAt = Time.unscaledTime;
            IsOpen = false;
            askYes = null;
            if (panel != null) panel.gameObject.SetActive(false);
            if (line != null) line.enabled = false;
        }

        void Question(string title, string detail, Action yes)
        {
            askTitle = title;
            askDetail = detail;
            askYes = yes;
            askUntil = Time.unscaledTime + AskSeconds;
            Open(Page.Question); // with nothing under the highlight: an answer has to be pointed at
            Debug.Log($"[darkroom] asked: {title}");
        }

        void Answer(bool yes)
        {
            if (!IsOpen || page != Page.Question) return;
            Action confirmed = yes ? askYes : null;
            Debug.Log($"[darkroom] answered {(yes ? "yes" : "no")}: {askTitle}");
            Close();
            confirmed?.Invoke();
        }

        void Update()
        {
            if (!IsOpen) return;
            if (page == Page.Question && Time.unscaledTime > askUntil)
            {
                Debug.Log($"[darkroom] not answered, taken as no: {askTitle}");
                Close();
                return;
            }
            Compose();
            Point();
        }

        // Which row the pointer or the thumbstick is on.
        void Point()
        {
            int under = -1;
            Vector3 end = Vector3.zero;
            bool aimed = pointer != null && pointer.gameObject.activeInHierarchy
                && UnityEngine.InputSystem.XR.XRController.rightHand != null;
            if (aimed)
            {
                var ray = new Ray(pointer.position, pointer.forward);
                under = panel.RowAt(ray, out Vector3 hit, out bool onPanel);
                end = onPanel ? hit : ray.origin + ray.direction * 1.5f;
            }
            if (line != null)
            {
                line.enabled = aimed;
                if (aimed)
                {
                    line.SetPosition(0, pointer.position);
                    line.SetPosition(1, end);
                }
            }
            if (aimed)
            {
                highlighted = under; // none, with the line off the rows
                return;
            }
            // No aim to go by: the thumbstick, one push, one row.
            float push = stick.ReadValue<Vector2>().y;
            if (Mathf.Abs(push) < 0.6f)
            {
                stickAt = 0f;
                return;
            }
            if (Time.unscaledTime < stickAt) return;
            stickAt = Time.unscaledTime + 0.35f;
            int step = push > 0f ? -1 : 1, at = highlighted;
            for (int tried = 0; tried < rows.Count; tried++)
            {
                at = (at + step + rows.Count) % rows.Count;
                if (rows[at].button && !rows[at].dim)
                {
                    highlighted = at;
                    break;
                }
            }
        }

        void Pick()
        {
            // The pull of the trigger that made the scanner ask its question reaches this
            // too, in whichever order the two were set up. Were the line resting where a
            // row then appears, that pull would answer the question before it is seen.
            if (Time.unscaledTime - openedAt < DeafSeconds) return;
            if (!IsOpen || highlighted < 0 || highlighted >= actions.Count) return;
            Action chosen = actions[highlighted];
            if (chosen == null) return;
            Debug.Log($"[darkroom] menu: {rows[highlighted].label} {rows[highlighted].value}");
            chosen();
        }

        void Add(string label, string value, Action action, bool dim = false)
        {
            rows.Add(Panel.Row.Button(label, value, rows.Count == highlighted && !dim, dim));
            actions.Add(dim ? null : action);
        }

        void Compose()
        {
            rows.Clear();
            actions.Clear();
            string on = Settings.Say("on", "开"), off = Settings.Say("off", "关");
            if (page == Page.Question)
            {
                int left = Mathf.CeilToInt(askUntil - Time.unscaledTime);
                Add(Settings.Say("Cancel", "取消"), "", () => Answer(false));
                Add(Settings.Say("Confirm", "确认"), "", () => Answer(true));
                panel.Show(askTitle, rows, askDetail + "\n"
                    + Settings.Say($"Point and pull the trigger\nNo answer in {left} s is a no",
                        $"指向并扣扳机选择\n{left} 秒内不回答视为取消"));
                return;
            }
            if (page == Page.Settings)
            {
                Add(Settings.Say("Training steps", "训练步数"), $"{Settings.Steps:N0}",
                    () => Settings.Steps = Settings.Next(Settings.Steps, Settings.StepChoices));
                Add(Settings.Say("Gaussians at most", "高斯上限"), $"{Settings.Cap:N0}",
                    () => Settings.Cap = Settings.Next(Settings.Cap, Settings.CapChoices));
                Add(Settings.Say("Photos in a scan", "每次扫描的照片"), $"{Settings.MaxPhotos}",
                    () => Settings.MaxPhotos = Settings.Next(Settings.MaxPhotos, Settings.PhotoChoices));
                Add(Settings.Say("Scene sharpness, at most", "重建清晰度上限"), $"{Settings.RenderPercent}%",
                    () => Settings.RenderPercent = Settings.Next(Settings.RenderPercent, Settings.RenderChoices));
                Add(Settings.Say("Frame rate and timings", "帧率和耗时"), Settings.Performance ? on : off,
                    () => Settings.Performance = !Settings.Performance);
                Add(Settings.Say("Language", "语言"), Settings.Chinese ? "中文" : "English",
                    () => Settings.Chinese = !Settings.Chinese);
                bool can = viewer != null && viewer.HasScene && !Headset.Measuring;
                Add(Settings.Say("Measure the drawing cost", "测量绘制开销"),
                    Headset.Measuring ? Settings.Say("measuring...", "测量中…") : Settings.Say("15 s, keep still", "15 秒,请保持不动"),
                    () => FindFirstObjectByType<Headset>()?.Measure(), dim: !can);
                Add(Settings.Say("Back", "返回"), "", () => Open(Page.Main));
                panel.Show(Settings.Say("Settings", "设置"), rows, Headset.Measured.Length > 0 ? Headset.Measured
                    : Settings.Say("Steps, Gaussians and photos apply to the next scan\nThe scene gets softer by itself to keep the frame rate; the panels do not",
                        "步数、高斯上限和照片数在下一次扫描生效\n为保持帧率,重建画面会自动变柔,面板不受影响"));
                return;
            }
            Scanner.Phase phase = scanner != null ? scanner.State : Scanner.Phase.Idle;
            bool has = viewer != null && viewer.HasScene;
            bool table = viewer != null && viewer.Table;
            if (phase == Scanner.Phase.Scanning)
            {
                // Picked by pointing, which nobody does by accident: no question asked.
                Add(Settings.Say("Finish the scan", "结束扫描"),
                    Settings.Say($"{scanner.Photos} photos", $"{scanner.Photos} 张"),
                    () => { Close(); scanner.FinishNow(); });
            }
            else
            {
                bool ready = phase == Scanner.Phase.Idle && viewer != null && viewer.Connection == DarkroomViewer.Link.Ok;
                Add(Settings.Say("Scan this place", "扫描这里"),
                    ready || phase != Scanner.Phase.Idle ? "" : Settings.Say("no connection", "未连接"),
                    () => { Close(); scanner.Request(); }, dim: !ready);
            }
            // Photos taken by themselves while the scene trains, wherever the wearer goes
            // that has none. Off, a scan stays what it was when the trigger finished it.
            bool adding = scanner != null && scanner.Adding;
            Add(Settings.Say("Add photos as I walk on", "边走边补拍"),
                !Settings.WalkOn ? off
                    : adding ? Settings.Say($"on, {scanner.Added} added", $"开,已加入 {scanner.Added} 张") : on,
                () => Settings.WalkOn = !Settings.WalkOn);
            bool wantsScene = controls != null && controls.WantsReconstruction;
            Add(wantsScene ? Settings.Say("Show the real room", "显示真实房间") : Settings.Say("Show the reconstruction", "显示重建结果"),
                "", () => controls.ToggleView(), dim: !has || table);
            Add(Settings.Say("Table-top hologram", "桌面全息"), table ? on : off, () => controls.ToggleTable(), dim: !has);
            Add(Settings.Say("Reset", "重置"), "", () => controls.RequestReset(), dim: !controls.SomethingToLose);
            Add(Settings.Say("Connection", "连接"), Hud.LinkWords(viewer), () => viewer.CheckConnection());
            // Which computer trains what this headset scans. Picking it looks for another
            // one's QR code; picking it again while looking keeps the one there is.
            string computer = Pairing.Computer.Length > 0 ? Pairing.Computer
                : viewer != null && viewer.Bound ? Settings.Say("paired", "已绑定") : Settings.Say("none", "未绑定");
            Add(Settings.Say("Computer", "电脑"),
                Pairing.Active ? Settings.Say("looking for a code: pick to stop", "正在找二维码,再选取消")
                    : computer + Settings.Say(", pick to change", ",选择以换绑"),
                () =>
                {
                    if (Pairing.Active)
                    {
                        Pairing.Cancel();
                        return;
                    }
                    if (controls != null && controls.SomethingToLose)
                    {
                        Question(Settings.Say("Pair with another computer?", "换绑到另一台电脑?"),
                            Settings.Say("Once its QR code is read, what is being scanned, trained or shown here is given up.",
                                "读到新的二维码后,正在扫描、训练或显示的内容都会放弃。"),
                            () => { Close(); Pairing.Begin(); });
                    }
                    else
                    {
                        Close();
                        Pairing.Begin();
                    }
                }, dim: phase != Scanner.Phase.Idle && !Pairing.Active);
            Add(Settings.Say("Settings", "设置"), ">", () => Open(Page.Settings));
            Add(Settings.Say("Leave Darkroom", "退出 Darkroom"), "", () => Question(
                Settings.Say("Leave Darkroom?", "退出 Darkroom?"),
                controls.SomethingToLose
                    ? Settings.Say("What is being scanned, sent or shown here is given up.", "正在扫描、发送或显示的内容都会放弃。")
                    : Settings.Say("The app closes.", "应用将关闭。"),
                Application.Quit));
            Add(Settings.Say("Close this menu", "关闭菜单"), "", Close);
            panel.Show("Darkroom", rows, Settings.Say("Point and pull the trigger\nMenu button: close",
                "指向并扣扳机选择\n菜单键:关闭"));
        }
    }
}
