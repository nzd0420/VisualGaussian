using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR.ARFoundation;

namespace Darkroom
{
    /// <summary>
    /// The controller buttons, and what the wearer sees: the real room or the reconstruction.
    ///
    ///   B / Y              the real room, or the reconstruction, with a fade through black
    ///   thumbstick press   reset: stop training and forget the scene
    ///   A / X              the status panel, put away or brought back (Hud)
    ///
    /// The hologram on a table top is on the menu only: on A it was switched by accident,
    /// and the whole scene shrank away from round the wearer.
    ///
    /// At room scale the two are never shown one over the other, as in the web viewer: going
    /// to the reconstruction, the room first goes black, then the Gaussians appear; coming
    /// back, the other way round. The table-top hologram just stands in the real room.
    ///
    /// Passthrough is switched off when it shows nothing: a finished reconstruction alone
    /// on screen, nothing being scanned or trained, for two seconds. Behind the black sheet
    /// it cost what the wearer cannot see, and while it is on a Quest 3 holds its GPU at
    /// 456 MHz of 640 whatever an app asks for (Headset.cs). It is the scanner's cameras
    /// too, so it is on again at once for the real room, the table top, a scan, a
    /// training that may take more photos, or a pairing code. Without it the headset does
    /// not agree to hide its boundary: walk inside it, or with it switched off in the
    /// headset's own settings.
    /// </summary>
    public sealed class Controls : MonoBehaviour
    {
        const float FadeSeconds = 0.3f; // each half of a switch

        static readonly int AlphaId = Shader.PropertyToID("_Alpha");

        [SerializeField] DarkroomViewer viewer;
        [SerializeField] Renderer backdrop;

        InputAction viewButton, resetButton;
        MaterialPropertyBlock block;
        float target, at; // 0: the real room; 1: the reconstruction
        bool hadScene;
        ARCameraManager cameras; // passthrough, and what the scanner takes its photos with
        float unusedFor;

        /// <summary>Passthrough is switched off: only a finished reconstruction is on screen.</summary>
        public static bool PassthroughOff { get; private set; }

        /// <summary>The wearer has asked for the reconstruction, not the real room.</summary>
        public bool WantsReconstruction => target > 0.5f;

        void OnEnable()
        {
            block = new MaterialPropertyBlock();
            // While the menu is open the buttons are left alone: it has all of this on it.
            viewButton = Button("view", "secondaryButton", () => { if (!Menu.HasInput) ToggleView(); });
            resetButton = Button("reset", "thumbstickClicked", () => { if (!Menu.HasInput) RequestReset(); });
            scanner = GetComponent<Scanner>();
        }

        Scanner scanner;

        /// <summary>A reset would end something: a scan, a scene being trained or shown.</summary>
        public bool SomethingToLose => viewer.HasScene || viewer.Status.state == "training"
            || viewer.Status.state == "loading"
            || (scanner != null && (scanner.State != Scanner.Phase.Idle || scanner.Handed));

        /// <summary>Reset, once the wearer has said they mean it. A thumbstick is pressed
        /// by accident as easily as a trigger is pulled. A run that has stopped on an error
        /// is cleared without the question: nothing is lost with it.</summary>
        public void RequestReset()
        {
            bool failed = viewer.Status.state == "error";
            Debug.Log($"[darkroom] thumbstick pressed: {(SomethingToLose ? "something to reset" : failed ? "a failed run to clear" : "nothing to reset")}");
            if (!SomethingToLose)
            {
                if (failed) ResetAll();
                return;
            }
            Scanner.Phase phase = scanner != null ? scanner.State : Scanner.Phase.Idle;
            string losing = phase == Scanner.Phase.Scanning
                    ? Settings.Say($"The scan being made ({scanner.Photos} photos) is thrown away.", $"正在进行的扫描({scanner.Photos} 张照片)会被丢弃。")
                : phase != Scanner.Phase.Idle
                    ? Settings.Say("The scan being sent is given up.", "正在发送的扫描会被放弃。")
                    : Settings.Say("Training stops and the scene is forgotten.", "训练会停止,场景会被清除。");
            Menu.Ask(Settings.Say("Reset?", "重置?"), losing, ResetAll);
        }

        /// <summary>The real room, or the reconstruction.</summary>
        public void ToggleView()
        {
            if (viewer.HasScene && !viewer.Table) target = 1f - target;
            Debug.Log($"[darkroom] view: now wants {(target > 0.5f ? "the reconstruction" : "the real room")}");
        }

        /// <summary>Room scale, or a hologram on a table top.</summary>
        public void ToggleTable()
        {
            viewer.Table = !viewer.Table;
            Debug.Log($"[darkroom] table top {(viewer.Table ? "on" : "off")}");
        }

        /// <summary>Stop training and forget the scene.</summary>
        public void ResetAll()
        {
            viewer.ResetAll();
            target = 0f;
        }

        // The same button on either hand.
        static InputAction Button(string name, string control, System.Action pressed)
        {
            var action = new InputAction(name, InputActionType.Button, $"<XRController>/{control}");
            action.performed += _ => pressed();
            action.Enable();
            return action;
        }

        void OnDisable()
        {
            viewButton?.Dispose();
            resetButton?.Dispose();
        }

        void Update()
        {
            SplatCloud cloud = viewer.Cloud;
            if (cloud == null) return;
            Passthrough();
            bool hasScene = viewer.HasScene;
            // The first frame of a reconstruction: switch to it. After that the choice is the
            // wearer's, so B can keep the real room in view while the scene trains.
            if (hasScene && !hadScene) target = 1f;
            if (!hasScene) target = 0f;
            hadScene = hasScene;

            if (viewer.Table)
            {
                at = target;
                Show(black: 0f, splats: 1f);
                return;
            }
            at = Mathf.MoveTowards(at, target, Time.unscaledDeltaTime / (2f * FadeSeconds));
            // First half of the way: the room goes black. Second half: the Gaussians appear.
            Show(black: Mathf.Min(1f, at * 2f), splats: Mathf.Max(0f, at * 2f - 1f));
        }

        /// <summary>Off when nobody can see it and nothing uses its cameras; on otherwise.</summary>
        void Passthrough()
        {
            if (cameras == null) cameras = FindFirstObjectByType<ARCameraManager>(FindObjectsInactive.Include);
            if (cameras == null) return;
            string training = viewer.Status.state;
            bool unused = at >= 1f && target > 0.5f && !viewer.Table && viewer.HasScene
                && training != "training" && training != "loading"
                && (scanner == null || (scanner.State == Scanner.Phase.Idle && !scanner.Adding && !scanner.Handed))
                && !Pairing.Active;
            unusedFor = unused ? unusedFor + Time.unscaledDeltaTime : 0f;
            bool off = unusedFor > 2f;
            if (off)
            {
                // Each frame: the scanner starts the cameras again when the headset wakes.
                if (cameras.enabled) cameras.enabled = false;
            }
            else if (PassthroughOff) cameras.enabled = true;
            if (off == PassthroughOff) return;
            PassthroughOff = off;
            Debug.Log(off ? "[darkroom] passthrough off: a finished reconstruction is all there is on screen"
                : "[darkroom] passthrough on again");
        }

        void Show(float black, float splats)
        {
            viewer.Cloud.Opacity = splats;
            backdrop.enabled = black > 0f;
            block.SetFloat(AlphaId, black);
            backdrop.SetPropertyBlock(block);
        }
    }
}
