using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;

namespace Darkroom
{
    /// <summary>
    /// A few lines of text: how fast the app is drawing and what it is showing. While a scan
    /// is being made or prepared it stays in front of the eyes, where it is the only feedback
    /// there is; otherwise it rides on the left controller like a wristwatch, as in the web
    /// viewer. With no left controller in sight it floats in front of the eyes. The same
    /// numbers go to the log once a second (`adb logcat -s Unity`), so they can be read from
    /// a computer while someone wears the headset.
    /// </summary>
    public sealed class Hud : MonoBehaviour
    {
        [SerializeField] TextMesh text;
        [SerializeField] DarkroomViewer viewer;
        [SerializeField] Controls controls;
        [SerializeField] Scanner scanner;
        [SerializeField] Transform head, hand;

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly FrameTiming[] timings = new FrameTiming[1];
        float since, worst, cpuMs, gpuMs, logAt;
        int frames;

        void Place()
        {
            var left = UnityEngine.InputSystem.XR.XRController.leftHand;
            bool scanning = scanner != null && scanner.State != Scanner.Phase.Idle;
            bool held = !scanning && hand != null && left != null && left.isTracked.isPressed;
            Transform anchor = held ? hand : head;
            if (anchor == null || transform.parent == anchor) return;
            transform.SetParent(anchor, false);
            if (held)
            {
                // Above the controller, leaning back to face the eyes.
                transform.localPosition = new Vector3(0f, 0.07f, 0.04f);
                transform.localRotation = Quaternion.Euler(55f, 0f, 0f);
                transform.localScale = Vector3.one * 0.28f;
            }
            else
            {
                // Low in the view and leaning back a little, out of the way of the room.
                transform.localPosition = new Vector3(0f, -0.2f, 0.8f);
                transform.localRotation = Quaternion.Euler(20f, 0f, 0f);
                transform.localScale = Vector3.one * 0.75f;
            }
        }

        void Update()
        {
            Place();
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

            float fps = frames / since, refresh = 0f;
            if (display != null) display.TryGetDisplayRefreshRate(out refresh);
            SplatCloud cloud = viewer != null ? viewer.Cloud : null;
            FrameHeader shown = viewer != null ? viewer.LastFrame : null;
            string state = viewer != null ? viewer.Status.state : "";
            string error = viewer != null && viewer.Stream != null ? viewer.Stream.Error : "";
            string line1 = $"{fps:F0} fps of {refresh:F0}   worst frame {worst * 1000f:F0} ms   "
                + $"cpu {cpuMs:F1} ms   gpu {gpuMs:F1} ms";
            string line2 = cloud == null ? "no scene"
                : $"{cloud.Drawn:N0} of {cloud.Count:N0} Gaussians   sort {cloud.SortMs:F1} ms   "
                    + $"upload {cloud.UploadMs:F1} ms";
            string line3 = (shown != null ? $"step {shown.step}   " : "waiting for the server   ")
                + state + (error.Length > 0 ? "   " + error : "");
            string showing = viewer == null || !viewer.HasScene ? "no scene: the real room"
                : viewer.Table ? "table top"
                : controls != null && !controls.WantsReconstruction ? "the real room" : "reconstruction";
            line3 += "   |   " + showing;
            string hint = "trigger: scan   B/Y: real room or reconstruction   A/X: table top   stick press: reset";
            if (scanner != null && scanner.State != Scanner.Phase.Idle)
            {
                // While scanning this is the only feedback there is.
                line3 = scanner.State == Scanner.Phase.Scanning
                        ? $"SCANNING   {scanner.Photos} photos ({scanner.Sent} sent)"
                    : scanner.State == Scanner.Phase.Sending ? $"sending the photos: {scanner.Sent} of {scanner.Photos}"
                    : $"preparing the scan: {scanner.ServerStep}";
                hint = scanner.State != Scanner.Phase.Scanning ? "the scene will appear around you"
                    : scanner.TooFast ? "turning too fast: slow down"
                    : scanner.Full ? "enough photos: pull the trigger"
                    : "move slowly around things   trigger: finish";
            }
            if (scanner != null && scanner.Note.Length > 0) hint = scanner.Note;
            if (text != null) text.text = line1 + "\n" + line2 + "\n" + line3 + "\n" + hint;
            if (Time.unscaledTime >= logAt)
            {
                logAt = Time.unscaledTime + 1f;
                Debug.Log("[darkroom] " + line1 + " | " + line2 + " | " + line3
                    + $" | eye {XREyeSize(display)}");
            }
            since = 0f;
            frames = 0;
            worst = 0f;
        }

        static string XREyeSize(XRDisplaySubsystem display)
        {
            if (display == null || !display.running) return "no headset display";
            var camera = Camera.main;
            return camera != null ? $"{camera.pixelWidth}x{camera.pixelHeight}" : "no camera";
        }
    }
}
