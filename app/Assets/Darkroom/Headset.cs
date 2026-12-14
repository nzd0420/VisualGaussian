using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Meta;

namespace Darkroom
{
    /// <summary>
    /// How the headset is asked to track and draw: y = 0 on the real floor, so that a scene
    /// in metres stands where it was scanned; eye pictures at full size; and the Gaussians
    /// at a fraction of that.
    ///
    /// The fraction looks after itself. Drawing Gaussians costs by the pixel, and how many
    /// pixels they cover grows as a scene trains and as the wearer walks up to things: a
    /// scene that holds the frame rate at first can fall to a third of it. So when frames
    /// come late the Gaussians are drawn smaller, a step at a time, and when the GPU has
    /// time to spare they grow again, never past what the settings ask for (0.7 unless
    /// changed, which is what the web viewer draws at: frameBufferScaleFactor in
    /// viewer/main.js). A dropped frame is felt at once in a headset; a softer
    /// reconstruction is hardly noticed. Only the Gaussians are made smaller
    /// (SplatLayer.cs): the panels are drawn on the eye's full-size picture whatever the
    /// fraction, because small text is what a smaller picture spoils first.
    ///
    /// When the smallest picture is still too much to paint, the faintest Gaussians in
    /// view are left out, a step at a time, and come back first when there is time to
    /// spare. A scene can ask for several times what the headset paints in a frame: a
    /// lobby of 1,126,279 Gaussians, each pixel painted 265 times over, came to 13 to 19
    /// frames a second at half size. Of the ways tried of choosing what to leave out for
    /// the same saving (the faintest; the faint and small on the screen first; the faint
    /// and large first), the faintest left the picture closest to the whole one.
    ///
    /// The headset's boundary is asked to stay hidden. The app is passthrough from start to
    /// end and is for walking round a room, so the grid that a game needs only gets in the
    /// way. The headset grants this only while passthrough is being shown, and may take it
    /// back (after the app was left and come back to, for one), so it is asked again.
    /// </summary>
    public sealed class Headset : MonoBehaviour
    {
        // Percent of full size. Below half the reconstruction is plainly soft.
        static readonly int[] Ladder = { 50, 60, 70, 85, 100 };

        // Opacity, in 255ths, that is left out when the smallest picture is too much:
        // each step half as much again as the one before.
        static readonly byte[] Floors = { 0, 8, 12, 18, 27, 40, 60 };

        const float SlowAfter = 1.2f;   // seconds of late frames before stepping down
        const float SpareAfter = 5f;    // seconds of spare GPU time before stepping up
        const float RetryAfter = 30f;   // after a step up had to be undone, before trying it again

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly List<XRInputSubsystem> inputs = new List<XRInputSubsystem>();
        readonly FrameTiming[] timings = new FrameTiming[1];
        bool floored;
        int wanted;         // the settings' figure the current choice was made under
        int faint;          // which of Floors is in force
        float slowFor, spareFor, frame = 1f / 72f, heldUntil, settleUntil, boundaryAt;
        int boundarySaid = int.MinValue;

        /// <summary>What the Gaussians are being drawn at now, in percent of the eye's full size.</summary>
        public static int RenderPercent { get; private set; }

        /// <summary>Gaussians no more opaque than this, in 255ths, are not being drawn (0: all are).</summary>
        public static byte Floor { get; private set; }

        /// <summary>A measurement is running: the picture size is being stepped through.</summary>
        public static bool Measuring { get; private set; }

        /// <summary>What the last measurement found, a line for each thing tried.</summary>
        public static string Measured { get; private set; } = "";

        /// <summary>
        /// Find out what the GPU's time goes on, with the scene and the view as they are:
        /// draws at three picture sizes, then at one size with half the Gaussians left out,
        /// a few seconds each, and reports the GPU time of each. If the time follows the
        /// number of pixels the cost is in filling them; if it follows the number of
        /// Gaussians and not the pixels, it is in working each one out. Keep the head still.
        /// </summary>
        public void Measure()
        {
            if (!Measuring) StartCoroutine(MeasureNow());
        }

        IEnumerator MeasureNow()
        {
            var viewer = FindFirstObjectByType<DarkroomViewer>();
            SplatCloud cloud = viewer != null ? viewer.Cloud : null;
            if (cloud == null || cloud.Drawn == 0) yield break;
            Measuring = true;
            Leave(0, "measuring");
            var found = new StringBuilder();
            int inView = cloud.Drawn;
            foreach (var (percent, skip) in new[] { (50, 0f), (70, 0f), (100, 0f), (70, 0.5f) })
            {
                RenderPercent = percent;
                cloud.SkipFraction = skip;
                yield return new WaitForSecondsRealtime(1.5f); // the new size settles
                float gpu = 0f, frames = 0f, began = Time.unscaledTime;
                int samples = 0;
                while (Time.unscaledTime - began < 2.5f)
                {
                    FrameTimingManager.CaptureFrameTimings();
                    if (FrameTimingManager.GetLatestTimings(1, timings) > 0 && timings[0].gpuFrameTime < 1000.0)
                    {
                        gpu += (float)timings[0].gpuFrameTime;
                        samples++;
                    }
                    frames++;
                    yield return null;
                }
                string line = $"{percent}%{(skip > 0f ? ", half the Gaussians" : "")}: "
                    + $"GPU {gpu / Mathf.Max(samples, 1):F1} ms, {frames / 2.5f:F0} fps";
                found.Append(found.Length > 0 ? "\n" : "").Append(line);
                Debug.Log($"[darkroom] measured with {inView:N0} Gaussians in view: {line}");
            }
            cloud.SkipFraction = 0f;
            Measured = found.ToString();
            wanted = 0; // back to what the settings ask for
            Measuring = false;
        }

        void Awake()
        {
            // One line per message in `adb logcat`, without a stack trace after each.
            Application.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);
        }

        void HideBoundary()
        {
            if (Time.unscaledTime < boundaryAt) return;
            boundaryAt = Time.unscaledTime + 1f;
            OpenXRSettings settings = OpenXRSettings.Instance;
            var feature = settings != null ? settings.GetFeature<BoundaryVisibilityFeature>() : null;
            if (feature == null || !feature.enabled) return;
            bool hidden = feature.currentVisibility == XrBoundaryVisibility.VisibilitySuppressed;
            // While it is not hidden, ask ten times a second: on the way in the headset
            // says no until passthrough is on screen, and the boundary can show for as
            // long as the next asking is put off.
            if (!hidden) boundaryAt = Time.unscaledTime + 0.1f;
            // 0 is "asked"; the headset then says through currentVisibility when it is done.
            int said = hidden ? -1 : (int)feature.TryRequestBoundaryVisibility(XrBoundaryVisibility.VisibilitySuppressed);
            if (said == boundarySaid) return;
            boundarySaid = said;
            Debug.Log(hidden ? $"[darkroom] boundary: hidden, {Time.realtimeSinceStartup:F1} s after the start"
                : $"[darkroom] boundary: asked to hide it, the headset answered {said}"
                    + (said == BoundaryVisibilityFeature.XR_BOUNDARY_VISIBILITY_SUPPRESSION_NOT_ALLOWED_META
                        ? " (not while passthrough is off)" : ""));
        }

        void Update()
        {
            Scale();
            HideBoundary();
            if (!floored)
            {
                SubsystemManager.GetSubsystems(inputs);
                foreach (var input in inputs)
                {
                    if (!input.running) continue;
                    floored = input.TrySetTrackingOriginMode(TrackingOriginModeFlags.Floor);
                    Debug.Log($"[darkroom] floor-level tracking: {floored}"
                        + $" (now {input.GetTrackingOriginMode()})");
                }
            }
        }

        void Scale()
        {
            SubsystemManager.GetSubsystems(displays);
            XRDisplaySubsystem display = null;
            foreach (var candidate in displays)
            {
                if (candidate.running) display = candidate;
            }
            if (display == null || Measuring) return;
            // The eye's own picture stays at full size, for the panels.
            if (!Mathf.Approximately(display.scaleOfAllRenderTargets, 1f)) display.scaleOfAllRenderTargets = 1f;

            // The settings changed, or this is the start: begin from what they ask for.
            if (wanted != Settings.RenderPercent)
            {
                wanted = Settings.RenderPercent;
                Apply(wanted, "as set");
                return;
            }
            if (!display.TryGetDisplayRefreshRate(out float refresh) || refresh < 30f) refresh = 72f;
            float budget = 1f / refresh;
            frame = Mathf.Lerp(frame, Time.unscaledDeltaTime, 0.1f);
            FrameTimingManager.CaptureFrameTimings();
            float gpu = FrameTimingManager.GetLatestTimings(1, timings) > 0 ? (float)timings[0].gpuFrameTime / 1000f : 0f;
            if (Time.unscaledTime < settleUntil) return; // a change of size takes a moment itself

            // Late: frames are taking a good deal longer than the display's interval.
            slowFor = frame > budget * 1.2f ? slowFor + Time.unscaledDeltaTime : 0f;
            // Spare: on time, and the GPU done in little over half the interval, so that a
            // picture half as big again would still be drawn in time.
            bool spare = frame < budget * 1.08f && gpu > 0f && gpu < budget * 0.55f;
            spareFor = spare ? spareFor + Time.unscaledDeltaTime : 0f;

            int at = System.Array.IndexOf(Ladder, RenderPercent);
            if (at < 0) at = System.Array.IndexOf(Ladder, 70);
            if (slowFor > SlowAfter && (at > 0 || faint < Floors.Length - 1))
            {
                // If this undoes a recent step up, do not try that again for a while.
                heldUntil = Time.unscaledTime + RetryAfter;
                string why = $"frames at {frame * 1000f:F0} ms, GPU {gpu * 1000f:F0} ms";
                // A smaller picture first; at the smallest, fewer Gaussians.
                if (at > 0) Apply(Ladder[at - 1], why);
                else Leave(faint + 1, why);
            }
            else if (spareFor > SpareAfter && Time.unscaledTime > heldUntil)
            {
                // Back the way it came: all the Gaussians first, then a larger picture.
                if (faint > 0) Leave(faint - 1, $"GPU only {gpu * 1000f:F0} ms");
                else if (at < Ladder.Length - 1 && Ladder[at + 1] <= wanted)
                {
                    Apply(Ladder[at + 1], $"GPU only {gpu * 1000f:F0} ms");
                }
            }
        }

        void Apply(int percent, string why)
        {
            RenderPercent = percent;
            if (why == "as set") // a new start
            {
                faint = 0;
                Floor = 0;
            }
            slowFor = spareFor = 0f;
            settleUntil = Time.unscaledTime + 1f;
            Debug.Log($"[darkroom] Gaussians at {percent}% of the eye's size ({why}; settings allow {wanted}%)");
        }

        void Leave(int step, string why)
        {
            if (step == faint) return;
            faint = step;
            Floor = Floors[step];
            slowFor = spareFor = 0f;
            settleUntil = Time.unscaledTime + 1f;
            Debug.Log(step > 0
                ? $"[darkroom] Gaussians of opacity {Floor / 255f:F2} or less are left out ({why}; drawn at {RenderPercent}%)"
                : $"[darkroom] every Gaussian is drawn again ({why})");
        }
    }
}
