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
    /// A scene can be more than the headset draws in a frame at any size (a lobby of
    /// 1,126,279 Gaussians: 68 ms of GPU time at half size, 13 frames a second). So the
    /// first thing given up is not the size but how often the scene is drawn anew: when
    /// frames come late, fewer Gaussians are drawn in each (SplatLayer.PerFrame), the
    /// picture takes several frames, and the last finished one is shown meanwhile, put
    /// where the head has turned to. The frame rate stays the display's. Only when a
    /// picture takes more than six frames, under twelve a second, are the Gaussians drawn
    /// smaller, and they grow again when one takes two or fewer.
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

        const float SlowAfter = 1.2f;   // seconds of pictures too slow before stepping down
        const float SpareAfter = 5f;    // seconds of pictures quick before stepping up
        const float RetryAfter = 30f;   // after a step up had to be undone, before trying it again
        const int SlowPicture = 6;      // frames a picture may take before the size steps down
        const int QuickPicture = 2;     // and at or under which it may step up
        const int FirstShare = 60_000;  // Gaussians a frame, to begin with
        const int LeastShare = 5_000;

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly List<XRInputSubsystem> inputs = new List<XRInputSubsystem>();
        readonly FrameTiming[] timings = new FrameTiming[1];
        bool floored;
        int wanted;         // the settings' figure the current choice was made under
        DarkroomViewer viewer;
        float lateFor, easyFor;
        float slowFor, spareFor, frame = 1f / 72f, heldUntil, settleUntil, boundaryAt;
        int boundarySaid = int.MinValue;

        /// <summary>What the Gaussians are being drawn at now, in percent of the eye's full size.</summary>
        public static int RenderPercent { get; private set; }

        /// <summary>A measurement is running: the picture size is being stepped through.</summary>
        public static bool Measuring { get; private set; }

        /// <summary>What the last measurement found, a line for each thing tried.</summary>
        public static string Measured { get; private set; } = "";

        /// <summary>
        /// Find out what the GPU's time goes on, with the scene and the view as they are:
        /// draws at three picture sizes, then at one size with half the Gaussians left out,
        /// then at that size the way it was drawn before (each corner of each quad working
        /// out where it falls), a few seconds each, and reports the GPU time of each. If
        /// the time follows the number of pixels the cost is in filling them; if it follows
        /// the number of Gaussians and not the pixels, it is in working each one out. Keep
        /// the head still.
        /// </summary>
        public void Measure()
        {
            if (!Measuring) StartCoroutine(MeasureNow());
        }

        IEnumerator MeasureNow()
        {
            if (viewer == null) viewer = FindFirstObjectByType<DarkroomViewer>();
            SplatCloud cloud = viewer != null ? viewer.Cloud : null;
            if (cloud == null || cloud.Drawn == 0) yield break;
            Measuring = true;
            int share = viewer.Layer.PerFrame;
            viewer.Layer.PerFrame = int.MaxValue; // each picture whole, in its own frame
            var found = new StringBuilder();
            int inView = cloud.Drawn;
            bool couldAhead = cloud.WorksAhead;
            foreach (var (percent, skip, ahead) in new[]
                { (50, 0f, true), (70, 0f, true), (100, 0f, true), (70, 0.5f, true), (70, 0f, false) })
            {
                if (!ahead && !couldAhead) continue; // it is drawn that way already
                RenderPercent = percent;
                cloud.SkipFraction = skip;
                cloud.Ahead = ahead;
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
                string line = $"{percent}%{(skip > 0f ? ", half the Gaussians" : "")}"
                    + $"{(ahead ? "" : ", each corner on its own")}: "
                    + $"GPU {gpu / Mathf.Max(samples, 1):F1} ms, {frames / 2.5f:F0} fps";
                found.Append(found.Length > 0 ? "\n" : "").Append(line);
                Debug.Log($"[darkroom] measured with {inView:N0} Gaussians in view: {line}");
            }
            cloud.SkipFraction = 0f;
            cloud.Ahead = true;
            viewer.Layer.PerFrame = share;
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
                if (viewer == null) viewer = FindFirstObjectByType<DarkroomViewer>();
                if (viewer != null && viewer.Layer != null) viewer.Layer.PerFrame = FirstShare;
                return;
            }
            if (!display.TryGetDisplayRefreshRate(out float refresh) || refresh < 30f) refresh = 72f;
            float budget = 1f / refresh;
            frame = Mathf.Lerp(frame, Time.unscaledDeltaTime, 0.1f);
            FrameTimingManager.CaptureFrameTimings();
            float gpu = FrameTimingManager.GetLatestTimings(1, timings) > 0 ? (float)timings[0].gpuFrameTime / 1000f : 0f;

            if (viewer == null) viewer = FindFirstObjectByType<DarkroomViewer>();
            SplatLayer layer = viewer != null ? viewer.Layer : null;
            SplatCloud cloud = viewer != null ? viewer.Cloud : null;
            if (layer == null || cloud == null || !cloud.Visible)
            {
                lateFor = easyFor = slowFor = spareFor = 0f;
                return;
            }

            // How many Gaussians a frame draws. Late: frames are taking longer than the
            // display's interval, so each gets fewer. Easy: on time with the GPU done in
            // well under the interval, so each can take more, up to all of them.
            int span = Mathf.Max(cloud.Span, 1);
            int share = Mathf.Min(layer.PerFrame, span);
            lateFor = frame > budget * 1.15f ? lateFor + Time.unscaledDeltaTime : 0f;
            easyFor = frame < budget * 1.08f && gpu > 0f && gpu < budget * 0.6f ? easyFor + Time.unscaledDeltaTime : 0f;
            if (lateFor > 0.2f)
            {
                share = Mathf.Max(LeastShare, Mathf.RoundToInt(share * 0.7f));
                lateFor = easyFor = 0f;
            }
            else if (easyFor > 0.6f && share < span)
            {
                share = Mathf.RoundToInt(share * 1.2f) + 1000;
                easyFor = 0f;
            }
            layer.PerFrame = share >= span ? int.MaxValue : share;
            if (Time.unscaledTime < settleUntil) return; // a change of size takes a moment itself

            // Slow: a picture takes so many frames that the scene is drawn anew under
            // twelve times a second. Quick: it takes two or one.
            slowFor = layer.Frames > SlowPicture ? slowFor + Time.unscaledDeltaTime : 0f;
            spareFor = layer.Frames <= QuickPicture && frame < budget * 1.08f ? spareFor + Time.unscaledDeltaTime : 0f;

            int at = System.Array.IndexOf(Ladder, RenderPercent);
            if (at < 0) at = System.Array.IndexOf(Ladder, 70);
            if (slowFor > SlowAfter && at > 0)
            {
                // If this undoes a recent step up, do not try that again for a while.
                heldUntil = Time.unscaledTime + RetryAfter;
                Apply(Ladder[at - 1], $"a picture took {layer.Frames} frames, {share:N0} Gaussians a frame");
            }
            else if (spareFor > SpareAfter && at < Ladder.Length - 1 && Ladder[at + 1] <= wanted
                     && Time.unscaledTime > heldUntil)
            {
                Apply(Ladder[at + 1], $"a picture took {layer.Frames} frame{(layer.Frames > 1 ? "s" : "")}");
            }
        }

        void Apply(int percent, string why)
        {
            RenderPercent = percent;
            slowFor = spareFor = 0f;
            settleUntil = Time.unscaledTime + 1f;
            Debug.Log($"[darkroom] Gaussians at {percent}% of the eye's size ({why}; settings allow {wanted}%)");
        }
    }
}
