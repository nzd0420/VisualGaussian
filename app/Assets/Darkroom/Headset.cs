using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Extensions.PerformanceSettings;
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
    /// The headset is asked for the GPU's full speed. Left to itself it ran a scene that
    /// took all the GPU had at 456 MHz, the second of its levels, and now and then at 545
    /// or 640: a headset saves its battery and its heat unless an app says it needs more.
    /// Drawing Gaussians is all painting, and painting goes as fast as the GPU's clock.
    /// It costs battery and warmth, and the headset takes the speed back if it gets too
    /// hot (it says so, and that is logged).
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

        const float SlowAfter = 1.2f;   // seconds of late frames before stepping down
        const float SpareAfter = 5f;    // seconds of spare GPU time before stepping up
        const float RetryAfter = 30f;   // after a step up had to be undone, before trying it again

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly List<XRInputSubsystem> inputs = new List<XRInputSubsystem>();
        readonly FrameTiming[] timings = new FrameTiming[1];
        bool floored;
        int wanted;         // the settings' figure the current choice was made under
        float slowFor, spareFor, frame = 1f / 72f, heldUntil, settleUntil, boundaryAt;
        int boundarySaid = int.MinValue;
        bool fastAsked;
        float fastAt;
        int fastTries;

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

        /// <summary>One thing to draw and time: a size, and how it is drawn.</summary>
        struct Trial
        {
            public string name;
            public int percent;
            public float skip;
            public bool ahead, tight, triangle, plain;
            public int shape;
            public float cut;

            public Trial(string name, int percent, float skip = 0f, bool ahead = true, bool tight = false,
                bool triangle = false, bool plain = false, int shape = 0, float cut = SplatCloud.WholeCut)
            {
                this.name = name;
                this.percent = percent;
                this.skip = skip;
                this.ahead = ahead;
                this.tight = tight;
                this.triangle = triangle;
                this.plain = plain;
                this.shape = shape;
                this.cut = cut;
            }
        }

        // The scene as it is drawn at two sizes (what filling pixels costs), then at half
        // size one thing changed at a time: what handling the quads costs with nothing
        // painted, and what each way of sparing the GPU saves.
        static readonly Trial[] Trials =
        {
            new Trial("as it is drawn", 50),
            new Trial("as it is drawn", 100),
            new Trial("each corner on its own", 50, ahead: false),
            new Trial("half the Gaussians", 50, skip: 0.5f),
            new Trial("quads shrunk to points", 50, shape: 1),
            new Trial("quads thrown away", 50, shape: 2),
            new Trial("quads off the picture left out", 50, tight: true),
            new Trial("one triangle each", 50, triangle: true),
            new Trial("one triangle each", 100, triangle: true),
            new Trial("drawn 2 deviations out", 50, cut: 2f),
            new Trial("drawn 1.8 deviations out", 50, cut: 1.8f),
            new Trial("every pixel alike", 50, plain: true),
            new Trial("one triangle, off the picture left out, 2 deviations", 50, tight: true, triangle: true, cut: 2f),
        };

        IEnumerator MeasureNow()
        {
            var viewer = FindFirstObjectByType<DarkroomViewer>();
            SplatCloud cloud = viewer != null ? viewer.Cloud : null;
            if (cloud == null || cloud.Drawn == 0) yield break;
            Measuring = true;
            var found = new StringBuilder();
            int inView = cloud.Drawn;
            bool couldAhead = cloud.WorksAhead;
            foreach (Trial trial in Trials)
            {
                if (!couldAhead && (!trial.ahead || trial.tight || trial.triangle || trial.plain
                    || trial.shape != 0 || trial.cut != SplatCloud.WholeCut)) continue;
                RenderPercent = trial.percent;
                cloud.SkipFraction = trial.skip;
                cloud.Ahead = trial.ahead;
                cloud.Tight = trial.tight;
                cloud.OneTriangle = trial.triangle;
                cloud.Plain = trial.plain;
                cloud.Shape = trial.shape;
                cloud.Cut = trial.cut;
                yield return new WaitForSecondsRealtime(1.2f); // the change settles
                float gpu = 0f, frames = 0f, began = Time.unscaledTime;
                int samples = 0;
                while (Time.unscaledTime - began < 2.2f)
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
                string line = $"{trial.percent}%, {trial.name}: "
                    + $"GPU {gpu / Mathf.Max(samples, 1):F1} ms, {frames / 2.2f:F0} fps";
                found.Append(found.Length > 0 ? "\n" : "").Append(line);
                Debug.Log($"[darkroom] measured with {inView:N0} Gaussians in view: {line}");
            }
            cloud.SkipFraction = 0f;
            cloud.Ahead = true;
            cloud.Tight = cloud.OneTriangle = cloud.Plain = false;
            cloud.Shape = 0;
            cloud.Cut = SplatCloud.WholeCut;
            Measured = found.ToString();
            wanted = 0; // back to what the settings ask for
            Measuring = false;
        }

        void Awake()
        {
            // One line per message in `adb logcat`, without a stack trace after each.
            Application.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);
            XrPerformanceSettingsFeature.OnXrPerformanceChangeNotification += HeadsetSays;
        }

        void OnDestroy()
        {
            XrPerformanceSettingsFeature.OnXrPerformanceChangeNotification -= HeadsetSays;
        }

        static void HeadsetSays(PerformanceChangeNotification change)
        {
            Debug.Log($"[darkroom] the headset says: {change.domain} {change.subDomain} went from {change.fromLevel} to {change.toLevel}");
        }

        /// <summary>Ask for the GPU's highest level, once the headset is there to be
        /// asked: it only hears it while a session runs.</summary>
        void AskForSpeed()
        {
            if (fastAsked || Time.unscaledTime < fastAt) return;
            fastAt = Time.unscaledTime + 1f;
            if (XrPerformanceSettingsFeature.SetPerformanceLevelHint(PerformanceDomain.Gpu, PerformanceLevelHint.Boost))
            {
                fastAsked = true;
                Debug.Log("[darkroom] asked the headset for the GPU's highest level (boost)");
            }
            else if (++fastTries == 15)
            {
                fastAsked = true; // not asked again
                Debug.Log("[darkroom] the headset did not take a request for the GPU's highest level");
            }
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
            AskForSpeed();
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
            if (slowFor > SlowAfter && at > 0)
            {
                // If this undoes a recent step up, do not try that again for a while.
                heldUntil = Time.unscaledTime + RetryAfter;
                Apply(Ladder[at - 1], $"frames at {frame * 1000f:F0} ms, GPU {gpu * 1000f:F0} ms");
            }
            else if (spareFor > SpareAfter && at < Ladder.Length - 1 && Ladder[at + 1] <= wanted
                     && Time.unscaledTime > heldUntil)
            {
                Apply(Ladder[at + 1], $"GPU only {gpu * 1000f:F0} ms");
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
