using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;

namespace Darkroom
{
    /// <summary>
    /// How the headset is asked to track and draw: y = 0 on the real floor, so that a scene
    /// in metres stands where it was scanned, and eye pictures at 0.7 of full resolution, as
    /// the web viewer draws them (frameBufferScaleFactor in viewer/main.js).
    /// </summary>
    public sealed class Headset : MonoBehaviour
    {
        const float RenderScale = 0.7f;

        readonly List<XRDisplaySubsystem> displays = new List<XRDisplaySubsystem>();
        readonly List<XRInputSubsystem> inputs = new List<XRInputSubsystem>();
        bool scaled, floored;

        void Awake()
        {
            // One line per message in `adb logcat`, without a stack trace after each.
            Application.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);
        }

        void Update()
        {
            if (!scaled)
            {
                SubsystemManager.GetSubsystems(displays);
                foreach (var display in displays)
                {
                    if (!display.running) continue;
                    display.scaleOfAllRenderTargets = RenderScale;
                    scaled = true;
                }
            }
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
    }
}
