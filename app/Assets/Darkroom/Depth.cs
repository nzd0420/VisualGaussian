using System;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Android;
using UnityEngine.Rendering;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

namespace Darkroom
{
    /// <summary>
    /// How far off the room is, as the headset's depth sensor measures it, taken with each
    /// photo and sent with it (Scanner).
    ///
    /// The server places new Gaussians by how far the two passthrough cameras measure
    /// things to be, which they can only do where there is something to see: an edge, a
    /// pattern. A bare wall, a door, a polished floor give them nothing. The depth sensor
    /// lights the room itself and measures those as well as anything, up to a few metres;
    /// past that the two cameras are still what there is.
    ///
    /// The headset hands out a depth map for each eye, a texture on the GPU, with where
    /// that eye was and its field of view. One eye's is read back small, a grid of
    /// `Side` by `Side` points (DepthRead.shader makes each texel a point), and the points
    /// are put in the room's coordinates and in WebXR's axes, as the head's path is. They
    /// are where the things are, so they need no pose or moment to be used by.
    ///
    /// The headset asks the wearer's leave for this ("spatial data"). Without it, and on a
    /// headset with no depth to give, photos go as they always did.
    /// </summary>
    public sealed class Depth : MonoBehaviour
    {
        const int Side = 64;               // points across and down, of one capture
        const float NearestMetres = 0.25f; // nearer is a hand or a controller
        const float FarthestMetres = 8f;   // farther the sensor does not measure
        const double FreshMs = 500.0;      // a depth map older than this is not used
        const int MostReading = 3;         // captures being read back at once
        const string ScenePermission = "com.oculus.permission.USE_SCENE";

        [SerializeField] AROcclusionManager occlusion;
        [SerializeField] Shader shader;

        Material material;
        RenderTexture target;
        Texture map;
        Pose pose;
        XRFov view;
        XRNearFarPlanes planes;
        double mapAt = -1e9;
        bool asked, listening, said, none, on;

        /// <summary>Photos are being taken: the depth sensor is to run.</summary>
        public bool Wanted { get; set; }
        /// <summary>Captures being read back from the GPU.</summary>
        public int Reading { get; private set; }
        /// <summary>Captures taken since the app started.</summary>
        public int Taken { get; private set; }
        /// <summary>Why there is no depth, when there is none.</summary>
        public string Trouble { get; private set; } = "";

        static double NowMs => System.Diagnostics.Stopwatch.GetTimestamp() * 1000.0
            / System.Diagnostics.Stopwatch.Frequency;

        static bool Allowed => Permission.HasUserAuthorizedPermission(ScenePermission);

        void OnEnable()
        {
            if (occlusion != null && !listening)
            {
                occlusion.frameReceived += Received;
                listening = true;
            }
        }

        void OnDisable()
        {
            if (occlusion != null && listening) occlusion.frameReceived -= Received;
            listening = false;
        }

        void OnDestroy()
        {
            if (target != null) target.Release();
            if (material != null) Destroy(material);
        }

        void Update()
        {
            if (occlusion == null || shader == null || none) return;
#if UNITY_ANDROID && !UNITY_EDITOR
            // Asked once, and after the cameras have been: two questions at once and the
            // second is not put.
            if (!Allowed)
            {
                if (!asked && Scanner.CamerasAllowed())
                {
                    asked = true;
                    var callbacks = new PermissionCallbacks();
                    callbacks.PermissionGranted += _ =>
                    {
                        Debug.Log("[darkroom] depth: allowed");
                        Trouble = "";
                    };
                    callbacks.PermissionDenied += _ =>
                    {
                        Debug.Log("[darkroom] depth: not allowed, photos go without it");
                        Trouble = Settings.Say("not allowed", "未授权");
                    };
                    Permission.RequestUserPermissions(new[] { ScenePermission }, callbacks);
                }
                if (occlusion.enabled) occlusion.enabled = false;
                on = false;
                return;
            }
#endif
            if (on && !occlusion.enabled)
            {
                // The manager turned itself off: the sensor would not start. Not tried
                // again, or it would be tried, and fail, on every frame.
                none = true;
                on = false;
                Trouble = Settings.Say("it would not start", "启动失败");
                Debug.Log("[darkroom] depth: the sensor would not start, photos go without it");
                return;
            }
            // The sensor runs only while photos are taken: it costs the headset something.
            if (on != Wanted)
            {
                on = Wanted;
                occlusion.enabled = on;
                if (on && occlusion.subsystem == null)
                {
                    // No depth on this headset, or the feature is off in the build.
                    none = true;
                    on = false;
                    occlusion.enabled = false;
                    Trouble = Settings.Say("this headset gives none", "头显不提供");
                    Debug.Log("[darkroom] depth: the headset gives none, photos go without it");
                }
                if (!on) map = null;
            }
        }

        void Received(AROcclusionFrameEventArgs frame)
        {
            if (frame.externalTextures == null || frame.externalTextures.Count == 0) return;
            if (!frame.TryGetPoses(out var poses) || poses == null || poses.Count == 0) return;
            if (!frame.TryGetFovs(out var views) || views == null || views.Count == 0) return;
            if (!frame.TryGetNearFarPlanes(out var nearFar)) return;
            map = frame.externalTextures[0].texture;
            pose = poses[0];
            view = views[0];
            planes = nearFar;
            mapAt = NowMs;
        }

        /// <summary>
        /// Takes the depth as it is now: `done` is called on the main thread, a few frames
        /// on, with the points as x, y, z floats, three to a point, in the room and in
        /// WebXR's axes. False, and no call, when there is no depth to take.
        /// </summary>
        public bool Capture(Action<byte[]> done)
        {
            if (map == null || shader == null || NowMs - mapAt > FreshMs || Reading >= MostReading) return false;
            if (material == null) material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            if (target == null)
            {
                target = new RenderTexture(Side, Side, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
                {
                    name = "Depth points",
                    filterMode = FilterMode.Point,
                    useMipMap = false,
                };
                target.Create();
            }
            float near = planes.nearZ, far = planes.farZ;
            // From a depth buffer's number to metres, as the package's own shaders do it.
            Vector4 linear = far < near || float.IsInfinity(far)
                ? new Vector4(-2f * near, -1f, 0f, 0f)
                : new Vector4(-2f * far * near / (far - near), -(far + near) / (far - near), 0f, 0f);
            material.SetTexture("_DepthMap", map);
            material.SetVector("_Linear", linear);
            material.SetVector("_Tangents", new Vector4(
                Mathf.Tan(-Mathf.Abs(view.angleLeft)), Mathf.Tan(Mathf.Abs(view.angleRight)),
                Mathf.Tan(-Mathf.Abs(view.angleDown)), Mathf.Tan(Mathf.Abs(view.angleUp))));
            material.SetFloat("_Slice", 0f);
            Graphics.Blit(null, target, material);

            // Where the depth camera was, in the room: its pose is in the rig's space, as
            // the head's is, and the room is where the anchors hold it (Room).
            Transform head = Camera.main != null ? Camera.main.transform : null;
            Matrix4x4 toWorld = Matrix4x4.TRS(pose.position, pose.rotation, Vector3.one);
            if (head != null && head.parent != null) toWorld = head.parent.localToWorldMatrix * toWorld;
            Matrix4x4 toRoom = Room.ToWorld.inverse * toWorld;
            string about = said ? null
                : $"{map.width}x{map.height} {map.dimension} {map.graphicsFormat}, near {near:F3} far {far:F1},"
                  + $" view {view.angleLeft * Mathf.Rad2Deg:F0} {view.angleRight * Mathf.Rad2Deg:F0}"
                  + $" {view.angleDown * Mathf.Rad2Deg:F0} {view.angleUp * Mathf.Rad2Deg:F0} deg";
            said = true;
            Reading++;
            AsyncGPUReadback.Request(target, 0, TextureFormat.RGBAFloat, read =>
            {
                Reading--;
                if (read.hasError)
                {
                    if (Trouble.Length == 0) Debug.LogWarning("[darkroom] depth: a capture could not be read back");
                    Trouble = Settings.Say("could not be read", "读取失败");
                    return;
                }
                NativeArray<float> values = read.GetData<float>();
                var points = new float[Side * Side * 3];
                int count = 0;
                float nearest = float.MaxValue, farthest = 0f, sum = 0f;
                for (int i = 0; i + 3 < values.Length && count < Side * Side; i += 4)
                {
                    float z = values[i + 2];
                    if (values[i + 3] < 0.5f || !(z >= NearestMetres) || !(z <= FarthestMetres)) continue;
                    Vector3 p = toRoom.MultiplyPoint3x4(new Vector3(values[i], values[i + 1], z));
                    if (!(float.IsFinite(p.x) && float.IsFinite(p.y) && float.IsFinite(p.z))) continue;
                    // WebXR's axes: z towards the viewer.
                    points[count * 3] = p.x;
                    points[count * 3 + 1] = p.y;
                    points[count * 3 + 2] = -p.z;
                    count++;
                    nearest = Mathf.Min(nearest, z);
                    farthest = Mathf.Max(farthest, z);
                    sum += z;
                }
                if (about != null)
                {
                    Debug.Log($"[darkroom] depth: {about}; {count} of {Side * Side} points measured"
                        + (count > 0 ? $", {nearest:F2} to {farthest:F2} m, {sum / count:F2} on average" : ""));
                }
                if (count < 16) return; // nothing within the sensor's reach
                Taken++;
                Trouble = "";
                var bytes = new byte[count * 12];
                Buffer.BlockCopy(points, 0, bytes, 0, bytes.Length);
                done(bytes);
            });
            return true;
        }
    }
}
