using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Threading.Tasks;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Android;
using UnityEngine.Experimental.Rendering;
using UnityEngine.InputSystem;
using UnityEngine.Networking;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.OpenXR.Features.Meta;

namespace Darkroom
{
    /// <summary>
    /// Scans the room: while the trigger has started a scan, photographs through the two
    /// passthrough cameras about twice a second and notes where the head is on every frame.
    /// A second pull of the trigger sends the head's path, and the server turns the lot into
    /// a training scene (scripts/webxr_scan.py), exactly as it does for the web viewer.
    ///
    /// What is sent is what the web viewer sends, so the server needs to know nothing new:
    /// photos with the time each was taken, and head poses with their times in WebXR's axes
    /// (x right, y up, z towards the viewer). Unity's are x right, y up, z forward, so z is
    /// flipped on the way out. Because the head's path is in this session's own tracking
    /// space, the trained scene comes back standing where the real things are.
    /// </summary>
    public sealed class Scanner : MonoBehaviour
    {
        const float EveryMs = 450f;     // between photos of one camera
        const float MaxTurn = 40f;      // degrees a second: faster than this, no photo
        const int MaxSide = 1024;       // photos are scaled down to this
        const int JpegQuality = 88;
        const int MaxEncoding = 8;      // photos being turned into JPEGs at once
        const int MaxSending = 6;       // photos being sent at once
        const int Tries = 8;            // for one photo, on a link that drops requests
        const float RetryAfterMs = 2000f; // after a failed send, before any other
        const float StaleMs = 2500f;    // no new picture for this long: start the cameras again
        // A pose is noted when its frame is drawn, but it is the head predicted for when that
        // frame reaches the eyes, a little later: so the head at the moment of a photo is
        // found this much earlier in the notes. Measured with scripts/calibrate_scan.py on a
        // 106-photo scan from a Quest 3: held-out PSNR after 5000 steps peaks near 26 ms and
        // stays within 0.2 dB of that from 12 to 42 ms (15.4 dB at 0, 16.05 at 30, 15.1 at 60).
        const float LatencyMs = 27f;

        static readonly string[] CameraPermissions =
            { "horizonos.permission.HEADSET_CAMERA", "android.permission.CAMERA" };

        public enum Phase { Idle, Scanning, Sending, Preparing }

        [SerializeField] DarkroomViewer viewer;
        [SerializeField] ARCameraManager cameraManager;
        [SerializeField] Material markerMaterial;

        // A small wire pyramid where each photo was taken, pointing the way the head looked,
        // so the wearer can see what has been covered. They go when the scene appears.
        Transform markers;
        Mesh markerMesh;

        readonly List<double[]> poses = new List<double[]>();
        // A picture waits here to be converted, one a frame: converting takes a few
        // milliseconds of the main thread, and two at once would cost a frame.
        readonly Queue<(int side, XRCpuImage image)> taken = new Queue<(int, XRCpuImage)>();
        // Taking photos does not wait for the link: they queue here and go out behind.
        readonly ConcurrentQueue<Photo> encoded = new ConcurrentQueue<Photo>();
        readonly Queue<Photo> waiting = new Queue<Photo>();
        readonly List<(UnityWebRequest request, Photo photo)> sending = new List<(UnityWebRequest, Photo)>();
        readonly double[] lastStamp = new double[2];
        readonly int[] numbers = new int[2];
        InputAction trigger;
        UnityWebRequest statusRequest;
        string scanId = "";
        double photoAt, toggledAt = -10.0, statusAt;
        Quaternion lastRotation;
        double lastPoseMs;
        int encoding;
        string imageClock = "";

        struct Photo
        {
            public string query;
            public byte[] jpeg;
            public int tries;
        }

        public Phase State { get; private set; } = Phase.Idle;
        public int Photos { get; private set; }
        /// <summary>Photos of this scan that have reached the server.</summary>
        public int Sent { get; private set; }
        public float Turning { get; private set; }
        /// <summary>Where the server is with the scan: building, uploading, starting.</summary>
        public string ServerStep { get; private set; } = "";
        /// <summary>Photos of this scan that could not be sent, after every try.</summary>
        public int Lost { get; private set; }

        /// <summary>What has gone wrong, for the wearer to read. Each new one is logged.</summary>
        public string Note
        {
            get => note;
            private set
            {
                if (value != note && value.Length > 0) Debug.Log($"[darkroom] note: {value}");
                note = value;
            }
        }

        string note = "";
        double freshAt, sendAfter, pathAt;

        // The moment of every photo of this scan, to know which head poses are worth sending.
        readonly List<double> photoTimes = new List<double>();
        const double PoseMarginMs = 250.0; // poses this near a photo are kept
        UnityWebRequest pathRequest;
        byte[] pathBody;
        int pathTries;
        public bool TooFast => Turning > MaxTurn;
        public bool Full => Photos >= Settings.MaxPhotos;

        static double NowMs => System.Diagnostics.Stopwatch.GetTimestamp() * 1000.0
            / System.Diagnostics.Stopwatch.Frequency;

        void OnEnable()
        {
            trigger = new InputAction("scan", InputActionType.Button, "<XRController>/triggerPressed");
            trigger.performed += _ =>
            {
                // While the menu or a question is open the trigger picks from it.
                if (Menu.HasInput || Time.unscaledTimeAsDouble - toggledAt < 1.0) return;
                Request();
            };
            trigger.Enable();
            if (viewer != null) viewer.WasReset += Abort;
        }

        void OnDisable()
        {
            trigger?.Dispose();
            if (viewer != null) viewer.WasReset -= Abort;
            DropTaken();
        }

        void Start()
        {
            AskForCameras();
            markers = new GameObject("Photo markers").transform;
            // A four-sided pyramid 4 cm long, its point along +z: the way the camera looked.
            const float half = 0.0156f, back = -0.02f, front = 0.02f;
            markerMesh = new Mesh { name = "Photo marker" };
            markerMesh.SetVertices(new List<Vector3>
            {
                new Vector3(-half, -half, back), new Vector3(half, -half, back),
                new Vector3(half, half, back), new Vector3(-half, half, back),
                new Vector3(0f, 0f, front),
            });
            markerMesh.SetIndices(new[] { 0, 1, 1, 2, 2, 3, 3, 0, 0, 4, 1, 4, 2, 4, 3, 4 },
                MeshTopology.Lines, 0);
        }

        void Mark()
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null || markerMaterial == null) return;
            var marker = new GameObject("Photo");
            marker.transform.SetParent(markers, false);
            marker.transform.SetPositionAndRotation(head.position, head.rotation);
            marker.AddComponent<MeshFilter>().sharedMesh = markerMesh;
            var drawn = marker.AddComponent<MeshRenderer>();
            drawn.sharedMaterial = markerMaterial;
            drawn.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            drawn.receiveShadows = false;
        }

        void ClearMarkers()
        {
            if (markers == null) return;
            for (int i = markers.childCount - 1; i >= 0; i--) Destroy(markers.GetChild(i).gameObject);
        }

        static bool CamerasAllowed()
        {
            foreach (string permission in CameraPermissions)
            {
                if (!Permission.HasUserAuthorizedPermission(permission)) return false;
            }
            return true;
        }

        void AskForCameras()
        {
            if (CamerasAllowed()) return;
            var callbacks = new PermissionCallbacks();
            // The camera subsystem looks at the permission when it starts: start it again.
            callbacks.PermissionGranted += permission =>
            {
                Debug.Log($"[darkroom] permission granted: {permission}");
                if (!CamerasAllowed() || cameraManager == null) return;
                cameraManager.enabled = false;
                cameraManager.enabled = true;
                Note = "";
            };
            callbacks.PermissionDenied += permission =>
            {
                Debug.Log($"[darkroom] permission denied: {permission}");
                Note = "no camera permission: scanning is off";
            };
            Permission.RequestUserPermissions(CameraPermissions, callbacks);
        }

        /// <summary>Start a scan, or finish the one being made.</summary>
        /// <summary>
        /// What the trigger asks for: start a scan, or finish the one being made. A trigger
        /// is easily pulled by accident, so anything that would end something under way is
        /// asked about first: finishing a scan, and starting one over a scene that is being
        /// trained or shown. While a scan is being sent it does nothing at all.
        /// </summary>
        public void Request()
        {
            toggledAt = Time.unscaledTimeAsDouble;
            Debug.Log($"[darkroom] trigger, while {State}");
            if (State == Phase.Scanning)
            {
                Menu.Ask(Settings.Say("Finish the scan?", "结束扫描?"),
                    Settings.Say($"{Photos} photos taken. They will be sent and trained.", $"已拍 {Photos} 张照片,将发送并开始训练。"),
                    FinishNow);
            }
            else if (State == Phase.Idle)
            {
                string training = viewer.Status.state;
                if (viewer.HasScene || training == "training" || training == "loading")
                {
                    Menu.Ask(Settings.Say("Start a new scan?", "开始新的扫描?"),
                        Settings.Say("Training stops and the scene on show is discarded.", "当前的训练会停止,显示中的场景会被丢弃。"),
                        Begin);
                }
                else Begin();
            }
            else
            {
                Note = Settings.Say("The scan is being sent. Thumbstick press: give it up", "扫描正在发送。按下摇杆可放弃");
            }
        }

        /// <summary>Finish the scan being made, with no question asked.</summary>
        public void FinishNow()
        {
            toggledAt = Time.unscaledTimeAsDouble;
            if (State == Phase.Scanning) Finish();
        }

        void Begin()
        {
            if (!CamerasAllowed())
            {
                Note = "allow the headset cameras, then pull the trigger again";
                AskForCameras();
                return;
            }
            // A scan is no use without the server: say why rather than take photos that
            // cannot go anywhere.
            if (viewer.Connection != DarkroomViewer.Link.Ok)
            {
                Note = viewer.Connection == DarkroomViewer.Link.Checking
                    ? Settings.Say("Still checking the connection: try again in a moment", "还在检查连接,请稍后再试")
                    : Settings.Say("No connection to the server: cannot scan", "没有连上服务器,无法扫描");
                viewer.CheckConnection();
                return;
            }
            viewer.ForgetScene(); // the real room has to be visible to scan it
            scanId = "scan-" + DateTime.Now.ToString("HHmmss", CultureInfo.InvariantCulture);
            Clear();
            State = Phase.Scanning;
            Debug.Log($"[darkroom] scan {scanId} started");
        }

        void Finish()
        {
            State = Phase.Sending;
            Debug.Log($"[darkroom] scan {scanId}: {Photos} photos, {poses.Count} poses, {Sent} sent so far");
        }

        /// <summary>Give the scan up, wherever it has got to.</summary>
        public void Abort()
        {
            if (State != Phase.Idle) Debug.Log($"[darkroom] scan {scanId} abandoned while {State}");
            Clear();
            foreach (var (request, _) in sending)
            {
                request.Abort();
                request.Dispose();
            }
            sending.Clear();
            // The head's path too: left to arrive late it would start training a scan that
            // was given up, over whatever is being done by then.
            if (pathRequest != null)
            {
                pathRequest.Abort();
                pathRequest.Dispose();
                pathRequest = null;
            }
            pathBody = null;
            State = Phase.Idle;
        }

        void Clear()
        {
            ClearMarkers();
            poses.Clear();
            DropTaken();
            waiting.Clear();
            photoTimes.Clear();
            Photos = Sent = Lost = 0;
            freshAt = NowMs;
            sendAfter = 0.0;
            numbers[0] = numbers[1] = 0;
            lastStamp[0] = lastStamp[1] = 0.0;
            photoAt = 0.0;
            Note = "";
            ServerStep = "";
        }

        void DropTaken()
        {
            while (taken.Count > 0) taken.Dequeue().image.Dispose();
        }

        void Update()
        {
            // Shown while a scan is being made and prepared; gone once its scene is there.
            if (markers != null) markers.gameObject.SetActive(State != Phase.Idle || !viewer.HasScene);
            NotePose();
            if (State == Phase.Scanning && !Full && !TooFast && taken.Count == 0
                && encoding < MaxEncoding && NowMs - photoAt >= EveryMs)
            {
                photoAt = NowMs;
                Guard("taking a photo", Photograph);
            }
            if (taken.Count > 0) Guard("converting a photo", ConvertOne);
            Send();
            bool idle = taken.Count == 0 && encoding == 0 && waiting.Count == 0 && sending.Count == 0;
            if (State == Phase.Sending && idle) SendPath();
            if (State == Phase.Preparing)
            {
                SendPathWhenDue();
                if (pathBody == null && State == Phase.Preparing) FollowServer();
            }
        }

        // Whatever goes wrong with one photo, the scan carries on and says what it was.
        void Guard(string doing, Action action)
        {
            try
            {
                action();
            }
            catch (Exception error)
            {
                Note = $"{doing}: {error.Message}";
                Debug.LogWarning($"[darkroom] {doing} failed: {error}");
            }
        }

        // ---- the head's path

        void NotePose()
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null) return;
            double now = NowMs;
            Vector3 p = head.position;
            Quaternion q = head.rotation;
            if (lastPoseMs > 0.0 && now > lastPoseMs)
            {
                float speed = Quaternion.Angle(lastRotation, q) / (float)((now - lastPoseMs) / 1000.0);
                Turning = 0.8f * Turning + 0.2f * speed;
            }
            lastRotation = q;
            lastPoseMs = now;
            // WebXR's axes: z towards the viewer. Mirroring z also reverses a rotation's sense.
            if (State == Phase.Scanning) poses.Add(new double[] { now, p.x, p.y, -p.z, -q.x, -q.y, q.z, q.w });
        }

        // ---- photos

        void Photograph()
        {
            var cameras = cameraManager != null ? cameraManager.subsystem as MetaOpenXRCameraSubsystem : null;
            int before = taken.Count;
            if (cameras != null)
            {
                if (cameras.TryAcquireLatestStereoCpuImagePair(out var pair))
                {
                    Keep(cameras, 0, pair.leftEyeImageCinfo);
                    Keep(cameras, 1, pair.rightEyeImageCinfo);
                }
                if (taken.Count == before)
                {
                    // When the two cameras' pictures cannot be matched the pair handed out
                    // is the previous one again: ask each camera for its own newest.
                    if (cameras.TryAcquireLatestCpuImageForPosition(
                            MetaOpenXRCameraSubsystem.CameraPosition.LeftEye, out var left))
                    {
                        Keep(cameras, 0, left);
                    }
                    if (cameras.TryAcquireLatestCpuImageForPosition(
                            MetaOpenXRCameraSubsystem.CameraPosition.RightEye, out var right))
                    {
                        Keep(cameras, 1, right);
                    }
                }
            }
            if (taken.Count > before)
            {
                freshAt = NowMs;
                if (Note.StartsWith("the cameras", StringComparison.Ordinal)) Note = "";
                return;
            }
            // Nothing new. After the headset has slept the cameras can stay silent until
            // they are started again, so do that rather than wait for ever.
            if (NowMs - freshAt > StaleMs)
            {
                Note = cameras == null ? "the cameras are not running: starting them"
                    : "the cameras give no new picture: starting them again";
                RestartCameras();
                freshAt = NowMs;
            }
        }

        void RestartCameras()
        {
            if (cameraManager == null) return;
            cameraManager.enabled = false;
            cameraManager.enabled = true;
            Debug.Log("[darkroom] cameras started again");
        }

        // Taking the headset off pauses the app; the cameras do not always come back with it.
        void OnApplicationPause(bool paused)
        {
            if (!paused && CamerasAllowed()) RestartCameras();
        }

        void Keep(MetaOpenXRCameraSubsystem cameras, int side, XRCpuImage.Cinfo info)
        {
            var image = new XRCpuImage(cameras.cpuImageApi, info);
            if (!image.valid || image.timestamp == lastStamp[side]) // nothing new
            {
                image.Dispose();
                return;
            }
            lastStamp[side] = image.timestamp;
            taken.Enqueue((side, image));
            if (side == 0) Mark();
        }

        void ConvertOne()
        {
            var (side, image) = taken.Dequeue();
            using (image)
            {
                var cameras = cameraManager.subsystem as MetaOpenXRCameraSubsystem;
                double takenAt = NowMs - AgeMs(image.timestamp);
                float scale = Mathf.Min(1f, (float)MaxSide / Mathf.Max(image.width, image.height));
                int width = Mathf.RoundToInt(image.width * scale), height = Mathf.RoundToInt(image.height * scale);
                string name = side == 0 ? "left" : "right";
                var query = new StringBuilder();
                query.AppendFormat(CultureInfo.InvariantCulture, "/scan/frame?id={0}&side={1}&n={2}&t={3:F3}&w={4}&h={5}",
                    scanId, name, numbers[side]++, takenAt, width, height);
                var position = side == 0 ? MetaOpenXRCameraSubsystem.CameraPosition.LeftEye
                    : MetaOpenXRCameraSubsystem.CameraPosition.RightEye;
                XRCameraIntrinsics lens = default;
                bool known = cameras != null && cameras.TryGetIntrinsicsForPosition(position, out lens)
                    && lens.resolution.x > 0;
                if (known)
                {
                    // The camera's own numbers for its picture, scaled as the picture is.
                    float sx = (float)width / lens.resolution.x, sy = (float)height / lens.resolution.y;
                    query.AppendFormat(CultureInfo.InvariantCulture, "&fx={0:F3}&fy={1:F3}&cx={2:F3}&cy={3:F3}",
                        lens.focalLength.x * sx, lens.focalLength.y * sy,
                        lens.principalPoint.x * sx, lens.principalPoint.y * sy);
                }
                long began = System.Diagnostics.Stopwatch.GetTimestamp();
                // The JPEG encoder takes rows bottom first, as Unity's textures are, so the
                // picture is flipped top to bottom here: MirrorX, a mirror about the x axis.
                // (MirrorY flips left to right. With it the photos went out turned half way
                // round, and the scene trained from them stood on its head.)
                var conversion = new XRCpuImage.ConversionParams(image, TextureFormat.RGB24,
                    XRCpuImage.Transformation.MirrorX)
                {
                    outputDimensions = new Vector2Int(width, height),
                };
                byte[] rgb;
                using (var buffer = new NativeArray<byte>(image.GetConvertedDataSize(conversion), Allocator.Temp))
                {
                    image.Convert(conversion, new NativeSlice<byte>(buffer));
                    rgb = buffer.ToArray();
                }
                if (numbers[side] == 1)
                {
                    double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - began) * 1000.0
                        / System.Diagnostics.Stopwatch.Frequency;
                    Debug.Log($"[darkroom] {name} camera: {image.width}x{image.height} {image.format},"
                        + (known ? $" focal {lens.focalLength}, centre {lens.principalPoint}, of {lens.resolution};"
                                 : " no intrinsics;")
                        + $" sent as {width}x{height}; converted in {ms:F1} ms; clock: {imageClock}");
                }
                Photos++;
                photoTimes.Add(takenAt - LatencyMs);
                encoding++;
                string path = query.ToString();
                Task.Run(() =>
                {
                    byte[] jpeg = null;
                    try
                    {
                        jpeg = ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_UNorm,
                            (uint)width, (uint)height, 0, JpegQuality);
                    }
                    catch (Exception error)
                    {
                        Debug.LogWarning($"[darkroom] a photo could not be encoded: {error.Message}");
                    }
                    encoded.Enqueue(new Photo { query = path, jpeg = jpeg });
                });
            }
        }

        /// <summary>
        /// How long ago a picture was taken. Its timestamp is in seconds on a clock the
        /// camera chose; which one is found from the first picture, as the clock on which it
        /// is a moment ago: since boot, since boot not counting sleep, or the calendar.
        /// </summary>
        double AgeMs(double stamp)
        {
            double mono = NowMs / 1000.0, boot = mono, unix = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
#if UNITY_ANDROID && !UNITY_EDITOR
            using (var clock = new AndroidJavaClass("android.os.SystemClock"))
            {
                boot = clock.CallStatic<long>("elapsedRealtimeNanos") / 1e9;
            }
#endif
            var clocks = new (string name, double now)[] { ("since boot", boot), ("awake since boot", mono), ("calendar", unix) };
            foreach (var (name, now) in clocks)
            {
                if (imageClock.Length > 0 && imageClock != name) continue;
                double age = now - stamp;
                if (age < -0.05 || age > 2.0) continue;
                if (imageClock.Length == 0) Debug.Log($"[darkroom] picture clock: {name}, {age * 1000.0:F0} ms old");
                imageClock = name;
                return Math.Max(0.0, age * 1000.0);
            }
            if (imageClock.Length == 0)
            {
                imageClock = "unknown";
                Debug.LogWarning($"[darkroom] picture timestamp {stamp} matches no clock"
                    + $" (boot {boot:F3}, awake {mono:F3}, calendar {unix:F3}); assuming 50 ms old");
            }
            return 50.0;
        }

        void Send()
        {
            while (encoded.TryDequeue(out var photo))
            {
                encoding--;
                if (State == Phase.Idle) continue; // the scan was given up meanwhile
                if (photo.jpeg == null) Photos--; // never became a photo
                else waiting.Enqueue(photo);
            }
            for (int i = sending.Count - 1; i >= 0; i--)
            {
                var (request, photo) = sending[i];
                if (!request.isDone) continue;
                // 400 is the server saying it has this photo already: an earlier try arrived.
                if (request.result == UnityWebRequest.Result.Success || request.responseCode == 400)
                {
                    Sent++;
                    if (Sent == 1) Debug.Log("[darkroom] the first photo has reached the server");
                }
                else
                {
                    // Wait a moment before sending anything more: a link that is down fails
                    // at once, and would use up every try in a second.
                    sendAfter = NowMs + RetryAfterMs;
                    Note = $"the server cannot be reached: {request.error}";
                    if (photo.tries < Tries)
                    {
                        waiting.Enqueue(photo);
                    }
                    else
                    {
                        Lost++;
                        Debug.LogWarning($"[darkroom] a photo was not sent after {Tries} tries:"
                            + $" {request.responseCode} {request.error}");
                    }
                }
                request.Dispose();
                sending.RemoveAt(i);
            }
            while (NowMs >= sendAfter && sending.Count < MaxSending && waiting.Count > 0)
            {
                Photo photo = waiting.Dequeue();
                photo.tries++;
                var request = viewer.Stream.Request(photo.query, "POST", photo.jpeg, "image/jpeg");
                request.downloadHandler = new DownloadHandlerBuffer();
                request.timeout = 120;
                request.SendWebRequest();
                sending.Add((request, photo));
            }
        }

        // ---- the end of a scan

        void SendPath()
        {
            // The server only looks up the head at the moment of each photo, so only the
            // poses around those moments are sent: a few hundred kilobytes, where every
            // pose of a long scan is several megabytes and minutes on a slow link.
            photoTimes.Sort();
            var body = new StringBuilder(64 * 1024);
            body.Append("{\"poses\":[");
            int kept = 0, next = 0;
            foreach (double[] row in poses)
            {
                while (next < photoTimes.Count && photoTimes[next] < row[0] - PoseMarginMs) next++;
                if (next >= photoTimes.Count) break;
                if (photoTimes[next] > row[0] + PoseMarginMs) continue; // no photo near this pose
                body.Append(kept++ == 0 ? "[" : ",[");
                body.Append(row[0].ToString("F2", CultureInfo.InvariantCulture));
                for (int k = 1; k < row.Length; k++)
                {
                    body.Append(',').Append(row[k].ToString(k < 4 ? "F4" : "F6", CultureInfo.InvariantCulture));
                }
                body.Append(']');
            }
            body.AppendFormat(CultureInfo.InvariantCulture,
                "],\"options\":{{\"steps\":{0},\"cap\":{2},\"timebase\":\"unity\",\"latency_ms\":{1},\"record\":false}}}}",
                Settings.Steps, LatencyMs, Settings.Cap);
            pathBody = Encoding.UTF8.GetBytes(body.ToString());
            Debug.Log($"[darkroom] scan {scanId}: {Sent} photos sent, {Lost} lost; sending {kept} of {poses.Count} poses,"
                + $" {pathBody.Length / 1024} kB");
            poses.Clear();
            pathTries = 0;
            pathAt = 0.0;
            ServerStep = "path";
            State = Phase.Preparing;
        }

        // Sends the head's path, again if it does not arrive: a scan is not to be lost to
        // one dropped request after all its photos have gone up.
        void SendPathWhenDue()
        {
            if (pathBody == null) return;
            if (pathRequest != null)
            {
                if (!pathRequest.isDone) return;
                bool arrived = pathRequest.result == UnityWebRequest.Result.Success;
                string error = $"{pathRequest.responseCode} {pathRequest.error}";
                pathRequest.Dispose();
                pathRequest = null;
                if (arrived)
                {
                    pathBody = null;
                    ServerStep = "sent";
                    Debug.Log($"[darkroom] scan {scanId}: the head's path has reached the server");
                    return;
                }
                Debug.LogWarning($"[darkroom] the head's path was not sent (try {pathTries}): {error}");
                if (pathTries >= Tries)
                {
                    Note = Settings.Say("The scan could not be sent: ", "扫描没能发出去:") + error;
                    pathBody = null;
                    State = Phase.Idle;
                    return;
                }
                pathAt = NowMs + RetryAfterMs;
            }
            if (NowMs < pathAt) return;
            pathTries++;
            pathRequest = viewer.Stream.Request($"/scan/finish?id={scanId}", "POST", pathBody);
            pathRequest.downloadHandler = new DownloadHandlerBuffer();
            pathRequest.timeout = 120;
            pathRequest.SendWebRequest();
        }

        [Serializable]
        class ScanStatus
        {
            public string id = "", state = "", message = "";
        }

        void FollowServer()
        {
            if (statusRequest != null && statusRequest.isDone)
            {
                if (statusRequest.result == UnityWebRequest.Result.Success)
                {
                    var status = JsonUtility.FromJson<ScanStatus>(statusRequest.downloadHandler.text);
                    if (status != null && status.id == scanId)
                    {
                        if (status.state != ServerStep) Debug.Log($"[darkroom] scan {scanId}: server says {status.state} {status.message}");
                        ServerStep = status.state;
                        if (status.state == "error")
                        {
                            Note = "scan failed: " + status.message;
                            State = Phase.Idle;
                        }
                        else if (status.state == "training")
                        {
                            State = Phase.Idle;
                        }
                    }
                }
                statusRequest.Dispose();
                statusRequest = null;
            }
            if (statusRequest == null && State == Phase.Preparing && Time.unscaledTimeAsDouble >= statusAt)
            {
                statusAt = Time.unscaledTimeAsDouble + 0.6;
                statusRequest = viewer.Stream.Request("/scan/status");
                statusRequest.downloadHandler = new DownloadHandlerBuffer();
                statusRequest.SendWebRequest();
            }
        }
    }
}
