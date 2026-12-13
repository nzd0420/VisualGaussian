using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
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
    ///
    /// Once the scene is training the wearer can walk on, into a room the scan did not
    /// cover, and need press nothing: wherever the head sees the place from somewhere no
    /// photo was taken, the app takes one, and sends it with the piece of the head's path
    /// around it (POST /scan/path, about once a second). The server gives each its pose
    /// and adds it to the run in progress, so the scene grows where the wearer goes.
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
        // A pose is noted when its frame is being drawn, but it is the head predicted for
        // when that frame reaches the eyes, a little later. How much later is not one
        // number: 27 ms measured on a scan (scripts/calibrate_scan.py, 106 photos), when
        // nothing but the room is shown; some 40 ms more once a scene of several hundred
        // thousand Gaussians is drawn and frames take longer. Photos added while the
        // scene trained were therefore given the head of 40 ms later: 1 to 5 degrees out
        // when the head was turning (scripts/pose_check.py on a real walk), which no
        // training fits. So each pose is noted with the moment it is for (PoseMs), and a
        // photo's pose is looked up at the photo's own time, this much earlier: nothing,
        // until it is measured again with poses noted so.
        const float LatencyMs = 0f;
        // Without that moment from the headset: what it is on a scan.
        const float AheadMs = 27f;
        // When a picture was taken: this long before its own timestamp. The timestamp
        // (in nanoseconds on this headset: the app used to compare it as seconds, found no
        // clock it fitted, and took every picture to be 50 ms old) says a picture is some
        // 32 ms old when the app has it, from 23 to 57. Set against the cameras that
        // COLMAP worked out from the pictures themselves (a scan of 244 photos, 12
        // December 2026), the photos were taken 16.0 ms before
        // their timestamps, known to 0.4; and with their moments taken so, what was left
        // between the head's path and the pictures was 0.16 degrees, against 0.21 with
        // every picture taken to be 50 ms old, which was right on the average and 5 ms out
        // for a photo. What moment of the exposure a timestamp marks is not written
        // anywhere, and another headset's need not be this one's: the figure is of the
        // one headset. Nothing measures it again on a scan. The same scan with its photos
        // stamped 30 ms out trained to within 0.1 dB of itself stamped right: what the
        // training learns of each moment's pose took that up.
        const float StampLeadMs = 16f;
        // Without a timestamp that can be read: a picture is from this long before the app has it.
        const float PictureAgeMs = 50f;

        // Photos added while the scene trains.
        const float MoreEveryMs = 450f;  // between photos: as often as in a scan at most
        // How much a photo counts for a view near its own: wholly at its own place looking
        // its own way, less with distance and with turning, nothing from this far or
        // turned this much. A view with photos that count for less than `Covered` between
        // them is one to photograph. While the scene trains a photo covers 0.15 m on its
        // own, or 30 degrees: walking gives photos as close together as a scan's.
        const float NearMetres = 0.3f, AlikeDegrees = 60f, Covered = 0.5f;
        // And none is added until the head has gone this far from where the last photo
        // was taken: turning on the spot shows new views but gives nothing to measure
        // their distance by, and what is built from such photos hangs in the air.
        const float WalkedMetres = 0.15f;
        // In a scan a photo covers 0.1 m, or 10 degrees: moving slowly it is one every
        // `EveryMs` as it always was, and standing still it is none, where it used to be
        // the same photo twice a second for as long as one stood.
        const float ScanNearMetres = 0.2f, ScanAlikeDegrees = 20f;
        // Photos not yet sent, and the depth that goes with them: more than this, take none.
        const int MaxBehind = 18;
        const float PieceEveryMs = 1000f; // between pieces of the head's path
        const float PieceForMs = 6000f;   // after a photo, pieces go on being sent this long
        const float PathKeptMs = 1500f;   // of the head's path, while no photo needs it

        static readonly string[] CameraPermissions =
            { "horizonos.permission.HEADSET_CAMERA", "android.permission.CAMERA" };

        public enum Phase { Idle, Scanning, Sending, Preparing }

        [SerializeField] DarkroomViewer viewer;
        [SerializeField] ARCameraManager cameraManager;
        [SerializeField] Material markerMaterial;
        [SerializeField] Depth depth;

        // A small wire pyramid where each photo was taken, pointing the way the head looked,
        // so the wearer can see what has been covered. They go when the scene appears.
        Transform markers;
        Mesh markerMesh;

        readonly List<double[]> poses = new List<double[]>();
        // A picture waits here to be converted, one a frame: converting takes a few
        // milliseconds of the main thread, and two at once would cost a frame.
        readonly Queue<(int side, XRCpuImage image, bool more, double takenAt, string head, double stampAge, int number)> taken
            = new Queue<(int, XRCpuImage, bool, double, string, double, int)>();
        // What each picture's timestamp says of its age, photo by photo, for the log:
        // " L12:31.4 R12:31.6", the camera, the photo's number and milliseconds.
        readonly StringBuilder stamps = new StringBuilder();
        int stampsNoted;
        // Taking photos does not wait for the link: they queue here and go out behind.
        readonly ConcurrentQueue<Photo> encoded = new ConcurrentQueue<Photo>();
        readonly Queue<Photo> waiting = new Queue<Photo>();
        readonly List<(UnityWebRequest request, Photo photo)> sending = new List<(UnityWebRequest, Photo)>();
        readonly double[] lastStamp = new double[2];
        int nextNumber;                         // the number the next moment's photos go under
        readonly int[] photosOf = new int[2];   // photos taken with each camera in this scan
        InputAction trigger;
        UnityWebRequest statusRequest;
        string scanId = "";
        double photoAt, toggledAt = -10.0, statusAt;
        Quaternion lastRotation;
        double lastPoseMs;
        string poseClock = "";
        double bootAheadMs, bootAheadAt = -1e9, aheadSaidAt;
        float aheadMost;
        // The head at a photo's own moment, asked of the headset (HeadTrack). `shownNs` is
        // the moment this frame is for on the headset's clock and `shownMs` the same on
        // NowMs's, which is how a photo's moment is put on the headset's clock. The pose
        // the headset gives is set beside each frame's own, asked for the same moment:
        // `headTurn` and `headShift` are what lies between the two, which is kept and
        // added, and `headOff`, `headOffMm` how far a frame's is from what is kept.
        long shownNs;
        double shownMs;
        bool shownKnown, headKnown;
        Quaternion headTurn = Quaternion.identity;
        Vector3 headShift;
        float headOff, headOffMm;
        int headGiven, headMissed, headFrames, headless;
        int encoding;
        bool noDepth; // the server has refused depth: none is sent
        string imageClock = "";

        struct Photo
        {
            public string query;
            public byte[] jpeg;
            public int tries;
            public bool more;      // added while the scene trains, not part of the scan
            public int generation; // of the scan it was taken for
            public bool depth;     // not a photo: the depth sensor's points for one (Depth)
        }

        // Counts the scans begun or given up, so that a photo still being encoded or sent
        // when its scan ends is known for a stray and dropped.
        int generation;

        // Where the head was at each photo, and which way it looked: what has been covered.
        readonly List<(Vector3 position, Vector3 forward)> views = new List<(Vector3, Vector3)>();
        bool asking;          // the server is being asked whether this scan takes more photos
        UnityWebRequest moreRequest;
        byte[] moreBody;      // the piece of path on its way, kept until it has arrived
        double moreAt, moreUntil, flashUntil, addingAt;
        int moreTries;
        Transform flash;

        [Serializable]
        class MoreReport
        {
            public bool open;
            public int added, waiting, dropped;
            public string reason = "";
        }

        /// <summary>The scan has gone to the server, which has begun to train it, and nothing
        /// of the scene has come back yet: there is something under way that the panel
        /// has to say and the trigger must not start over without asking. (The server's own
        /// status is asked for every two seconds, and is still the last run's for a moment.)</summary>
        public bool Handed
        {
            get
            {
                if (!handed) return false;
                double since = NowMs - handedAt;
                string training = viewer != null ? viewer.Status.state : "";
                // Over once a frame of the scene is here; or once the server's status, given
                // time to be this run's, says the run has ended with none; or after two
                // minutes of nothing, whatever the reason.
                if ((viewer != null && viewer.HasScene) || since > 120000.0
                    || (since > 5000.0 && training != "training" && training != "loading"))
                {
                    handed = false;
                }
                return handed;
            }
        }

        bool handed;
        double handedAt;

        /// <summary>The scan is training and the server takes more photos for it.</summary>
        public bool Adding { get; private set; }
        /// <summary>Photos taken since the scan was finished, and how many of them have
        /// reached the server, and how many are now in the training.</summary>
        public int MoreTaken { get; private set; }
        public int MoreSent { get; private set; }
        public int Added { get; private set; }
        /// <summary>Why no more photos are added, when the server has said so.</summary>
        public string AddingEnded { get; private set; } = "";

        public Phase State { get; private set; } = Phase.Idle;
        public int Photos { get; private set; }
        /// <summary>Photos of this scan that have reached the server.</summary>
        public int Sent { get; private set; }
        public float Turning { get; private set; }
        /// <summary>How far ahead of now the head pose of a frame is predicted, in ms.</summary>
        public float Ahead { get; private set; }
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
        bool askMore; // the scan was sent asking that photos can be added while it trains
        public bool TooFast => Turning > MaxTurn;
        /// <summary>No photo is taken while the menu or a question is open: the wearer is
        /// looking at that and pointing a controller at it, and a photo then would be of the
        /// controller, held up in front of the cameras.</summary>
        public bool Held => Menu.HasInput || NowMs < heldUntil;
        /// <summary>In a scan: this view is photographed already, and none is taken until
        /// the head moves on or turns.</summary>
        public bool Repeating { get; private set; }

        double heldUntil; // and for a moment after it closes, while the hand comes down
        Vector3 lastPhotoAt; // where the head was for the last photo, in the room
        public bool Full => Photos >= Settings.MaxPhotos;
        /// <summary>Depth captures of this scan that have reached the server, and why there
        /// are none when there are none.</summary>
        public int DepthSent { get; private set; }
        public string DepthTrouble => depth == null ? Settings.Say("off", "关")
            : noDepth ? Settings.Say("the server takes none", "服务器不收") : depth.Trouble;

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
            if (cameraManager != null) cameraManager.frameReceived += CameraFrame;
        }

        void OnDisable()
        {
            trigger?.Dispose();
            if (viewer != null) viewer.WasReset -= Abort;
            if (cameraManager != null) cameraManager.frameReceived -= CameraFrame;
            DropTaken();
        }

        // How long the cameras expose a picture, if they say: a picture is of the middle of
        // its exposure, so with this its moment could be worked out from its timestamp
        // rather than measured. Whether this headset says is not known until it is asked
        // on one: the first frames say so in the log, and each photo's line of "picture
        // stamps" has it after an e.
        double exposureMs = double.NaN;
        int cameraFrames;

        void CameraFrame(ARCameraFrameEventArgs frame)
        {
            exposureMs = frame.exposureDuration.HasValue ? frame.exposureDuration.Value * 1000.0 : double.NaN;
            if (++cameraFrames != 60) return;
            Debug.Log("[darkroom] camera frames: exposure "
                + (frame.exposureDuration.HasValue ? $"{exposureMs:F2} ms" : "not said")
                + ", exposure offset " + (frame.exposureOffset.HasValue ? $"{frame.exposureOffset.Value:F2}" : "not said")
                + ", timestamp " + (frame.timestampNs.HasValue ? $"{frame.timestampNs.Value} ns" : "not said"));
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
            // The same shape at the edge of the view, for an instant, says a photo was
            // added: the only sign there is, as nothing was pressed to take it.
            flash = new GameObject("Photo added").transform;
            flash.gameObject.AddComponent<MeshFilter>().sharedMesh = markerMesh;
            var drawn = flash.gameObject.AddComponent<MeshRenderer>();
            drawn.sharedMaterial = markerMaterial;
            drawn.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            drawn.receiveShadows = false;
            flash.gameObject.SetActive(false);
        }

        void Flash()
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            bool lit = Adding && head != null && markerMaterial != null && NowMs < flashUntil;
            if (flash.gameObject.activeSelf != lit) flash.gameObject.SetActive(lit);
            if (!lit) return;
            if (flash.parent != head)
            {
                flash.SetParent(head, false);
                flash.localPosition = new Vector3(0.17f, -0.13f, 0.6f); // low on the right
                flash.localRotation = Quaternion.identity;
                flash.localScale = Vector3.one * 0.8f;
            }
        }

        void Mark()
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null || markerMaterial == null) return;
            var marker = new GameObject("Photo");
            marker.transform.SetParent(markers, false);
            // In the room's coordinates, as the photos are: the markers stay on the room.
            marker.transform.localPosition = Room.Point(head.position);
            marker.transform.localRotation = Room.Rotation(head.rotation);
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

        internal static bool CamerasAllowed()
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
                if (viewer.HasScene || training == "training" || training == "loading" || Handed)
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
            if (Pairing.Active)
            {
                // The cameras are busy looking for a computer's code, and what would be
                // scanned might go to a computer about to be given up.
                // The status panel says so already.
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
            Clear();
            // The scan, and what is added to it later, is in the room's coordinates: the
            // headset's own can move under it (Room).
            if (Camera.main != null) Room.Hold(Camera.main.transform.position);
            scanId = "scan-" + DateTime.Now.ToString("HHmmss", CultureInfo.InvariantCulture);
            State = Phase.Scanning;
            Debug.Log($"[darkroom] scan {scanId} started");
        }

        void Finish()
        {
            State = Phase.Sending;
            Debug.Log($"[darkroom] scan {scanId}: {Photos} photos, {poses.Count} poses, {Sent} sent so far");
            SayStamps();
        }

        /// <summary>Give the scan up, wherever it has got to.</summary>
        public void Abort()
        {
            if (State != Phase.Idle) Debug.Log($"[darkroom] scan {scanId} abandoned while {State}");
            Clear();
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
            stamps.Clear();
            stampsNoted = 0;
            waiting.Clear();
            // Photos on their way belong to what is being cleared: one arriving later
            // would be counted for the scan that comes next.
            foreach (var (request, _) in sending)
            {
                request.Abort();
                request.Dispose();
            }
            sending.Clear();
            generation++;
            photoTimes.Clear();
            views.Clear();
            StopAdding("");
            AddingEnded = "";
            MoreTaken = MoreSent = Added = 0;
            Photos = Sent = Lost = 0;
            freshAt = NowMs;
            sendAfter = 0.0;
            nextNumber = 0;
            photosOf[0] = photosOf[1] = 0;
            noDepth = false;
            DepthSent = 0;
            headGiven = headMissed = 0;
            lastStamp[0] = lastStamp[1] = 0.0;
            photoAt = 0.0;
            Note = "";
            ServerStep = "";
            handed = false;
        }

        void DropTaken()
        {
            while (taken.Count > 0) taken.Dequeue().image.Dispose();
        }

        void Update()
        {
            // Shown while a scan is being made and prepared; gone once its scene is there.
            if (markers != null)
            {
                markers.gameObject.SetActive(State != Phase.Idle || !viewer.HasScene);
                Matrix4x4 room = Room.ToWorld;
                markers.SetPositionAndRotation(room.GetColumn(3), room.rotation);
            }
            NotePose();
            if (depth != null) depth.Wanted = State == Phase.Scanning || Adding || asking;
            if (Menu.IsOpen) heldUntil = NowMs + 1200.0;
            Transform eyes = Camera.main != null ? Camera.main.transform : null;
            // In a scan too, only a view that is not photographed already.
            Repeating = State == Phase.Scanning && eyes != null && views.Count > 0
                && Coverage(Room.Point(eyes.position), Room.Direction(eyes.forward),
                            ScanNearMetres, ScanAlikeDegrees) >= Covered;
            bool due = State == Phase.Scanning
                ? !Full && !Held && !Repeating && NowMs - photoAt >= EveryMs
                : WantsMore();
            if (due && !TooFast && taken.Count == 0 && encoding < MaxEncoding)
            {
                // Photos are asked for only when there is something new to take: a long
                // time with none is no sign that the cameras have stopped.
                if (NowMs - photoAt > StaleMs) freshAt = NowMs;
                photoAt = NowMs;
                Guard("taking a photo", Photograph);
            }
            if (taken.Count > 0) Guard("converting a photo", ConvertOne);
            Send();
            AddPath();
            Flash();
            bool idle = taken.Count == 0 && encoding == 0 && waiting.Count == 0 && sending.Count == 0
                && (depth == null || depth.Reading == 0);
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

        [DllImport("UnityOpenXR", EntryPoint = "OpenXRInputProvider_GetPredictedDisplayTime")]
        [return: MarshalAs(UnmanagedType.U1)]
        static extern bool PredictedDisplayTime(out long nanoseconds);

        /// <summary>
        /// The moment the head pose of this frame is for, on the clock of NowMs: when the
        /// frame will reach the eyes, which is what the headset predicts the head for.
        /// </summary>
        double PoseMs(double now)
        {
            double ahead = AheadMs;
            string clock = "assumed";
            shownKnown = false;
#if UNITY_ANDROID && !UNITY_EDITOR
            if (poseClock != "none")
            {
                try
                {
                    if (PredictedDisplayTime(out long nanoseconds) && nanoseconds > 0)
                    {
                        shownNs = nanoseconds;
                        // The headset's time is on one of the two clocks that count from
                        // boot; which, is seen from its being a moment from now.
                        double shown = nanoseconds / 1e6;
                        if (shown - now > -50.0 && shown - now < 300.0)
                        {
                            ahead = shown - now;
                            clock = "awake since boot";
                            shownKnown = true;
                        }
                        else
                        {
                            if (now - bootAheadAt > 5000.0)
                            {
                                using (var system = new AndroidJavaClass("android.os.SystemClock"))
                                {
                                    bootAheadMs = system.CallStatic<long>("elapsedRealtimeNanos") / 1e6 - NowMs;
                                }
                                bootAheadAt = now;
                            }
                            double since = shown - bootAheadMs - now;
                            if (since > -50.0 && since < 300.0)
                            {
                                ahead = since;
                                clock = "since boot";
                                shownKnown = true;
                            }
                        }
                    }
                }
                catch (Exception error) when (error is EntryPointNotFoundException || error is DllNotFoundException)
                {
                    clock = "none";
                }
            }
#endif
            if (clock != poseClock)
            {
                Debug.Log(clock == "assumed" || clock == "none"
                    ? $"[darkroom] poses: the headset does not say when a frame is shown ({clock}): taken as {AheadMs:F0} ms ahead"
                    : $"[darkroom] poses: noted for when their frame is shown, {ahead:F0} ms ahead now (clock: {clock})");
                if (poseClock != "none") poseClock = clock;
            }
            Ahead = 0.95f * Ahead + 0.05f * (float)ahead;
            aheadMost = Mathf.Max(aheadMost, (float)ahead);
            shownMs = now + ahead;
            if ((State == Phase.Scanning || Adding) && now - aheadSaidAt > 10000.0)
            {
                Debug.Log($"[darkroom] poses: {Ahead:F0} ms ahead on average, {aheadMost:F0} at most in the last 10 s");
                Debug.Log(!HeadTrack.Ready
                    ? $"[darkroom] head: the headset is not asked for it at a photo's moment ({HeadTrack.Trouble})"
                    : $"[darkroom] head: asked of the headset for {headGiven} photos, {headMissed} without;"
                      + $" beside a frame's own it is {headOff:F2} deg and {headOffMm:F1} mm out on average"
                      + $" (kept between them: {Quaternion.Angle(Quaternion.identity, headTurn):F2} deg,"
                      + $" {headShift.magnitude * 1000f:F1} mm)");
                aheadSaidAt = now;
                aheadMost = 0f;
                SayStamps();
            }
            return now + ahead;
        }

        /// <summary>
        /// The head at the moment a photo was taken (on NowMs's clock), as the headset
        /// tracked it, written as a pose of the path is: position, then rotation, in the
        /// room and in WebXR's axes. Null when the headset cannot be asked, or when what
        /// it gives does not sit steadily beside the frames' own poses (then something is
        /// not understood, and the server pairs the photo with the path as before).
        /// </summary>
        string HeadAt(double takenAt)
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null || !shownKnown || !headKnown || headOff > 1f || headOffMm > 10f
                || !HeadTrack.At(shownNs - (long)((shownMs - takenAt) * 1e6), out Vector3 position, out Quaternion rotation))
            {
                headMissed++;
                return null;
            }
            headGiven++;
            position += rotation * headShift;
            rotation *= headTurn;
            if (head.parent != null)
            {
                position = head.parent.TransformPoint(position);
                rotation = head.parent.rotation * rotation;
            }
            Vector3 p = Room.Point(position);
            Quaternion q = Room.Rotation(rotation);
            if (!(float.IsFinite(p.x) && float.IsFinite(p.y) && float.IsFinite(p.z) && float.IsFinite(q.x)
                && float.IsFinite(q.y) && float.IsFinite(q.z) && float.IsFinite(q.w)))
            {
                // Not a pose: the server would refuse the photo for it. Sent without, the
                // photo gets its pose from the path as any photo without a head does.
                headGiven--;
                headMissed++;
                return null;
            }
            return string.Format(CultureInfo.InvariantCulture, "{0:F4},{1:F4},{2:F4},{3:F6},{4:F6},{5:F6},{6:F6}",
                p.x, p.y, -p.z, -q.x, -q.y, q.z, q.w);
        }

        void NotePose()
        {
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null) return;
            double now = NowMs;
            double shownAt = PoseMs(now);
            Quaternion turned = head.rotation;
            if (lastPoseMs > 0.0 && now > lastPoseMs)
            {
                float speed = Quaternion.Angle(lastRotation, turned) / (float)((now - lastPoseMs) / 1000.0);
                Turning = 0.8f * Turning + 0.2f * speed;
            }
            lastRotation = turned;
            lastPoseMs = now;
            if (shownKnown && HeadTrack.At(shownNs, out Vector3 askedAt, out Quaternion asked))
            {
                Quaternion back = Quaternion.Inverse(asked);
                Quaternion turn = back * head.localRotation;
                Vector3 shift = back * (head.localPosition - askedAt);
                if (!headKnown)
                {
                    headTurn = turn;
                    headShift = shift;
                    headKnown = true;
                }
                headOff = 0.98f * headOff + 0.02f * Quaternion.Angle(headTurn, turn);
                headOffMm = 0.98f * headOffMm + 0.02f * (shift - headShift).magnitude * 1000f;
                headTurn = Quaternion.Slerp(headTurn, turn, 0.02f);
                headShift = Vector3.Lerp(headShift, shift, 0.02f);
                if (++headFrames == 300)
                {
                    // Once, a few seconds in: whether the headset's answer and the
                    // frames' poses are the same thing, which everything here rests on.
                    Debug.Log($"[darkroom] head: the headset says where it is at a moment; beside a frame's own pose"
                        + $" that is {headOff:F2} deg and {headOffMm:F1} mm out on average over 300 frames"
                        + $" (kept between them: {Quaternion.Angle(Quaternion.identity, headTurn):F2} deg,"
                        + $" {headShift.magnitude * 1000f:F1} mm)");
                }
            }
            else if (++headless == 300)
            {
                Debug.Log($"[darkroom] head: the headset is not asked for it at a photo's moment ({(shownKnown ? HeadTrack.Trouble.Length > 0 ? HeadTrack.Trouble : "it gave no answer" : "no clock for it")})");
            }
            // What is sent is where the head is in the room, not in the headset's
            // coordinates, which can move while the room stays (Room).
            Vector3 p = Room.Point(head.position);
            Quaternion q = Room.Rotation(turned);
            // WebXR's axes: z towards the viewer. Mirroring z also reverses a rotation's sense.
            if (State == Phase.Scanning || Adding || asking)
            {
                // A path that cannot be sent is not kept for ever.
                if (State != Phase.Scanning && poses.Count > 20000) poses.RemoveRange(0, 10000);
                // Two frames can be for one moment when one is late: the first is kept.
                // The last number is how far ahead that moment was, kept with the scan
                // for looking into it afterwards; the server reads the first eight.
                if (poses.Count == 0 || shownAt > poses[poses.Count - 1][0])
                {
                    poses.Add(new double[] { shownAt, p.x, p.y, -p.z, -q.x, -q.y, q.z, q.w, shownAt - now });
                }
            }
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
                    bool gotLeft = Fresh(cameras, 0, pair.leftEyeImageCinfo, out XRCpuImage left);
                    bool gotRight = Fresh(cameras, 1, pair.rightEyeImageCinfo, out XRCpuImage right);
                    Keep(gotLeft, left, gotRight, right);
                }
                if (taken.Count == before)
                {
                    // When the two cameras' pictures cannot be matched the pair handed out
                    // is the previous one again: ask each camera for its own newest.
                    XRCpuImage left = default, right = default;
                    bool gotLeft = cameras.TryAcquireLatestCpuImageForPosition(
                            MetaOpenXRCameraSubsystem.CameraPosition.LeftEye, out var leftInfo)
                        && Fresh(cameras, 0, leftInfo, out left);
                    bool gotRight = cameras.TryAcquireLatestCpuImageForPosition(
                            MetaOpenXRCameraSubsystem.CameraPosition.RightEye, out var rightInfo)
                        && Fresh(cameras, 1, rightInfo, out right);
                    Keep(gotLeft, left, gotRight, right);
                }
            }
            if (taken.Count > before)
            {
                freshAt = NowMs;
                if (Note.StartsWith("the cameras", StringComparison.Ordinal)) Note = "";
                Transform head = Camera.main != null ? Camera.main.transform : null;
                if (head != null)
                {
                    lastPhotoAt = Room.Point(head.position);
                    views.Add((lastPhotoAt, Room.Direction(head.forward)));
                }
                if (State != Phase.Scanning)
                {
                    moreUntil = NowMs + PieceForMs;
                    flashUntil = NowMs + 250.0;
                }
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

        /// <summary>A camera's picture, if it is one not had before.</summary>
        bool Fresh(MetaOpenXRCameraSubsystem cameras, int side, XRCpuImage.Cinfo info, out XRCpuImage image)
        {
            image = new XRCpuImage(cameras.cpuImageApi, info);
            if (!image.valid || image.timestamp == lastStamp[side]) // nothing new
            {
                image.Dispose();
                image = default;
                return false;
            }
            lastStamp[side] = image.timestamp;
            return true;
        }

        /// <summary>
        /// The new pictures of one look at the cameras, each under a number. The server
        /// takes left_0012.jpg and right_0012.jpg for the two photos of one moment: they
        /// share a pose's correction, and one is measured against the other for how far
        /// off things are. So two pictures share a number only if their timestamps say
        /// they are of one moment, and a picture that comes without the other's has a
        /// number to itself. (Each camera used to count its own photos. One picture
        /// without its twin, 159 moments into a walk of 25 minutes, and from there every
        /// left photo went under the number of the right photo of the moment before.)
        /// </summary>
        void Keep(bool gotLeft, XRCpuImage left, bool gotRight, XRCpuImage right)
        {
            bool together = gotLeft && gotRight
                && Math.Abs(StampSeconds(left.timestamp) - StampSeconds(right.timestamp)) <= 0.005;
            if (gotLeft) Keep(0, left, nextNumber);
            if (gotLeft && gotRight && !together) nextNumber++;
            if (gotRight) Keep(1, right, nextNumber);
            if (gotLeft || gotRight) nextNumber++;
        }

        void Keep(int side, XRCpuImage image, int number)
        {
            // Its moment, and the head at that moment, while it is still only just past.
            // The moment is the picture's own timestamp's, a little earlier (StampLeadMs
            // says why); how old the timestamp made it goes with the photo and to the log.
            double stampAge = StampAgeMs(image.timestamp);
            double takenAt = NowMs - (double.IsNaN(stampAge) ? PictureAgeMs : stampAge + StampLeadMs);
            taken.Enqueue((side, image, State != Phase.Scanning, takenAt, HeadAt(takenAt), stampAge, number));
            if (side == 0) Mark();
            if (side == 0 && depth != null && !noDepth) TakeDepth(takenAt);
        }

        /// <summary>A picture's timestamp in seconds, as nanoseconds or as seconds it came.</summary>
        static double StampSeconds(double stamp) => stamp > 1e11 ? stamp / 1e9 : stamp;

        /// <summary>
        /// With a photo, how far off the room is where the depth sensor reaches (Depth):
        /// points, sent as the photo is and under its moment. The server puts new
        /// Gaussians at those distances, and where there are none at what the two cameras
        /// measure, as before.
        /// </summary>
        void TakeDepth(double takenAt)
        {
            bool more = State != Phase.Scanning;
            int taking = generation;
            string query = string.Format(CultureInfo.InvariantCulture, "/scan/depth?id={0}&t={1:F3}", scanId, takenAt);
            depth.Capture(points =>
            {
                if (taking != generation) return; // its scan was given up meanwhile
                if (more ? !Adding : State == Phase.Idle) return;
                waiting.Enqueue(new Photo { query = query, jpeg = points, more = more, generation = taking, depth = true });
            });
        }

        void ConvertOne()
        {
            var (side, image, more, takenAt, headAt, stampAge, number) = taken.Dequeue();
            using (image)
            {
                var cameras = cameraManager.subsystem as MetaOpenXRCameraSubsystem;
                float scale = Mathf.Min(1f, (float)MaxSide / Mathf.Max(image.width, image.height));
                int width = Mathf.RoundToInt(image.width * scale), height = Mathf.RoundToInt(image.height * scale);
                string name = side == 0 ? "left" : "right";
                bool first = photosOf[side]++ == 0;
                NoteStamp(side, number, stampAge);
                var query = new StringBuilder();
                query.AppendFormat(CultureInfo.InvariantCulture, "/scan/frame?id={0}&side={1}&n={2}&t={3:F3}&w={4}&h={5}",
                    scanId, name, number, takenAt, width, height);
                if (headAt != null) query.Append("&head=").Append(headAt);
                // What the camera said of the picture itself, for the server to keep with
                // it: how old its timestamp made it, and how long it was exposed.
                if (!double.IsNaN(stampAge)) query.Append("&age=").Append(stampAge.ToString("F2", CultureInfo.InvariantCulture));
                if (!double.IsNaN(exposureMs)) query.Append("&exp=").Append(exposureMs.ToString("F2", CultureInfo.InvariantCulture));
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
                // And where this camera sits in this headset, which differs from one
                // headset to the next.
                string seat = LensPose.Query(side);
                if (seat != null) query.Append(seat);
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
                if (first)
                {
                    double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - began) * 1000.0
                        / System.Diagnostics.Stopwatch.Frequency;
                    Debug.Log($"[darkroom] {name} camera: {image.width}x{image.height} {image.format},"
                        + (known ? $" focal {lens.focalLength}, centre {lens.principalPoint}, of {lens.resolution};"
                                 : " no intrinsics;")
                        + $" sent as {width}x{height}; converted in {ms:F1} ms; clock: {imageClock}");
                    if (side == 0) Debug.Log("[darkroom] lens pose: " + LensPose.Said);
                }
                if (more) MoreTaken++;
                else
                {
                    Photos++;
                    photoTimes.Add(takenAt - LatencyMs);
                }
                encoding++;
                string path = query.ToString();
                int taking = generation;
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
                    encoded.Enqueue(new Photo { query = path, jpeg = jpeg, more = more, generation = taking });
                });
            }
        }

        /// <summary>
        /// How long ago a picture's timestamp says it was taken, in milliseconds, or NaN
        /// when the timestamp is on no clock found here. It is in seconds by AR Foundation's
        /// word and in nanoseconds as this headset gives it (11088558344000 where a clock
        /// read 11088.6 s): either is taken. The clock is one the camera chose; which, is
        /// found from the first picture, as the clock on which it is a moment ago: since
        /// boot, since boot not counting sleep, or the calendar.
        /// </summary>
        double StampAgeMs(double stamp)
        {
            // A count of seconds this large would be thousands of years: it is nanoseconds.
            bool nanoseconds = stamp > 1e11;
            if (nanoseconds) stamp /= 1e9;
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
                if (imageClock.Length == 0)
                {
                    Debug.Log($"[darkroom] picture clock: {name}, {age * 1000.0:F0} ms old by its timestamp"
                        + $" ({(nanoseconds ? "given in nanoseconds" : "given in seconds")});"
                        + $" a picture's moment is taken as {StampLeadMs:F0} ms before its timestamp");
                }
                imageClock = name;
                return Math.Max(0.0, age * 1000.0);
            }
            if (imageClock.Length == 0)
            {
                imageClock = "unknown";
                Debug.LogWarning($"[darkroom] picture timestamp {stamp:F6} s matches no clock"
                    + $" (boot {boot:F3}, awake {mono:F3}, calendar {unix:F3});"
                    + $" a picture's moment is taken as {PictureAgeMs:F0} ms before the app has it");
            }
            return double.NaN;
        }

        void NoteStamp(int side, int number, double age)
        {
            stamps.Append(side == 0 ? " L" : " R").Append(number).Append(':')
                .Append(double.IsNaN(age) ? "?" : age.ToString("F1", CultureInfo.InvariantCulture));
            if (!double.IsNaN(exposureMs)) stamps.Append('e').Append(exposureMs.ToString("F1", CultureInfo.InvariantCulture));
            if (++stampsNoted >= 24) SayStamps(); // a line of the log is kept to 500 characters
        }

        /// <summary>The photos' timestamps noted since the last time, as one line of the log:
        /// for each, its camera and number and how old its timestamp said it was, in
        /// milliseconds, when the app had it.</summary>
        void SayStamps()
        {
            if (stampsNoted == 0) return;
            Debug.Log("[darkroom] picture stamps (photo: ms old by its timestamp):" + stamps);
            stamps.Clear();
            stampsNoted = 0;
        }

        /// <summary>A photo's request without the head it was to bring.</summary>
        static string WithoutHead(string query)
        {
            int from = query.IndexOf("&head=", StringComparison.Ordinal);
            if (from < 0) return query;
            int to = query.IndexOf('&', from + 1);
            return to < 0 ? query.Substring(0, from) : query.Remove(from, to - from);
        }

        void Send()
        {
            while (encoded.TryDequeue(out var photo))
            {
                encoding--;
                if (photo.generation != generation) continue; // its scan was given up meanwhile
                if (photo.more ? !Adding : State == Phase.Idle) continue;
                if (photo.jpeg != null) waiting.Enqueue(photo);
                else if (photo.more) MoreTaken--; // never became a photo
                else Photos--;
            }
            for (int i = sending.Count - 1; i >= 0; i--)
            {
                var (request, photo) = sending[i];
                if (!request.isDone) continue;
                // A 400 is the server refusing the photo, and its words say why. "already
                // received": an earlier try arrived, and the photo is there. Anything else:
                // the photo is not there, and sent again as it is would be refused again.
                string said = request.responseCode == 400 && request.downloadHandler != null
                    ? request.downloadHandler.text ?? "" : "";
                bool refused = request.responseCode == 400
                    && said.IndexOf("already received", StringComparison.Ordinal) < 0;
                if (refused && photo.query.Contains("&head="))
                {
                    // The one thing a photo need not bring is the head at its moment: it
                    // goes again without, and its pose is found on the path. Not counted
                    // as a try, and no waiting: the link is up, the server answered.
                    Debug.LogWarning($"[darkroom] the server refused a photo ({said.Trim()}): sending it again without its head");
                    photo.query = WithoutHead(photo.query);
                    photo.tries = 0;
                    waiting.Enqueue(photo);
                }
                else if (photo.depth && request.responseCode >= 400 && request.responseCode < 500)
                {
                    // A server that takes no depth, or not this: no more is sent to it,
                    // and the photos go as they always did.
                    if (!noDepth) Debug.LogWarning($"[darkroom] the server takes no depth ({request.responseCode} {said.Trim()}): none is sent");
                    noDepth = true;
                }
                else if (refused)
                {
                    if (!photo.more && !photo.depth) Lost++;
                    Debug.LogWarning($"[darkroom] the server refused a photo, which is not sent again: {said.Trim()}");
                }
                else if (request.result == UnityWebRequest.Result.Success || request.responseCode == 400)
                {
                    if (Note.StartsWith("the server cannot", StringComparison.Ordinal)) Note = "";
                    if (photo.depth) DepthSent++; // not a photo: counted by itself
                    else if (photo.more)
                    {
                        MoreSent++;
                        moreUntil = NowMs + PieceForMs; // its pose comes with a piece of path
                    }
                    else
                    {
                        Sent++;
                        if (Sent == 1) Debug.Log("[darkroom] the first photo has reached the server");
                    }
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
                        if (!photo.more && !photo.depth) Lost++;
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
                var request = viewer.Stream.Request(photo.query, "POST", photo.jpeg,
                    photo.depth ? "application/octet-stream" : "image/jpeg");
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
                "],\"options\":{{\"steps\":{0},\"cap\":{2},\"timebase\":\"unity\",\"latency_ms\":{1},\"record\":false,"
                + "\"topup\":{3}}}}}",
                Settings.Steps, LatencyMs, Settings.Cap, Settings.WalkOn ? "true" : "false");
            askMore = Settings.WalkOn;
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
                            handed = true;
                            handedAt = NowMs;
                            // Whether this server adds photos to a scene in training is
                            // asked, not assumed: an older one would take a photo sent now
                            // for the start of another scan.
                            asking = askMore;
                            addingAt = NowMs; // the head's path is kept from here on
                            moreAt = 0.0;
                            moreTries = 0;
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

        // ---- photos added while the scene trains

        /// <summary>
        /// Whether to take a photo now, the scene being in training: only after walking
        /// on from the last photo, and only of a view that has too few photos near it
        /// (Coverage). In the room that was scanned almost every view has plenty and
        /// none is taken; through the door there are none, and one is taken about every
        /// 0.3 m walked, of whatever is looked at. Standing in one place takes none,
        /// however much the head turns: a place is photographed by walking in it.
        /// </summary>
        bool WantsMore()
        {
            if (!Adding || !Settings.WalkOn || State != Phase.Idle || Held) return false;
            if (NowMs - photoAt < MoreEveryMs || viewer.Connection != DarkroomViewer.Link.Ok) return false;
            // A photo's pose is found between two noted poses: there must be path before it.
            if (NowMs - addingAt < 500.0) return false;
            // Not faster than the link carries them away.
            if (waiting.Count + sending.Count >= MaxBehind) return false;
            Transform head = Camera.main != null ? Camera.main.transform : null;
            if (head == null) return false;
            Vector3 here = Room.Point(head.position);
            if (views.Count > 0 && (here - lastPhotoAt).sqrMagnitude < WalkedMetres * WalkedMetres) return false;
            return Coverage(here, Room.Direction(head.forward), NearMetres, AlikeDegrees) < Covered;
        }

        /// <summary>
        /// How well a view is photographed already: every photo taken, of the scan and
        /// since, counts for as much as it is near and looks the same way, and they add
        /// up. So it is the density of photos round this view, and a place between a few
        /// photos is covered though none of them is close. Stops counting at `Covered`.
        /// </summary>
        float Coverage(Vector3 position, Vector3 forward, float nearMetres, float alikeDegrees)
        {
            float near = nearMetres * nearMetres, least = Mathf.Cos(alikeDegrees * Mathf.Deg2Rad), sum = 0f;
            foreach (var (p, f) in views)
            {
                float apart = (p - position).sqrMagnitude;
                if (apart >= near) continue;
                float along = Vector3.Dot(f, forward);
                if (along <= least) continue;
                float turned = Mathf.Acos(Mathf.Clamp(along, -1f, 1f)) * Mathf.Rad2Deg;
                sum += (1f - Mathf.Sqrt(apart) / nearMetres) * (1f - turned / alikeDegrees);
                if (sum >= Covered) break;
            }
            return sum;
        }

        void StopAdding(string why)
        {
            if (Adding || asking) Debug.Log($"[darkroom] scan {scanId}: no more photos are added"
                + (why.Length > 0 ? $": {why}" : "") + $" ({MoreTaken} taken, {MoreSent} sent, {Added} added)");
            Adding = asking = false;
            AddingEnded = why;
            moreBody = null;
            if (moreRequest != null)
            {
                moreRequest.Abort();
                moreRequest.Dispose();
                moreRequest = null;
            }
        }

        /// <summary>
        /// Sends the head's path in pieces while photos are being added, about one a
        /// second, and reads from each answer how the server is doing with the photos. A
        /// photo is given its pose when the path sent has passed the moment it was taken,
        /// so pieces go on for a few seconds after the last photo, until none is waiting.
        /// With no photo about, nothing is sent, and only the newest of the path is kept.
        /// </summary>
        void AddPath()
        {
            if (!Adding && !asking) return;
            // The run this scan started has gone: reset, stopped, or replaced.
            // (What the app knows of the run is up to two seconds old, so not at the start.)
            string training = viewer.Status.state;
            if (Adding && NowMs - addingAt > 8000.0
                && (training == "idle" || training == "error" || training == "stopped"))
            {
                StopAdding(Settings.Say("the training has ended", "训练已结束"));
                return;
            }
            if (moreRequest != null)
            {
                if (!moreRequest.isDone) return;
                bool arrived = moreRequest.result == UnityWebRequest.Result.Success;
                long code = moreRequest.responseCode;
                string text = arrived ? moreRequest.downloadHandler.text : $"{code} {moreRequest.error}";
                moreRequest.Dispose();
                moreRequest = null;
                if (arrived)
                {
                    moreBody = null;
                    moreTries = 0;
                    var report = JsonUtility.FromJson<MoreReport>(text) ?? new MoreReport();
                    if (report.added != Added) Debug.Log($"[darkroom] scan {scanId}: {report.added} photos added to the training"
                        + $" ({MoreTaken} taken, {MoreSent} sent, {report.waiting} waiting, {report.dropped} dropped)");
                    Added = report.added;
                    if (report.waiting > 0) moreUntil = NowMs + PieceForMs;
                    if (!report.open) StopAdding(report.reason);
                    else if (asking)
                    {
                        asking = false;
                        Adding = true;
                        Debug.Log($"[darkroom] scan {scanId}: photos are added while it trains");
                    }
                }
                else if (code == 404 || code == 400)
                {
                    // A server from before this was written, or one that knows no such scan.
                    StopAdding(asking ? "" : text);
                    return;
                }
                else
                {
                    Debug.LogWarning($"[darkroom] a piece of the head's path was not sent (try {moreTries}): {text}");
                    if (moreTries >= Tries)
                    {
                        StopAdding(Settings.Say("the server cannot be reached", "服务器连不上"));
                        return;
                    }
                    moreAt = NowMs + RetryAfterMs;
                }
            }
            if (NowMs < moreAt) return;
            if (moreBody == null)
            {
                if (asking) moreBody = Encoding.UTF8.GetBytes("{\"poses\":[]}");
                else if (NowMs < moreUntil) moreBody = PathPiece();
                else
                {
                    // Nothing waits for the path: keep the last of it, for the next photo.
                    double from = NowMs - PathKeptMs;
                    int old = 0;
                    while (old < poses.Count && poses[old][0] < from) old++;
                    if (old > 0) poses.RemoveRange(0, old);
                    return;
                }
            }
            moreAt = NowMs + PieceEveryMs;
            moreTries++;
            moreRequest = viewer.Stream.Request($"/scan/path?id={scanId}", "POST", moreBody);
            moreRequest.downloadHandler = new DownloadHandlerBuffer();
            moreRequest.timeout = 30;
            moreRequest.SendWebRequest();
        }

        // The head's path since the last piece, all of it: a second or so of poses.
        byte[] PathPiece()
        {
            var body = new StringBuilder(16 * 1024);
            body.Append("{\"poses\":[");
            for (int i = 0; i < poses.Count; i++)
            {
                double[] row = poses[i];
                body.Append(i == 0 ? "[" : ",[");
                body.Append(row[0].ToString("F2", CultureInfo.InvariantCulture));
                for (int k = 1; k < row.Length; k++)
                {
                    body.Append(',').Append(row[k].ToString(k < 4 ? "F4" : "F6", CultureInfo.InvariantCulture));
                }
                body.Append(']');
            }
            body.Append("]}");
            poses.Clear();
            return Encoding.UTF8.GetBytes(body.ToString());
        }
    }
}
