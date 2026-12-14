using System;
using System.Collections.Concurrent;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace Darkroom
{
    /// <summary>
    /// Shows the scene the training server is working on, as it trains: follows the frame
    /// stream, keeps the Gaussians sorted for the main camera, and draws them where the
    /// server says the scene sits in the world, or as a hologram on a table top.
    ///
    /// Where the server is comes from the QR code the headset was paired by (Pairing):
    /// the app itself is built knowing none. In the editor, with no pairing, it is read
    /// from app/darkroom.json (not tracked; copy darkroom.example.json):
    /// {"server": "https://...", "token": "..."}.
    /// </summary>
    public sealed class DarkroomViewer : MonoBehaviour
    {
        const float HologramRadius = 0.45f; // metres
        const float HologramDrop = 0.5f; // below the eyes: about a table top
        const float HologramDistance = 0.9f; // in front of the wearer

        [Serializable]
        class Settings
        {
            public string server = "", token = "";
        }

        [SerializeField] Shader splatShader, compositeShader;

        SplatCloud cloud;
        SplatLayer layer;
        Camera shownIn;     // the camera the Gaussians were handed to this frame
        int shownAt = -1;   // and the frame
        LsplStream stream;
        UnityWebRequest statusRequest;
        float statusAt;
        Matrix4x4 roomToWorld = Matrix4x4.identity;
        Vector3 sceneCentre, tableAnchor;
        float sceneRadius = 1f;
        bool table;
        int mutedRun = -1; // a run that was reset: frames of it still on their way are dropped

        // What the app logs also goes to the server (POST /debug/log), a few lines at a
        // time, so that a problem on a headset with no cable attached can still be read.
        readonly ConcurrentQueue<string> logLines = new ConcurrentQueue<string>();
        UnityWebRequest logRequest;
        float logAt;
        long readoutAt;

        /// <summary>The wearer reset everything: whatever else is going on should stop.</summary>
        public event Action WasReset;

        /// <summary>Whether the server can be used, and if not, what is in the way.</summary>
        public enum Link
        {
            Unpaired,   // the headset has not been paired with a computer yet
            Checking,   // no answer yet to the first question
            NoNetwork,  // the headset is on no network at all
            NoServer,   // there is a network, but the server does not answer
            Refused,    // the server answers, and does not accept the access token
            Ok,
        }

        /// <summary>
        /// Known from the status the app asks the server for every two seconds: the first
        /// answer, or the first failure, settles it at the start, and it follows the link
        /// from then on. Nothing that needs the server should start unless this is Ok.
        /// </summary>
        public Link Connection { get; private set; } = Link.Checking;

        /// <summary>The failure as the system worded it, for the small print.</summary>
        public string ConnectionError { get; private set; } = "";

        /// <summary>How long the server last took to answer, in milliseconds.</summary>
        public float RoundTripMs { get; private set; }

        float askedAt;

        /// <summary>Ask the server again now, not at the next two seconds.</summary>
        public void CheckConnection()
        {
            if (stream == null) return;
            statusAt = 0f;
            if (Connection != Link.Ok) Connection = Link.Checking;
        }

        void Settle(Link link, string error)
        {
            if (link != Connection || error != ConnectionError)
            {
                Debug.Log($"[darkroom] connection: {link}" + (error.Length > 0 ? $" ({error})" : "")
                    + (link == Link.Ok ? $", answered in {RoundTripMs:F0} ms" : ""));
            }
            Connection = link;
            ConnectionError = error;
        }

        public FrameHeader LastFrame { get; private set; }
        public ServerStatus Status { get; private set; } = new ServerStatus();
        public SplatCloud Cloud => cloud;

        /// <summary>The picture the Gaussians are drawn on.</summary>
        public SplatLayer Layer => layer;
        public LsplStream Stream => stream;
        /// <summary>There is a server to talk to: the headset has been paired.</summary>
        public bool Bound => stream != null;
        public bool HasScene => cloud != null && cloud.Count > 0;

        /// <summary>Show the scene small, on a table top in front of the wearer, instead of
        /// at real size where it was scanned. Turning it on places it where they look.</summary>
        public bool Table
        {
            get => table;
            set
            {
                table = value;
                if (!table) return;
                Transform eye = Eye;
                Vector3 ahead = Vector3.ProjectOnPlane(eye.forward, Vector3.up).normalized;
                // Measured from the eyes, not the floor: where there is no floor to track
                // from (outdoors, say), heights start at the head.
                tableAnchor = eye.position + ahead * HologramDistance + Vector3.down * HologramDrop;
            }
        }

        Transform Eye => Camera.main != null ? Camera.main.transform : transform;

        void Start()
        {
            if (splatShader == null) splatShader = Shader.Find("Darkroom/Splats");
            cloud = new SplatCloud(splatShader, Resources.Load<ComputeShader>("SplatProject"));
            if (compositeShader == null) compositeShader = Shader.Find("Darkroom/SplatComposite");
            layer = new SplatLayer(compositeShader);
            Camera.onPreRender += DrawGaussians;
            Application.logMessageReceivedThreaded += KeepLog;
            Debug.Log($"[darkroom] started: {SystemInfo.deviceModel}, {Application.version}, {Application.unityVersion}");
            Debug.Log("[darkroom] where the Gaussians fall is worked out "
                + (cloud.WorksAhead ? "once a frame, by a compute shader" : "by every corner of every quad (no compute shader here)"));
            (string server, string token) = Pairing.Saved();
#if UNITY_EDITOR
            // In the editor there is no camera to read a code with: a file beside the
            // project says where the server is. It is outside Assets, so no build has it.
            string path = System.IO.Path.Combine(Application.dataPath, "..", "darkroom.json");
            if (server.Length == 0 && System.IO.File.Exists(path))
            {
                var settings = JsonUtility.FromJson<Settings>(System.IO.File.ReadAllText(path));
                server = settings.server;
                token = settings.token;
            }
#endif
            if (server.Length == 0)
            {
                Connection = Link.Unpaired;
                Debug.Log("[darkroom] not paired with a computer yet");
                return;
            }
            Bind(server, token);
        }

        /// <summary>
        /// Work with this server from now on. With one there already, what it was doing
        /// here is given up first: its scene, and a scan under way.
        /// </summary>
        public void Bind(string server, string token)
        {
            if (stream != null)
            {
                Room.Release();
                cloud.Clear();
                LastFrame = null;
                table = false;
                WasReset?.Invoke();
                stream.Dispose();
                statusRequest?.Dispose();
                statusRequest = null;
                logRequest?.Dispose();
                logRequest = null;
            }
            Status = new ServerStatus();
            mutedRun = -1; // runs are numbered by each server for itself
            roomToWorld = Matrix4x4.identity;
            stream = new LsplStream(server.TrimEnd('/'), token);
            statusAt = 0f;
            ConnectionError = "";
            Connection = Link.Checking;
        }

        // Called on whichever thread logged. Everything this app says about itself, and
        // every warning and error; of the once-a-second readout, one line in ten.
        void KeepLog(string message, string stack, LogType type)
        {
            bool ours = message.StartsWith("[darkroom]", StringComparison.Ordinal);
            if (type == LogType.Log && !ours) return;
            if (ours && message.Contains(" fps of "))
            {
                // Not Unity's clock: this can run on any thread.
                long now = System.Diagnostics.Stopwatch.GetTimestamp();
                if (now < readoutAt) return;
                readoutAt = now + 10 * System.Diagnostics.Stopwatch.Frequency;
            }
            if (logLines.Count > 400) return;
            string line = type == LogType.Log ? message : $"{type}: {message}";
            logLines.Enqueue(line.Length > 500 ? line.Substring(0, 500) : line);
        }

        void SendLog()
        {
            if (logRequest != null)
            {
                if (!logRequest.isDone) return;
                logRequest.Dispose();
                logRequest = null;
            }
            if (logLines.IsEmpty || Time.realtimeSinceStartup < logAt) return;
            logAt = Time.realtimeSinceStartup + 1f;
            var body = new StringBuilder("{\"at\":");
            body.Append(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()).Append(",\"lines\":[");
            for (int count = 0; count < 40 && logLines.TryDequeue(out string line); count++)
            {
                if (count > 0) body.Append(',');
                body.Append('"');
                foreach (char c in line)
                {
                    if (c == '"' || c == '\\') body.Append('\\').Append(c);
                    else if (c < ' ') body.Append(' ');
                    else body.Append(c);
                }
                body.Append('"');
            }
            body.Append("]}");
            logRequest = stream.Request("/debug/log", "POST", Encoding.UTF8.GetBytes(body.ToString()));
            logRequest.downloadHandler = new DownloadHandlerBuffer();
            logRequest.timeout = 30;
            logRequest.SendWebRequest();
        }

        void Update()
        {
            if (stream == null) return; // not paired yet (Pairing is looking for a code)
            stream.Tick();
            // A new frame goes in between two sorts, so that neither waits for the other.
            cloud.Apply();
            if (!cloud.Sorting && stream.TryTake(cloud, out var header))
            {
                if (header.run <= mutedRun) cloud.Clear();
                else LastFrame = header;
            }
            FollowStatus();
            SendLog();
            // At real size the scene is on the room, wherever the headset's coordinates
            // have got to since it was scanned (Room). The table top is put where asked.
            cloud.ToWorld = table ? TableToWorld() : Room.ToWorld * roomToWorld;
            Transform eye = Eye;
            // An order is used for longer when a picture takes several frames, and the
            // picture shows a little more than the eyes see: more is kept to the sides.
            cloud.Margin = layer.Frames > 1 ? 1.5f : 1.25f;
            cloud.Sort(eye.position, eye.rotation, Seen(Camera.main));
            // The Gaussians go on a picture of their own (SplatLayer). The camera is told
            // now to lay it over its own; it is filled in just before the camera renders.
            if (cloud.Visible && Camera.main != null)
            {
                shownIn = Camera.main;
                shownAt = Time.frameCount;
                layer.Show(shownIn, gameObject.layer);
            }
        }

        void DrawGaussians(Camera camera)
        {
            if (camera != shownIn || shownAt != Time.frameCount || !cloud.Visible) return;
            shownAt = -1; // once a frame, however often the camera is asked to render
            layer.Render(cloud, camera, Headset.RenderPercent > 0 ? Headset.RenderPercent : Darkroom.Settings.RenderPercent);
        }

        /// <summary>
        /// The edges of what a camera sees, both eyes together, as tangents of the angles
        /// from straight ahead: left, right, down, up. Zero if there is no camera.
        /// </summary>
        static Vector4 Seen(Camera camera)
        {
            if (camera == null) return Vector4.zero;
            var edges = new Vector4(float.MaxValue, float.MinValue, float.MaxValue, float.MinValue);
            void Widen(Matrix4x4 p)
            {
                // A point at tangent t from straight ahead lands at p00 * t - p02 across the
                // picture, which runs from -1 to 1; the same downwards with p11 and p12.
                edges.x = Mathf.Min(edges.x, (-1f + p.m02) / p.m00);
                edges.y = Mathf.Max(edges.y, (1f + p.m02) / p.m00);
                edges.z = Mathf.Min(edges.z, (-1f + p.m12) / p.m11);
                edges.w = Mathf.Max(edges.w, (1f + p.m12) / p.m11);
            }
            if (camera.stereoEnabled)
            {
                Widen(camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Left));
                Widen(camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Right));
            }
            else Widen(camera.projectionMatrix);
            return edges;
        }

        /// <summary>The scene shrunk to a table top: its middle at the anchor, upright.</summary>
        Matrix4x4 TableToWorld()
        {
            Vector3 middle = roomToWorld.MultiplyPoint3x4(sceneCentre);
            float metres = sceneRadius * Mathf.Pow(Mathf.Abs(roomToWorld.determinant), 1f / 3f);
            float shrink = HologramRadius / Mathf.Max(metres, 1e-4f);
            return Matrix4x4.Translate(tableAnchor) * Matrix4x4.Scale(Vector3.one * shrink)
                * Matrix4x4.Translate(-middle) * roomToWorld;
        }

        /// <summary>Stop training and forget the scene, here and on the server.</summary>
        public void ResetAll()
        {
            Debug.Log("[darkroom] reset");
            Room.Release();
            Forget();
            Post("/api/reset");
            Post("/scan/reset");
            WasReset?.Invoke();
        }

        /// <summary>Stop training and show nothing, so the real room can be scanned. The
        /// server keeps what it has until the scan replaces it.</summary>
        public void ForgetScene()
        {
            Forget();
            Post("/api/stop");
        }

        void Forget()
        {
            mutedRun = Mathf.Max(mutedRun, Status.run, LastFrame != null ? LastFrame.run : -1);
            cloud.Clear();
            LastFrame = null;
            table = false;
        }

        void Post(string path)
        {
            if (stream == null) return;
            var request = stream.Request(path, "POST");
            request.downloadHandler = new DownloadHandlerBuffer();
            request.SendWebRequest().completed += _ => request.Dispose();
        }

        void FollowStatus()
        {
            if (statusRequest != null && statusRequest.isDone)
            {
                if (statusRequest.result == UnityWebRequest.Result.Success)
                {
                    string json = statusRequest.downloadHandler.text;
                    Status = ServerStatus.Parse(json);
                    if (ServerStatus.TryToWorld(json, out var toWorld)) roomToWorld = toWorld;
                    ServerStatus.TryBounds(json, ref sceneCentre, ref sceneRadius);
                    RoundTripMs = (Time.realtimeSinceStartup - askedAt) * 1000f;
                    Settle(Link.Ok, "");
                }
                else
                {
                    // Which of the three it is decides what the wearer is told to do.
                    long code = statusRequest.responseCode;
                    string error = (code > 0 ? code + " " : "") + statusRequest.error;
                    if (Application.internetReachability == NetworkReachability.NotReachable)
                    {
                        Settle(Link.NoNetwork, error);
                    }
                    else if (code == 401 || code == 403) Settle(Link.Refused, error);
                    else Settle(Link.NoServer, error);
                }
                statusRequest.Dispose();
                statusRequest = null;
            }
            if (statusRequest == null && Time.realtimeSinceStartup >= statusAt)
            {
                statusAt = Time.realtimeSinceStartup + 2f;
                askedAt = Time.realtimeSinceStartup;
                statusRequest = stream.Request("/api/status");
                statusRequest.downloadHandler = new DownloadHandlerBuffer();
                statusRequest.timeout = 10; // seconds: a link that hangs counts as no answer
                statusRequest.SendWebRequest();
            }
        }

        void OnDestroy()
        {
            Application.logMessageReceivedThreaded -= KeepLog;
            logRequest?.Dispose();
            statusRequest?.Dispose();
            stream?.Dispose();
            Camera.onPreRender -= DrawGaussians;
            layer?.Dispose();
            cloud?.Dispose();
        }
    }
}
