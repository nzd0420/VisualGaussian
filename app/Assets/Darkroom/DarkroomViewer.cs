using System;
using UnityEngine;
using UnityEngine.Networking;

namespace Darkroom
{
    /// <summary>
    /// Shows the scene the training server is working on, as it trains: follows the frame
    /// stream, keeps the Gaussians sorted for the main camera, and draws them where the
    /// server says the scene sits in the world.
    ///
    /// Where the server is comes from Assets/Resources/darkroom.json (not tracked; copy
    /// darkroom.example.json): {"server": "https://...", "token": "..."}.
    /// </summary>
    public sealed class DarkroomViewer : MonoBehaviour
    {
        [Serializable]
        class Settings
        {
            public string server = "", token = "";
        }

        [SerializeField] Shader splatShader;

        SplatCloud cloud;
        LsplStream stream;
        UnityWebRequest statusRequest;
        float statusAt;

        public FrameHeader LastFrame { get; private set; }
        public ServerStatus Status { get; private set; } = new ServerStatus();
        public SplatCloud Cloud => cloud;
        public LsplStream Stream => stream;

        void Start()
        {
            var file = Resources.Load<TextAsset>("darkroom");
            var settings = file != null ? JsonUtility.FromJson<Settings>(file.text) : new Settings();
            if (string.IsNullOrEmpty(settings.server))
            {
                Debug.LogError("Darkroom: no server set. Copy Assets/Resources/darkroom.example.json"
                    + " to darkroom.json and fill it in.");
                enabled = false;
                return;
            }
            if (splatShader == null) splatShader = Shader.Find("Darkroom/Splats");
            cloud = new SplatCloud(splatShader);
            stream = new LsplStream(settings.server, settings.token);
        }

        void Update()
        {
            stream.Tick();
            if (stream.TryTake(cloud, out var header)) LastFrame = header;
            FollowStatus();
            var eye = Camera.main != null ? Camera.main.transform : transform;
            cloud.Sort(eye.position, eye.forward);
            cloud.Draw(gameObject.layer);
        }

        void FollowStatus()
        {
            if (statusRequest != null && statusRequest.isDone)
            {
                if (statusRequest.result == UnityWebRequest.Result.Success)
                {
                    string json = statusRequest.downloadHandler.text;
                    Status = ServerStatus.Parse(json);
                    if (ServerStatus.TryToWorld(json, out var toWorld)) cloud.ToWorld = toWorld;
                }
                statusRequest.Dispose();
                statusRequest = null;
            }
            if (statusRequest == null && Time.realtimeSinceStartup >= statusAt)
            {
                statusAt = Time.realtimeSinceStartup + 2f;
                statusRequest = stream.Request("/api/status");
                statusRequest.downloadHandler = new DownloadHandlerBuffer();
                statusRequest.SendWebRequest();
            }
        }

        void OnDestroy()
        {
            statusRequest?.Dispose();
            stream?.Dispose();
            cloud?.Dispose();
        }
    }
}
