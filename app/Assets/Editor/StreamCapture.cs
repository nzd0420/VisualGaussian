using System;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// A check of the renderer and the stream client with no headset: starts a training run
    /// on the server, follows its frame stream as the app would, and saves pictures of the
    /// Gaussians from a known camera. Run from the command line:
    ///
    ///   DARKROOM_URL=https://... DARKROOM_TOKEN=... DARKROOM_OUT=/some/folder \
    ///   Unity -batchmode -projectPath app -executeMethod Darkroom.EditorTools.StreamCapture.Run
    ///
    /// DARKROOM_SCENE and DARKROOM_STEPS pick the scene and the length of the run, and
    /// DARKROOM_GROW=1 makes it a run that takes more photos (of a scene that is a scan),
    /// whose positions come in a box: the other way the app has of reading them. The
    /// camera stands at (0, 1.6, 0) in Unity's world, which is where scripts/synthetic_scan.py
    /// walks its circle, so the pictures can be compared with ray-traced ones.
    /// </summary>
    public static class StreamCapture
    {
        const int Size = 1024;
        const float FieldOfView = 73f;

        static LsplStream stream;
        static SplatCloud cloud;
        static SplatLayer layer;
        static UnityWebRequest start, statusRequest;
        static ServerStatus status = new ServerStatus();
        static FrameHeader last;
        static string outFolder;
        static int maxSteps, frames;
        static bool placed, early;
        static double began, statusAt, firstFrameAt, lastFrameAt;
        static float worstDecodeMs;

        static string Env(string name, string fallback = "")
        {
            string value = Environment.GetEnvironmentVariable(name);
            return string.IsNullOrEmpty(value) ? fallback : value;
        }

        public static void Run()
        {
            string url = Env("DARKROOM_URL");
            if (url.Length == 0) throw new InvalidOperationException("DARKROOM_URL is not set");
            outFolder = Env("DARKROOM_OUT", Path.Combine(Application.dataPath, "..", "Logs"));
            Directory.CreateDirectory(outFolder);
            maxSteps = int.Parse(Env("DARKROOM_STEPS", "3000"));
            cloud = new SplatCloud(AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Splats.shader"),
                AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Darkroom/Resources/SplatProject.compute"));
            layer = new SplatLayer(AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/SplatComposite.shader"));
            stream = new LsplStream(url, Env("DARKROOM_TOKEN"));
            string scene = Env("DARKROOM_SCENE");
            string body = "{\"max_steps\": " + maxSteps + ", \"record\": false"
                + (Env("DARKROOM_GROW") == "1" ? ", \"grow\": true" : "")
                + (scene.Length > 0 ? ", \"scene\": \"" + scene + "\"" : "") + "}";
            start = stream.Request("/api/start", "POST", Encoding.UTF8.GetBytes(body));
            start.downloadHandler = new DownloadHandlerBuffer();
            start.SendWebRequest();
            began = EditorApplication.timeSinceStartup;
            EditorApplication.update += Tick;
        }

        static void Tick()
        {
            try
            {
                Step();
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                Finish(1);
            }
        }

        static void Step()
        {
            double now = EditorApplication.timeSinceStartup;
            if (start != null)
            {
                if (!start.isDone) return;
                Debug.Log($"[capture] start: {start.responseCode} {start.downloadHandler.text}");
                if (start.result != UnityWebRequest.Result.Success)
                {
                    throw new InvalidOperationException($"could not start a run: {start.error}");
                }
                start.Dispose();
                start = null;
            }
            stream.Tick();
            if (statusRequest != null && statusRequest.isDone)
            {
                if (statusRequest.result == UnityWebRequest.Result.Success)
                {
                    string json = statusRequest.downloadHandler.text;
                    status = ServerStatus.Parse(json);
                    if (ServerStatus.TryToWorld(json, out var toWorld))
                    {
                        cloud.ToWorld = toWorld;
                        placed = true;
                    }
                }
                statusRequest.Dispose();
                statusRequest = null;
            }
            if (statusRequest == null && now >= statusAt)
            {
                statusAt = now + 1.0;
                statusRequest = stream.Request("/api/status");
                statusRequest.downloadHandler = new DownloadHandlerBuffer();
                statusRequest.SendWebRequest();
            }
            if (stream.TryTake(cloud, out var header))
            {
                if (frames == 0) firstFrameAt = now;
                lastFrameAt = now;
                frames++;
                last = header;
                worstDecodeMs = Mathf.Max(worstDecodeMs, stream.DecodeMs);
                if (frames % 5 == 1)
                {
                    Debug.Log($"[capture] frame {frames}: step {header.step}, {header.gaussians} Gaussians,"
                        + $" decoded in {stream.DecodeMs:F1} ms");
                }
            }
            if (!early && placed && last != null && last.step >= 200)
            {
                early = true;
                Capture("early", 0f);
            }
            bool finished = placed && last != null && last.step >= maxSteps;
            if (finished || now - began > 240.0)
            {
                Color32[] front = Capture("final_front", 0f);
                Capture("final_side", 90f);
                // The same frame drawn the long way, with every Gaussian sent to the GPU:
                // leaving out those out of view may not change a single pixel.
                int inView = cloud.Drawn;
                Color32[] uncut = Capture("final_front_all", 0f, cull: false);
                int unculled = cloud.Drawn;
                // As the headset draws them: on a picture of their own, laid over the
                // screen. At full size that may not change a pixel either; at 70% it is
                // the softer picture the headset shows when it has to save time.
                Color32[] layered = Capture("final_front_layered", 0f, percent: 100);
                Capture("final_front_layered_70", 0f, percent: 70);
                File.WriteAllText(Path.Combine(outFolder, "capture.json"),
                    "{" + $"\"finished\": {(finished ? "true" : "false")}, \"frames\": {frames},"
                    + $" \"in_view\": {inView}, \"not_culled\": {unculled},"
                    + $" \"culling_changed_pixels\": {Differing(front, uncut)},"
                    + $" \"layer_changed_pixels\": {Differing(front, layered)},"
                    + $" \"megabytes\": {stream.BytesReceived / 1e6:F2},"
                    + $" \"seconds\": {lastFrameAt - firstFrameAt:F1},"
                    + $" \"last_step\": {last?.step ?? -1}, \"gaussians\": {cloud.Count},"
                    + $" \"drawn\": {cloud.Drawn}, \"sort_ms\": {cloud.SortMs:F2},"
                    + $" \"worst_decode_ms\": {worstDecodeMs:F1},"
                    + $" \"placed\": {(placed ? "true" : "false")},"
                    + $" \"stream_error\": \"{stream.Error}\"" + "}\n");
                Finish(finished ? 0 : 2);
            }
        }

        static int Differing(Color32[] a, Color32[] b)
        {
            int count = 0;
            for (int i = 0; i < a.Length; i++)
            {
                if (a[i].r != b[i].r || a[i].g != b[i].g || a[i].b != b[i].b) count++;
            }
            return count;
        }

        /// <summary>A picture from (0, 1.6, 0), turned `yaw` degrees to the right. With
        /// `cull`, the Gaussians out of view are left out, as on the headset. With a
        /// `percent`, they are drawn at that size on a picture of their own first and that
        /// is laid over the screen, as on the headset; without, straight in.</summary>
        static Color32[] Capture(string name, float yaw, bool cull = true, int percent = 0)
        {
            var position = new Vector3(0f, 1.6f, 0f);
            var rotation = Quaternion.Euler(0f, yaw, 0f);
            float edge = Mathf.Tan(FieldOfView * 0.5f * Mathf.Deg2Rad);
            cloud.Sort(position, rotation, cull ? new Vector4(-edge, edge, -edge, edge) : Vector4.zero, wait: true);

            // Unity's view space looks along -z, hence the flip after the camera's inverse.
            var view = Matrix4x4.Scale(new Vector3(1f, 1f, -1f))
                * Matrix4x4.TRS(position, rotation, Vector3.one).inverse;
            var projection = Matrix4x4.Perspective(FieldOfView, 1f, 0.05f, 100f);
            var target = RenderTexture.GetTemporary(Size, Size, 24, RenderTextureFormat.ARGB32);
            var commands = new CommandBuffer { name = "Darkroom capture" };
            if (percent > 0)
            {
                int small = Mathf.RoundToInt(Size * percent / 100f);
                layer.Render(cloud, new[] { view }, new[] { projection }, 1, small, small);
            }
            else
            {
                cloud.Project(commands, new[] { view }, new[] { GL.GetGPUProjectionMatrix(projection, true) }, 1,
                    Size, Size);
            }
            commands.SetRenderTarget(target);
            commands.ClearRenderTarget(true, true, Color.black);
            if (percent > 0)
            {
                // What a camera drawing into a texture would have set: the picture is not
                // turned over on its way to another texture.
                commands.SetGlobalVector("_ProjectionParams", new Vector4(-1f, 0.05f, 100f, 1f / 100f));
                layer.Composite(commands);
            }
            else
            {
                cloud.Draw(commands, 0);
            }
            Graphics.ExecuteCommandBuffer(commands);
            commands.Release();

            var previous = RenderTexture.active;
            RenderTexture.active = target;
            var picture = new Texture2D(Size, Size, TextureFormat.RGB24, false);
            picture.ReadPixels(new Rect(0, 0, Size, Size), 0, 0);
            picture.Apply();
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(target);
            File.WriteAllBytes(Path.Combine(outFolder, name + ".png"), picture.EncodeToPNG());
            Color32[] pixels = picture.GetPixels32();
            UnityEngine.Object.DestroyImmediate(picture);
            Debug.Log($"[capture] {name}.png: step {last?.step}, {cloud.Drawn} of {cloud.Count} drawn,"
                + $" sorted in {cloud.SortMs:F2} ms");
            return pixels;
        }

        static void Finish(int code)
        {
            EditorApplication.update -= Tick;
            statusRequest?.Dispose();
            stream?.Dispose();
            layer?.Dispose();
            cloud?.Dispose();
            EditorApplication.Exit(code);
        }
    }
}
