using System;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// Draws a saved scene both ways the app can draw it and counts the pixels that differ:
    /// every corner of every quad working out where its Gaussian falls (SplatCloud.Draw),
    /// and a compute shader working that out once for each Gaussian and eye
    /// (SplatCloud.Project and DrawProjected). The second is what the headset uses, and it
    /// is only a saving if the picture is the same. The two round differently, and a pixel
    /// on the very edge of a quad can fall inside it one way and outside the other: about
    /// a pixel in a thousand differs, by a few levels of 255, and by 21 at the very most
    /// (the edge of a quad carries 8 percent of its Gaussian's opacity). More than five in
    /// a thousand, or any by more than 24 levels, is taken for a fault. No server and no
    /// headset:
    ///
    ///   DARKROOM_MODEL=/folder/with/rows.bin/and/meta.json DARKROOM_OUT=/some/folder \
    ///   Unity -batchmode -projectPath app -executeMethod Darkroom.EditorTools.RenderCheck.Run
    ///
    /// rows.bin is the Gaussians as the server sends them, 16 bytes each; meta.json says
    /// where the scene stands and where to look from (scripts/render_check.py writes both
    /// from a recording). Two eyes are drawn side by side, as on the headset.
    ///
    /// Then the picture that takes several frames (SplatLayer). Drawn a fifth of the order
    /// at a time and shown to the eye it was drawn for, it must be the picture drawn at
    /// once. And shown to an eye that has turned since (6 degrees to the side, 4 down, 2
    /// about its own axis), it must be what that eye would have had drawn for itself, but
    /// for being read off another picture: the two are compared where both have something.
    /// </summary>
    public static class RenderCheck
    {
        [Serializable]
        class Meta
        {
            public float[] to_world;    // 16 numbers, row by row, as the server's status has them
            public float[] fixed_point; // how centres are written (FrameHeader.centres), or empty
            public float[] views;       // six numbers a view: where from and which way, in the scene's coordinates
            public int width, height;   // one eye's picture
            public float fov;           // up and down, in degrees
        }

        public static void Run()
        {
            int code = 1;
            try
            {
                code = Check();
            }
            catch (Exception error)
            {
                Debug.LogException(error);
            }
            EditorApplication.Exit(code);
        }

        static int Check()
        {
            string folder = Environment.GetEnvironmentVariable("DARKROOM_MODEL");
            string outFolder = Environment.GetEnvironmentVariable("DARKROOM_OUT");
            if (string.IsNullOrEmpty(folder)) throw new InvalidOperationException("DARKROOM_MODEL is not set");
            if (string.IsNullOrEmpty(outFolder)) outFolder = folder;
            Directory.CreateDirectory(outFolder);
            byte[] rows = File.ReadAllBytes(Path.Combine(folder, "rows.bin"));
            var meta = JsonUtility.FromJson<Meta>(File.ReadAllText(Path.Combine(folder, "meta.json")));
            int count = rows.Length / 16;

            var cloud = new SplatCloud(AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Splats.shader"),
                AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Darkroom/Resources/SplatProject.compute"),
                Mathf.NextPowerOfTwo(count));
            if (!cloud.WorksAhead) throw new InvalidOperationException("no compute shader: nothing to compare");
            Vector4 fixedPoint = meta.fixed_point != null && meta.fixed_point.Length == 4
                ? new Vector4(meta.fixed_point[0], meta.fixed_point[1], meta.fixed_point[2], meta.fixed_point[3])
                : Vector4.zero;
            cloud.SetFrame(rows, count, true, fixedPoint);
            Matrix4x4 toWorld = Matrix4x4.identity;
            for (int i = 0; i < 16; i++) toWorld[i / 4, i % 4] = meta.to_world[i];
            cloud.ToWorld = Matrix4x4.Scale(new Vector3(1f, -1f, 1f)) * toWorld; // as ServerStatus.TryToWorld

            int width = meta.width, height = meta.height;
            float up = Mathf.Tan(meta.fov * 0.5f * Mathf.Deg2Rad), side = up * width / height;
            var projection = Matrix4x4.Perspective(meta.fov, (float)width / height, 0.05f, 100f);
            var target = new RenderTexture(width * 2, height, 0, RenderTextureFormat.ARGB32);
            target.Create();
            var report = new StringBuilder("{\"gaussians\": " + count + ", \"views\": [");
            int worst = 0, views = meta.views.Length / 6;
            bool failed = false;
            for (int k = 0; k < views; k++)
            {
                Vector3 position = cloud.ToWorld.MultiplyPoint3x4(
                    new Vector3(meta.views[k * 6], meta.views[k * 6 + 1], meta.views[k * 6 + 2]));
                Vector3 ahead = cloud.ToWorld.MultiplyVector(
                    new Vector3(meta.views[k * 6 + 3], meta.views[k * 6 + 4], meta.views[k * 6 + 5])).normalized;
                Quaternion rotation = Quaternion.LookRotation(ahead, Vector3.up);
                // Both eyes see a little more to their own side: the edges are for the two together.
                cloud.Sort(position, rotation, new Vector4(-side - 0.05f, side + 0.05f, -up, up), wait: true);
                var eyeViews = new Matrix4x4[2];
                var projections = new[] { projection, projection };
                for (int eye = 0; eye < 2; eye++)
                {
                    Vector3 at = position + rotation * Vector3.right * (eye == 0 ? -0.032f : 0.032f);
                    eyeViews[eye] = Matrix4x4.Scale(new Vector3(1f, 1f, -1f))
                        * Matrix4x4.TRS(at, rotation, Vector3.one).inverse;
                }
                Color32[] before = Draw(cloud, target, eyeViews, projections, width, height, ahead: false);
                Color32[] after = Draw(cloud, target, eyeViews, projections, width, height, ahead: true);
                int differing = 0, most = 0, covered = 0;
                for (int i = 0; i < before.Length; i++)
                {
                    int d = Mathf.Max(Mathf.Max(Mathf.Abs(before[i].r - after[i].r), Mathf.Abs(before[i].g - after[i].g)),
                        Mathf.Max(Mathf.Abs(before[i].b - after[i].b), Mathf.Abs(before[i].a - after[i].a)));
                    if (d > 0) differing++;
                    most = Mathf.Max(most, d);
                    if (before[i].a > 0) covered++;
                }
                worst = Mathf.Max(worst, differing);
                if (differing * 200 > before.Length || most > 24) failed = true;
                report.Append(k > 0 ? ", " : "").Append("{\"drawn\": " + cloud.Drawn + ", \"pixels\": " + before.Length
                    + ", \"covered\": " + covered + ", \"differing\": " + differing + ", \"by_at_most\": " + most + "}");
                Debug.Log($"[check] view {k}: {cloud.Drawn} of {count} drawn, {covered} of {before.Length} pixels covered,"
                    + $" {differing} differ (by {most} levels at the most)");
                if (k < 3)
                {
                    Save(before, width * 2, height, Path.Combine(outFolder, $"view{k}_each_corner.png"));
                    Save(after, width * 2, height, Path.Combine(outFolder, $"view{k}_ahead.png"));
                }
            }
            report.Append("], \"most_differing\": " + worst + ", \"same\": " + (failed ? "false" : "true"));
            failed |= Turned(cloud, meta, report, outFolder);
            report.Append("}\n");
            File.WriteAllText(Path.Combine(outFolder, "render_check.json"), report.ToString());
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
            cloud.Dispose();
            return failed ? 3 : 0;
        }

        /// <summary>The picture in parts, and the picture shown to an eye that has turned.
        /// Says whether something is wrong.</summary>
        static bool Turned(SplatCloud cloud, Meta meta, StringBuilder report, string outFolder)
        {
            int width = meta.width, height = meta.height;
            float up = Mathf.Tan(meta.fov * 0.5f * Mathf.Deg2Rad), side = up * width / height;
            var projection = Matrix4x4.Perspective(meta.fov, (float)width / height, 0.05f, 100f);
            var target = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32);
            target.Create();
            var shader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/SplatComposite.shader");
            bool failed = false;
            int views = Mathf.Min(meta.views.Length / 6, 4);
            report.Append(", \"turned\": [");
            cloud.Ahead = true;
            cloud.Margin = 1.6f; // the same order serves the eye before and after it turns
            for (int k = 0; k < views; k++)
            {
                Vector3 position = cloud.ToWorld.MultiplyPoint3x4(
                    new Vector3(meta.views[k * 6], meta.views[k * 6 + 1], meta.views[k * 6 + 2]));
                Vector3 ahead = cloud.ToWorld.MultiplyVector(
                    new Vector3(meta.views[k * 6 + 3], meta.views[k * 6 + 4], meta.views[k * 6 + 5])).normalized;
                Quaternion before = Quaternion.LookRotation(ahead, Vector3.up);
                Quaternion after = before * Quaternion.Euler(4f, 6f, 2f);
                cloud.Release(); // the layers of the view before left a picture begun
                cloud.Sort(position, before, new Vector4(-side, side, -up, up), wait: true);
                Matrix4x4[] then = { View(position, before) }, now = { View(position, after) };
                Matrix4x4[] lens = { projection };
                int fifth = cloud.Span / 5 + 1;

                // At once, for the eye before and for the eye after.
                var whole = new SplatLayer(shader);
                whole.Render(cloud, then, lens, 1, width, height);
                Color32[] atOnce = Shown(whole, target);
                whole.Render(cloud, now, lens, 1, width, height);
                Color32[] itsOwn = Shown(whole, target);
                whole.Dispose();

                // In five parts with nothing to spare at the edges, shown to the same eye.
                var parts = new SplatLayer(shader) { PerFrame = fifth, Guard = 1f };
                for (int frame = 0; frame < 5; frame++) parts.Render(cloud, then, lens, 1, width, height);
                parts.PerFrame = 1; // the next picture is hardly begun: the finished one is what shows
                parts.Render(cloud, then, lens, 1, width, height);
                Color32[] inParts = Shown(parts, target);
                int partFrames = parts.Frames;
                parts.Dispose();

                // In five parts with the edges to spare, shown to the eye after it turned.
                var turned = new SplatLayer(shader) { PerFrame = fifth };
                for (int frame = 0; frame < 5; frame++) turned.Render(cloud, then, lens, 1, width, height);
                turned.PerFrame = 1;
                turned.Render(cloud, now, lens, 1, width, height);
                Color32[] afterTurn = Shown(turned, target);
                turned.Dispose();

                Compare(atOnce, inParts, out int partsDiffer, out int partsMost, out _, out _);
                Compare(itsOwn, afterTurn, out _, out _, out float decibels, out float covered);
                // Read off another picture it is a little softer, no more: a turn the wrong
                // way, or upside down, would be under 20 dB. The picture shows a tenth more
                // than the eye saw each way, which is less than this turn: the rest of the
                // way to the edge has nothing, some 8 percent of the picture.
                bool wrong = partFrames != 5 || partsDiffer * 100 > atOnce.Length || partsMost > 24
                    || decibels < 30f || covered < 0.9f;
                failed |= wrong;
                report.Append(k > 0 ? ", " : "").Append("{\"frames\": " + partFrames + ", \"parts_differing\": " + partsDiffer
                    + ", \"parts_by_at_most\": " + partsMost + ", \"turned_db\": " + decibels.ToString("F1")
                    + ", \"turned_covered\": " + covered.ToString("F3") + "}");
                Debug.Log($"[check] view {k}: in {partFrames} parts {partsDiffer} of {atOnce.Length} pixels differ from at once"
                    + $" (by {partsMost} levels at the most); after the turn {decibels:F1} dB from its own picture,"
                    + $" {covered * 100f:F1}% of it covered{(wrong ? "  WRONG" : "")}");
                if (k < 2)
                {
                    Save(itsOwn, width, height, Path.Combine(outFolder, $"turn{k}_its_own.png"));
                    Save(afterTurn, width, height, Path.Combine(outFolder, $"turn{k}_turned.png"));
                    Save(atOnce, width, height, Path.Combine(outFolder, $"turn{k}_before.png"));
                }
            }
            report.Append("]");
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
            return failed;
        }

        static Matrix4x4 View(Vector3 position, Quaternion rotation)
        {
            // Unity's view space looks along -z, hence the flip after the camera's inverse.
            return Matrix4x4.Scale(new Vector3(1f, 1f, -1f)) * Matrix4x4.TRS(position, rotation, Vector3.one).inverse;
        }

        /// <summary>What a layer puts on the screen, as the app's camera would have it.</summary>
        static Color32[] Shown(SplatLayer layer, RenderTexture target)
        {
            var commands = new CommandBuffer { name = "Darkroom render check" };
            commands.SetRenderTarget(target);
            commands.ClearRenderTarget(false, true, Color.clear);
            // What a camera drawing into a texture would have set: the picture is not
            // turned over on its way to another texture.
            commands.SetGlobalVector("_ProjectionParams", new Vector4(-1f, 0.05f, 100f, 1f / 100f));
            layer.Composite(commands);
            Graphics.ExecuteCommandBuffer(commands);
            commands.Release();
            var previous = RenderTexture.active;
            RenderTexture.active = target;
            var picture = new Texture2D(target.width, target.height, TextureFormat.RGBA32, false);
            picture.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
            picture.Apply();
            RenderTexture.active = previous;
            Color32[] pixels = picture.GetPixels32();
            UnityEngine.Object.DestroyImmediate(picture);
            return pixels;
        }

        /// <summary>How two pictures differ: pixel for pixel, and in decibels over the
        /// pixels where both have something (`covered`: the share of the first's that the
        /// second has too).</summary>
        static void Compare(Color32[] a, Color32[] b, out int differing, out int most, out float decibels, out float covered)
        {
            differing = most = 0;
            double squares = 0.0;
            int both = 0, first = 0;
            for (int i = 0; i < a.Length; i++)
            {
                int d = Mathf.Max(Mathf.Max(Mathf.Abs(a[i].r - b[i].r), Mathf.Abs(a[i].g - b[i].g)),
                    Mathf.Max(Mathf.Abs(a[i].b - b[i].b), Mathf.Abs(a[i].a - b[i].a)));
                if (d > 0) differing++;
                most = Mathf.Max(most, d);
                if (a[i].a == 0) continue;
                first++;
                if (b[i].a == 0) continue;
                both++;
                float r = a[i].r - b[i].r, g = a[i].g - b[i].g, bl = a[i].b - b[i].b;
                squares += r * r + g * g + bl * bl;
            }
            covered = first > 0 ? (float)both / first : 1f;
            decibels = both > 0 && squares > 0.0
                ? (float)(10.0 * Math.Log10(255.0 * 255.0 / (squares / (3.0 * both)))) : 99f;
        }

        static Color32[] Draw(SplatCloud cloud, RenderTexture target, Matrix4x4[] views, Matrix4x4[] projections,
            int width, int height, bool ahead)
        {
            cloud.Ahead = ahead;
            var commands = new CommandBuffer { name = "Darkroom render check" };
            var gpu = new[] { GL.GetGPUProjectionMatrix(projections[0], true), GL.GetGPUProjectionMatrix(projections[1], true) };
            if (ahead) cloud.Project(commands, views, gpu, 2, width, height);
            commands.SetRenderTarget(target);
            commands.ClearRenderTarget(false, true, Color.clear);
            for (int eye = 0; eye < 2; eye++)
            {
                commands.SetViewport(new Rect(eye * width, 0, width, height));
                if (ahead) cloud.DrawProjected(commands, eye);
                else cloud.Draw(commands, views[eye], gpu[eye], width, height);
            }
            Graphics.ExecuteCommandBuffer(commands);
            commands.Release();
            var previous = RenderTexture.active;
            RenderTexture.active = target;
            var picture = new Texture2D(target.width, target.height, TextureFormat.RGBA32, false);
            picture.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
            picture.Apply();
            RenderTexture.active = previous;
            Color32[] pixels = picture.GetPixels32();
            UnityEngine.Object.DestroyImmediate(picture);
            return pixels;
        }

        static void Save(Color32[] pixels, int width, int height, string path)
        {
            var picture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            // Over black, as the app shows a scene: the picture itself is premultiplied.
            var shown = new Color32[pixels.Length];
            for (int i = 0; i < pixels.Length; i++) shown[i] = new Color32(pixels[i].r, pixels[i].g, pixels[i].b, 255);
            picture.SetPixels32(shown);
            picture.Apply();
            File.WriteAllBytes(path, picture.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(picture);
        }
    }
}
