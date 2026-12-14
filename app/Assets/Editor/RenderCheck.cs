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
                // Two ways of sparing the GPU that are to leave the picture as it is: quads
                // wholly off an eye's picture not handed over, and a triangle for a quad.
                cloud.Tight = true;
                Color32[] tight = Draw(cloud, target, eyeViews, projections, width, height, ahead: true);
                cloud.Tight = false;
                cloud.OneTriangle = true;
                Color32[] triangle = Draw(cloud, target, eyeViews, projections, width, height, ahead: true);
                cloud.OneTriangle = false;
                int tightDiffer = 0, triangleDiffer = 0, triangleMost = 0;
                for (int i = 0; i < after.Length; i++)
                {
                    if (after[i].r != tight[i].r || after[i].g != tight[i].g || after[i].b != tight[i].b || after[i].a != tight[i].a) tightDiffer++;
                    int t = Mathf.Max(Mathf.Max(Mathf.Abs(after[i].r - triangle[i].r), Mathf.Abs(after[i].g - triangle[i].g)),
                        Mathf.Max(Mathf.Abs(after[i].b - triangle[i].b), Mathf.Abs(after[i].a - triangle[i].a)));
                    if (t > 0) triangleDiffer++;
                    triangleMost = Mathf.Max(triangleMost, t);
                }
                // Across a triangle the shader's own numbers come out a hair different than
                // across a quad, and some pixels round the other way: a few in a hundred, by
                // a level or two.
                if (tightDiffer > 0 || triangleDiffer * 10 > after.Length || triangleMost > 24) failed = true;
                // Not the same picture, and not meant to be: how far it is from the whole
                // one when each Gaussian is drawn less far out.
                foreach (float cut in new[] { 2f, 1.8f })
                {
                    cloud.Cut = cut;
                    Color32[] less = Draw(cloud, target, eyeViews, projections, width, height, ahead: true);
                    cloud.Cut = SplatCloud.WholeCut;
                    double squares = 0.0;
                    int most2 = 0;
                    for (int i = 0; i < after.Length; i++)
                    {
                        int dr = after[i].r - less[i].r, dg = after[i].g - less[i].g, db = after[i].b - less[i].b;
                        squares += dr * dr + dg * dg + db * db;
                        most2 = Mathf.Max(most2, Mathf.Max(Mathf.Abs(dr), Mathf.Max(Mathf.Abs(dg), Mathf.Abs(db))));
                    }
                    double decibels = squares > 0.0 ? 10.0 * Math.Log10(255.0 * 255.0 / (squares / (3.0 * after.Length))) : 99.0;
                    Debug.Log($"[check] view {k}: drawn {cut} deviations out, {decibels:F1} dB from the whole picture (a pixel by {most2} levels at the most)");
                    if (k == 1) Save(less, width * 2, height, Path.Combine(outFolder, $"view{k}_cut{cut:F1}.png"));
                }
                Debug.Log($"[check] view {k}: off the picture left out, {tightDiffer} pixels differ; one triangle each,"
                    + $" {triangleDiffer} differ (by {triangleMost} levels at the most)");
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
            report.Append("], \"most_differing\": " + worst + ", \"same\": " + (failed ? "false" : "true") + "}\n");
            File.WriteAllText(Path.Combine(outFolder, "render_check.json"), report.ToString());
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
            cloud.Dispose();
            return failed ? 3 : 0;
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
                if (ahead) cloud.DrawProjected(commands, eye, width, height);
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
