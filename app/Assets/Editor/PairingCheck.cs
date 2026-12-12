using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// Checks the headset's reading of pairing codes without a headset: every PNG in a
    /// folder is read as the app reads a camera picture (Pairing.Read), and what is read
    /// is compared with the text file of the same name beside it (empty, or none: no code
    /// should be read). scripts/pair_code.py --check makes such a folder: codes as a camera
    /// sees them on a screen, small, at an angle, blurred, with glare.
    ///
    ///   DARKROOM_PAIR_CHECK=folder Unity -batchmode -projectPath app \
    ///         -executeMethod Darkroom.EditorTools.PairingCheck.Run
    /// </summary>
    public static class PairingCheck
    {
        public static void Run()
        {
            string folder = Environment.GetEnvironmentVariable("DARKROOM_PAIR_CHECK") ?? "";
            if (!Directory.Exists(folder))
            {
                Debug.LogError("[pair check] set DARKROOM_PAIR_CHECK to a folder of PNG pictures");
                EditorApplication.Exit(2);
                return;
            }
            int right = 0, wrong = 0;
            string[] files = Directory.GetFiles(folder, "*.png");
            Array.Sort(files, StringComparer.Ordinal);
            foreach (string file in files)
            {
                var picture = new Texture2D(2, 2, TextureFormat.RGB24, false);
                picture.LoadImage(File.ReadAllBytes(file));
                Color32[] pixels = picture.GetPixels32();
                int width = picture.width, height = picture.height;
                var rgb = new byte[width * height * 3];
                for (int i = 0; i < pixels.Length; i++)
                {
                    rgb[i * 3] = pixels[i].r;
                    rgb[i * 3 + 1] = pixels[i].g;
                    rgb[i * 3 + 2] = pixels[i].b;
                }
                UnityEngine.Object.DestroyImmediate(picture);
                string said = Path.ChangeExtension(file, ".txt");
                string expected = File.Exists(said) ? File.ReadAllText(said).Trim() : "";
                var watch = System.Diagnostics.Stopwatch.StartNew();
                string read = Pairing.Read(rgb, width, height) ?? "";
                watch.Stop();
                bool parsed = Pairing.TryParse(read, out string server, out string token, out string name);
                bool ok = read == expected && parsed == expected.StartsWith(Pairing.Scheme, StringComparison.Ordinal);
                if (ok) right++;
                else wrong++;
                Debug.Log($"[pair check] {(ok ? "ok   " : "WRONG")} {Path.GetFileName(file)}: "
                    + (read.Length == 0 ? "nothing read" : $"read {read.Length} characters"
                        + (parsed ? $", server {server.Length} and token {token.Length} characters long, name {name}" : ", not a pairing code"))
                    + $", {watch.ElapsedMilliseconds} ms");
            }
            Debug.Log($"[pair check] {right} of {right + wrong} pictures read as they should be");
            EditorApplication.Exit(wrong == 0 && right > 0 ? 0 : 1);
        }
    }
}
