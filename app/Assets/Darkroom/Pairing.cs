using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.Collections;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.OpenXR.Features.Meta;
using ZXing;

namespace Darkroom
{
    /// <summary>
    /// Which computer this headset works with, and how it is told: by looking at a QR code.
    ///
    /// The app is built knowing no server. The program that runs one (Darkroom Backend on a
    /// Windows computer, or scripts/pair_code.py beside a server started by hand) shows a
    /// QR code holding the server's address and its access token. While the headset has no
    /// computer, or after "Pair with another computer" in the menu, the left passthrough
    /// camera's picture is searched for that code a few times a second. The first one read
    /// is kept on the headset, and is the computer used from then on, through restarts
    /// and updates of the app, until another code is read.
    /// </summary>
    public sealed class Pairing : MonoBehaviour
    {
        public const string Scheme = "darkroom://pair?";
        const double EveryMs = 300.0;   // between two looks at the camera's picture
        const double StaleMs = 4000.0;  // no new picture for this long: start the cameras again

        [SerializeField] DarkroomViewer viewer;
        [SerializeField] ARCameraManager cameraManager;

        static Pairing only;
        bool looking, reading;
        double lookAt, freshAt;
        double lastStamp = -1.0;
        volatile string read;      // what the reader found, for the main thread
        int looks;

        static double NowMs => System.Diagnostics.Stopwatch.GetTimestamp() * 1000.0
            / System.Diagnostics.Stopwatch.Frequency;

        /// <summary>The camera is being searched for a code.</summary>
        public static bool Active => only != null && only.looking;

        static string cameraTrouble = "", codeTrouble = "";

        /// <summary>What is in the way of reading a code, in a few words, or nothing.</summary>
        public static string Trouble => codeTrouble.Length > 0 ? codeTrouble : cameraTrouble;

        /// <summary>The computer this headset is paired with, as it named itself; empty
        /// with none.</summary>
        public static string Computer => PlayerPrefs.GetString("darkroom.pair.name", "");

        /// <summary>The server kept from the last code read: its address and access token,
        /// both empty when no code has been read.</summary>
        public static (string server, string token) Saved()
        {
            return (PlayerPrefs.GetString("darkroom.pair.server", ""), PlayerPrefs.GetString("darkroom.pair.token", ""));
        }

        /// <summary>Look for a code, whether or not there is a computer already: the one
        /// there is stays until a code is read.</summary>
        public static void Begin()
        {
            if (only == null) return;
            only.looking = true;
            only.lookAt = 0.0;
            only.freshAt = NowMs;
            only.looks = 0;
            cameraTrouble = codeTrouble = "";
            Debug.Log("[darkroom] pairing: looking for a code");
        }

        /// <summary>Stop looking and stay with the computer there is.</summary>
        public static void Cancel()
        {
            if (only == null || !only.looking) return;
            only.looking = false;
            cameraTrouble = codeTrouble = "";
            Debug.Log("[darkroom] pairing: given up");
        }

        void Awake() => only = this;

        void OnDestroy()
        {
            if (only == this) only = null;
        }

        void Update()
        {
            if (viewer == null) return;
            // With no computer there is nothing else the app can do: look for one.
            if (!looking && !viewer.Bound) Begin();
            if (!looking) return;

            string found = read;
            if (found != null)
            {
                read = null;
                if (TryParse(found, out string server, out string token, out string name))
                {
                    PlayerPrefs.SetString("darkroom.pair.server", server);
                    PlayerPrefs.SetString("darkroom.pair.token", token);
                    PlayerPrefs.SetString("darkroom.pair.name", name);
                    PlayerPrefs.Save();
                    looking = false;
                    cameraTrouble = codeTrouble = "";
                    // The token is never logged.
                    Debug.Log($"[darkroom] pairing: paired with {(name.Length > 0 ? name : "a computer")} after {looks} looks");
                    viewer.Bind(server, token);
                    return;
                }
                codeTrouble = Settings.Say("That code is not Darkroom Backend's", "这个二维码不是 Darkroom Backend 的");
            }
            if (reading || NowMs < lookAt) return;
            lookAt = NowMs + EveryMs;
            if (!Scanner.CamerasAllowed())
            {
                cameraTrouble = Settings.Say("Allow the headset cameras, to read the code", "请允许使用头显相机,才能读二维码");
                return;
            }
            var cameras = cameraManager != null ? cameraManager.subsystem as MetaOpenXRCameraSubsystem : null;
            if (cameras == null || !cameras.TryAcquireLatestCpuImageForPosition(
                    MetaOpenXRCameraSubsystem.CameraPosition.LeftEye, out var info))
            {
                Stale();
                return;
            }
            var image = new XRCpuImage(cameras.cpuImageApi, info);
            if (!image.valid || image.timestamp == lastStamp)
            {
                image.Dispose();
                Stale();
                return;
            }
            lastStamp = image.timestamp;
            freshAt = NowMs;
            cameraTrouble = "";
            int width = image.width, height = image.height;
            byte[] rgb;
            try
            {
                var conversion = new XRCpuImage.ConversionParams(image, TextureFormat.RGB24);
                using (var buffer = new NativeArray<byte>(image.GetConvertedDataSize(conversion), Allocator.Temp))
                {
                    image.Convert(conversion, new NativeSlice<byte>(buffer));
                    rgb = buffer.ToArray();
                }
            }
            finally
            {
                image.Dispose();
            }
            if (looks++ == 0) Debug.Log($"[darkroom] pairing: reading the left camera, {width}x{height}");
            reading = true;
            Task.Run(() =>
            {
                try
                {
                    string text = Read(rgb, width, height);
                    if (text != null) read = text;
                }
                catch (Exception error)
                {
                    Debug.LogWarning($"[darkroom] pairing: the picture could not be read: {error.Message}");
                }
                finally
                {
                    reading = false;
                }
            });
        }

        // After the headset has slept the cameras can stay silent until started again.
        void Stale()
        {
            if (NowMs - freshAt < StaleMs) return;
            freshAt = NowMs;
            cameraTrouble = Settings.Say("The cameras give no picture: starting them again", "相机没有画面,正在重新启动");
            if (cameraManager == null) return;
            cameraManager.enabled = false;
            cameraManager.enabled = true;
        }

        /// <summary>
        /// The text of a QR code in a picture, or null when there is none to read. The
        /// picture is RGB, three bytes to a pixel, row after row; whether its first row is
        /// the top or the bottom does not matter, a code is read mirrored as well.
        /// </summary>
        public static string Read(byte[] rgb, int width, int height)
        {
            var reader = new BarcodeReaderGeneric { AutoRotate = false };
            reader.Options.PossibleFormats = new List<BarcodeFormat> { BarcodeFormat.QR_CODE };
            reader.Options.TryHarder = true;
            var source = new RGBLuminanceSource(rgb, width, height, RGBLuminanceSource.BitmapFormat.RGB24);
            Result result = reader.Decode(source);
            return result?.Text;
        }

        /// <summary>
        /// What a pairing code says: darkroom://pair?server=...&amp;token=...&amp;name=...,
        /// each value escaped as in a URL. False for any other text.
        /// </summary>
        public static bool TryParse(string text, out string server, out string token, out string name)
        {
            server = token = name = "";
            if (string.IsNullOrEmpty(text) || !text.StartsWith(Scheme, StringComparison.Ordinal)) return false;
            foreach (string part in text.Substring(Scheme.Length).Split('&'))
            {
                int at = part.IndexOf('=');
                if (at <= 0) continue;
                string value;
                try
                {
                    value = Uri.UnescapeDataString(part.Substring(at + 1));
                }
                catch (UriFormatException)
                {
                    return false;
                }
                switch (part.Substring(0, at))
                {
                    case "server": server = value.TrimEnd('/'); break;
                    case "token": token = value; break;
                    case "name": name = value; break;
                }
            }
            return (server.StartsWith("https://", StringComparison.Ordinal) || server.StartsWith("http://", StringComparison.Ordinal))
                && server.Length > 10 && token.Length > 0;
        }
    }
}
