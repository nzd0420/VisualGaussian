using System;
using System.Globalization;
using UnityEngine;

namespace Darkroom
{
    /// <summary>
    /// Where each passthrough camera sits in this headset, as the headset itself says:
    /// Android's lens pose (translation and rotation) of its two cameras. Every headset
    /// leaves the factory with numbers of its own, so the server is given this one's with
    /// each photo instead of assuming those of the headset the project was made with
    /// (scripts/quest_cameras.json, which it falls back to when none are given).
    /// </summary>
    public static class LensPose
    {
        static bool asked;
        static readonly string[] query = new string[2];

        /// <summary>What was found, in words, for the log.</summary>
        public static string Said { get; private set; } = "not asked for";

        /// <summary>"&lt=x,y,z&lr=x,y,z,w" for the left (0) or right (1) camera, or
        /// nothing when the headset did not say. Asked for once, on the main thread.</summary>
        public static string Query(int side)
        {
            if (!asked)
            {
                asked = true;
                try
                {
                    Read();
                }
                catch (Exception error)
                {
                    query[0] = query[1] = null;
                    Said = "not read: " + error.Message;
                }
            }
            return query[side];
        }

        static bool Finite(float[] values, int count)
        {
            if (values == null || values.Length != count) return false;
            foreach (float value in values)
                if (float.IsNaN(value) || float.IsInfinity(value)) return false;
            return true;
        }

        static string Numbers(float[] values)
        {
            var parts = new string[values.Length];
            for (int i = 0; i < values.Length; i++) parts[i] = values[i].ToString("F8", CultureInfo.InvariantCulture);
            return string.Join(",", parts);
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        /// <summary>A camera characteristic that is an array, or null. The call is made
        /// with the method's own signature (it returns an Object) and the array is taken
        /// out of what comes back.</summary>
        static T Value<T>(AndroidJavaObject characteristics, AndroidJavaObject key) where T : class
        {
            using var value = characteristics.Call<AndroidJavaObject>("get", key);
            return value == null ? null : AndroidJNIHelper.ConvertFromJNIArray<T>(value.GetRawObject());
        }

        static void Read()
        {
            using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
            using var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
            using var manager = activity.Call<AndroidJavaObject>("getSystemService", "camera");
            using var names = new AndroidJavaClass("android.hardware.camera2.CameraCharacteristics");
            using var translationKey = names.GetStatic<AndroidJavaObject>("LENS_POSE_TRANSLATION");
            using var rotationKey = names.GetStatic<AndroidJavaObject>("LENS_POSE_ROTATION");
            var translations = new float[2][];
            var rotations = new float[2][];
            int found = 0;
            foreach (string id in manager.Call<string[]>("getCameraIdList"))
            {
                using var characteristics = manager.Call<AndroidJavaObject>("getCameraCharacteristics", id);
                float[] translation = Value<float[]>(characteristics, translationKey);
                float[] rotation = Value<float[]>(characteristics, rotationKey);
                if (!Finite(translation, 3) || !Finite(rotation, 4)) continue;
                // Meta marks its cameras: source 0 is a passthrough camera, position 0 the
                // left one and 1 the right. Both are arrays of one byte.
                int source = -1, position = -1;
                using (var keys = characteristics.Call<AndroidJavaObject>("getKeys"))
                {
                    int count = keys.Call<int>("size");
                    for (int i = 0; i < count; i++)
                    {
                        using var key = keys.Call<AndroidJavaObject>("get", i);
                        string name = key.Call<string>("getName");
                        bool isSource = name == "com.meta.extra_metadata.camera_source";
                        if (!isSource && name != "com.meta.extra_metadata.position") continue;
                        sbyte[] mark = null;
                        try
                        {
                            mark = Value<sbyte[]>(characteristics, key);
                        }
                        catch (Exception)
                        {
                            // Not an array of bytes on this system: go by where the camera is.
                        }
                        if (mark == null || mark.Length == 0) continue;
                        if (isSource) source = mark[0];
                        else position = mark[0];
                    }
                }
                if (source > 0) continue;
                // Without the mark: the left camera is left of the head's middle.
                int side = position == 0 || position == 1 ? position : translation[0] < 0f ? 0 : 1;
                if (translations[side] != null) continue;
                translations[side] = translation;
                rotations[side] = rotation;
                found++;
            }
            if (found != 2)
            {
                Said = $"the headset named {found} of its 2 cameras: the server's own numbers are used";
                return;
            }
            for (int side = 0; side < 2; side++)
                query[side] = "&lt=" + Numbers(translations[side]) + "&lr=" + Numbers(rotations[side]);
            Said = $"left at ({Numbers(translations[0])}) turned ({Numbers(rotations[0])}),"
                + $" right at ({Numbers(translations[1])}) turned ({Numbers(rotations[1])})";
        }
#else
        static void Read()
        {
            Said = "not on a headset";
        }
#endif
    }
}
