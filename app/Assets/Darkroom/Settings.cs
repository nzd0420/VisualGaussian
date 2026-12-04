using System;
using UnityEngine;

namespace Darkroom
{
    /// <summary>
    /// What the wearer can set from the settings panel. Kept on the headset between runs.
    /// </summary>
    public static class Settings
    {
        public static readonly int[] StepChoices = { 3000, 7000, 15000 };
        public static readonly int[] CapChoices = { 150_000, 300_000 };
        public static readonly int[] PhotoChoices = { 120, 240, 400 };
        public static readonly int[] RenderChoices = { 70, 85, 100 };

        /// <summary>Training steps for a scan.</summary>
        public static int Steps { get => Get("steps", 7000); set => Set("steps", value); }

        /// <summary>The most Gaussians a scan is trained with. More is sharper and slower to draw.</summary>
        public static int Cap { get => Get("cap", 300_000); set => Set("cap", value); }

        /// <summary>The most photos in a scan, both cameras together.</summary>
        public static int MaxPhotos { get => Get("photos", 240); set => Set("photos", value); }

        /// <summary>The most the Gaussians are drawn at, as a percentage of the eye's full size.</summary>
        public static int RenderPercent { get => Get("render", 70); set => Set("render", value); }

        /// <summary>While a scene trains, go on taking photos wherever the wearer walks to
        /// that has none, and add them to it.</summary>
        public static bool WalkOn { get => Get("walkon", 1) != 0; set => Set("walkon", value ? 1 : 0); }

        /// <summary>Show frame rate and timings on the status panel.</summary>
        public static bool Performance { get => Get("performance", 0) != 0; set => Set("performance", value ? 1 : 0); }

        /// <summary>The panels' words in Chinese instead of English. English unless chosen;
        /// a choice made under the earlier name ("chinese") is not carried over.</summary>
        public static bool Chinese { get => Get("language.chinese", 0) != 0; set => Set("language.chinese", value ? 1 : 0); }

        /// <summary>The choice after `current`, going round.</summary>
        public static int Next(int current, int[] choices)
        {
            int at = Array.IndexOf(choices, current);
            return choices[(at + 1) % choices.Length];
        }

        /// <summary>English or Chinese, as set.</summary>
        public static string Say(string english, string chinese) => Chinese ? chinese : english;

        static int Get(string key, int fallback) => PlayerPrefs.GetInt("darkroom." + key, fallback);

        static void Set(string key, int value)
        {
            PlayerPrefs.SetInt("darkroom." + key, value);
            PlayerPrefs.Save();
        }
    }
}
