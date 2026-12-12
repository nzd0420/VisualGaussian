using System;
using System.Globalization;
using System.Text.RegularExpressions;
using UnityEngine;

namespace Darkroom
{
    /// <summary>What GET /api/status says about the training run and its scene.</summary>
    [Serializable]
    public class ServerStatus
    {
        public string state = "";
        public int run, step, max_steps, gaussians;
        public float steps_per_sec;
        /// <summary>Why the run stopped, when its state is "error": the server's own
        /// words, a Python traceback as a rule.</summary>
        public string error = "";

        /// <summary>The last line of what went wrong, which is the one that says what:
        /// "ModuleNotFoundError: No module named 'packaging'". Short enough for a panel.</summary>
        public string Fault
        {
            get
            {
                if (string.IsNullOrEmpty(error)) return "";
                string[] lines = error.Split(new[] { '\n', '\r' }, StringSplitOptions.RemoveEmptyEntries);
                string last = lines.Length > 0 ? lines[lines.Length - 1].Trim() : "";
                return last.Length > 110 ? last.Substring(0, 110) + "..." : last;
            }
        }

        static readonly Regex ToWorldPattern = new Regex(
            "\"to_world\"\\s*:\\s*\\[\\s*\\[(.*?)\\]\\s*\\]", RegexOptions.Singleline);
        static readonly Regex Number = new Regex(@"-?\d+(\.\d+)?([eE][-+]?\d+)?");
        static readonly Regex CentrePattern = new Regex("\"center\"\\s*:\\s*\\[(.*?)\\]");
        static readonly Regex RadiusPattern = new Regex(
            "\"radius\"\\s*:\\s*(-?\\d+(\\.\\d+)?([eE][-+]?\\d+)?)");

        public static ServerStatus Parse(string json)
        {
            return JsonUtility.FromJson<ServerStatus>(json) ?? new ServerStatus();
        }

        /// <summary>
        /// The scene's place in Unity's world, from the status JSON, if it has one.
        ///
        /// The server's `to_world` (4x4, rows first) maps the scene it trains, which it has
        /// re-centred and re-scaled, back to the capture's world in metres: x right, y down,
        /// z forward, right-handed. Unity's world is x right, y up, z forward, left-handed,
        /// so flipping y finishes the job. The result mirrors; the shader allows for that.
        /// </summary>
        public static bool TryToWorld(string json, out Matrix4x4 toWorld)
        {
            toWorld = Matrix4x4.identity;
            var found = ToWorldPattern.Match(json);
            if (!found.Success) return false;
            var numbers = Number.Matches(found.Groups[1].Value);
            if (numbers.Count != 16) return false;
            for (int i = 0; i < 16; i++)
            {
                toWorld[i / 4, i % 4] = float.Parse(numbers[i].Value, CultureInfo.InvariantCulture);
            }
            toWorld = Matrix4x4.Scale(new Vector3(1f, -1f, 1f)) * toWorld;
            return true;
        }

        /// <summary>The scene's middle and size, in its own coordinates, if the status has
        /// them. Left alone otherwise.</summary>
        public static void TryBounds(string json, ref Vector3 centre, ref float radius)
        {
            var found = CentrePattern.Match(json);
            var numbers = found.Success ? Number.Matches(found.Groups[1].Value) : null;
            if (numbers != null && numbers.Count == 3)
            {
                for (int i = 0; i < 3; i++)
                {
                    centre[i] = float.Parse(numbers[i].Value, CultureInfo.InvariantCulture);
                }
            }
            var size = RadiusPattern.Match(json);
            if (size.Success) radius = float.Parse(size.Groups[1].Value, CultureInfo.InvariantCulture);
        }
    }
}
