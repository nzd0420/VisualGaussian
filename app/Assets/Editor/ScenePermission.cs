using System;
using System.Collections.Generic;
using Unity.XR.Management.AndroidManifest.Editor;
using UnityEditor;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Meta;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// The headset gives its depth map only to an app the wearer has allowed to use
    /// "spatial data", and asks only on behalf of an app whose manifest names that
    /// permission. Unity's package names it for planes and meshes and not for depth, so it
    /// is named here, whenever the depth feature is on in the build.
    /// </summary>
    class ScenePermission : IAndroidManifestRequirementProvider
    {
        public int callbackOrder => 3;

        public ManifestRequirement ProvideManifestRequirement()
        {
            var elements = new List<ManifestElement>();
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            var depth = settings != null ? settings.GetFeature<AROcclusionFeature>() : null;
            if (depth != null && depth.enabled)
            {
                elements.Add(new ManifestElement
                {
                    ElementPath = new List<string> { "manifest", "uses-permission" },
                    Attributes = new Dictionary<string, string> { { "name", "com.oculus.permission.USE_SCENE" } },
                });
            }
            return new ManifestRequirement
            {
                SupportedXRLoaders = new HashSet<Type> { typeof(OpenXRLoader) },
                OverrideElements = elements,
            };
        }
    }
}
