using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEditor.XR.OpenXR.Features;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.XR;
using UnityEngine.Rendering;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// Sets the project up for a Quest and builds the app, from the command line, so that
    /// none of it depends on clicking through the editor:
    ///
    ///   Unity -batchmode -projectPath app -buildTarget Android -quit \
    ///         -executeMethod Darkroom.EditorTools.ProjectSetup.Configure
    ///   Unity -batchmode -projectPath app -buildTarget Android \
    ///         -executeMethod Darkroom.EditorTools.ProjectSetup.BuildAndroid
    ///
    /// The second writes app/Build/darkroom.apk.
    /// </summary>
    public static class ProjectSetup
    {
        const string ScenePath = "Assets/Darkroom/Darkroom.unity";
        const string ApkPath = "Build/darkroom.apk";
        // The app's icon in the headset's library: launcher/make_icon.py draws the pictures.
        const string IconFolder = "Assets/Darkroom/Icon/";

        public static void Configure()
        {
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, "com.darkroom.app");
            PlayerSettings.SetScriptingBackend(NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
            PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
            PlayerSettings.Android.minSdkVersion = (AndroidSdkVersions)32;
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.Vulkan });
            PlayerSettings.Android.forceInternetPermission = true;
            // Gaussians are trained and blended as sRGB values, which is what Gamma keeps.
            PlayerSettings.colorSpace = ColorSpace.Gamma;
            PlayerSettings.enableFrameTimingStats = true;
            // No "Made with Unity" screen. It is drawn before the scene is there, so before
            // passthrough is, and for as long as it stays the headset shows the boundary:
            // hiding it is only granted while passthrough is on screen (Headset.cs).
            PlayerSettings.SplashScreen.show = false;
            PlayerSettings.SplashScreen.showUnityLogo = false;

            // OpenXR as the headset runtime, with Meta's Quest support.
            if (!EditorBuildSettings.TryGetConfigObject(XRGeneralSettings.k_SettingsKey,
                    out XRGeneralSettingsPerBuildTarget perTarget) || perTarget == null)
            {
                perTarget = ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();
                AssetDatabase.CreateFolder("Assets", "XR");
                AssetDatabase.CreateAsset(perTarget, "Assets/XR/XRGeneralSettingsPerBuildTarget.asset");
                EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey, perTarget, true);
            }
            if (!perTarget.HasSettingsForBuildTarget(BuildTargetGroup.Android))
            {
                perTarget.CreateDefaultSettingsForBuildTarget(BuildTargetGroup.Android);
            }
            if (!perTarget.HasManagerSettingsForBuildTarget(BuildTargetGroup.Android))
            {
                perTarget.CreateDefaultManagerSettingsForBuildTarget(BuildTargetGroup.Android);
            }
            var manager = perTarget.ManagerSettingsForBuildTarget(BuildTargetGroup.Android);
            if (!XRPackageMetadataStore.AssignLoader(manager, typeof(OpenXRLoader).FullName,
                    BuildTargetGroup.Android))
            {
                Debug.LogError("[setup] could not make OpenXR the loader for Android");
            }
            EditorUtility.SetDirty(perTarget);

            var openXr = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            FeatureHelpers.RefreshFeatures(BuildTargetGroup.Android);
            foreach (var feature in openXr.GetFeatures())
            {
                string type = feature.GetType().Name;
                // Quest support, the Touch controllers, and passthrough: the AR session and
                // camera, and composition layers, which is how the passthrough layer is shown.
                // Boundary visibility lets the app ask for no boundary (Headset.cs).
                // Anchors keep a scan on the real room when the headset moves its
                // coordinates under it (Room.cs).
                // HeadTrack is the app's own: the head at a photo's moment (HeadTrack.cs).
                // Occlusion is how the depth sensor's map is had (Depth.cs).
                // Performance settings let the app ask for the GPU's full speed (Headset.cs).
                if (type == "MetaQuestFeature" || type == "OculusTouchControllerProfile"
                    || type == "MetaQuestTouchPlusControllerProfile"
                    || type == "ARSessionFeature" || type == "ARCameraFeature"
                    || type == "OpenXRCompositionLayersFeature"
                    || type == "BoundaryVisibilityFeature" || type == "ARAnchorFeature"
                    || type == "HeadTrack" || type == "AROcclusionFeature"
                    || type == "XrPerformanceSettingsFeature")
                {
                    feature.enabled = true;
                    EditorUtility.SetDirty(feature);
                    Debug.Log($"[setup] OpenXR feature on: {type}");
                }
            }
            // Pictures from the passthrough cameras, for scanning.
            var cameraFeature = openXr.GetFeature<UnityEngine.XR.OpenXR.Features.Meta.ARCameraFeature>();
            cameraFeature.cameraImageSupportEnabled = true;
            // The headset's own loading screen, before the app's first frame, over the room
            // as well, so that there is no closed-in moment on the way in.
            cameraFeature.passthroughPreSplashScreen = true;
            EditorUtility.SetDirty(cameraFeature);
            openXr.renderMode = OpenXRSettings.RenderMode.SinglePassInstanced;
            EditorUtility.SetDirty(openXr);

            SetIcons();
            BuildScene();
            AssetDatabase.SaveAssets();
            Debug.Log("[setup] done");
        }

        /// <summary>
        /// The app's icon: whole, for where one picture is wanted, and as the layers that
        /// Android cuts to a shape of its own: what is behind, what is in front, and the
        /// same in one colour for a launcher that tints. Without this the app has Unity's.
        /// </summary>
        static void SetIcons()
        {
            Texture2D whole = Picture("icon.png"), back = Picture("icon-back.png"), front = Picture("icon-front.png"),
                mono = Picture("icon-mono.png");
            if (whole == null || back == null || front == null || mono == null)
            {
                Debug.LogWarning("[setup] the icon's pictures are not all there: " + IconFolder);
                return;
            }
            // One picture for wherever one is wanted; for Android, which this version of
            // Unity gives only the layered kind, the three layers.
            PlayerSettings.SetIcons(NamedBuildTarget.Unknown, new[] { whole }, IconKind.Any);
            var layered = PlayerSettings.GetPlatformIcons(NamedBuildTarget.Android,
                UnityEditor.Android.AndroidPlatformIconKind.Adaptive);
            foreach (var icon in layered) icon.SetTextures(back, front, mono);
            PlayerSettings.SetPlatformIcons(NamedBuildTarget.Android,
                UnityEditor.Android.AndroidPlatformIconKind.Adaptive, layered);
            Debug.Log($"[setup] the app's icon is set: {layered.Length} sizes, three layers each");
        }

        static Texture2D Picture(string name)
        {
            string path = IconFolder + name;
            if (AssetImporter.GetAtPath(path) is TextureImporter importer
                && (importer.textureCompression != TextureImporterCompression.Uncompressed || importer.mipmapEnabled
                    || importer.npotScale != TextureImporterNPOTScale.None || !importer.alphaIsTransparency))
            {
                // As it was drawn: not squeezed, not made a power of two, no smaller copies.
                importer.textureCompression = TextureImporterCompression.Uncompressed;
                importer.mipmapEnabled = false;
                importer.npotScale = TextureImporterNPOTScale.None;
                importer.alphaIsTransparency = true;
                importer.SaveAndReimport();
            }
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }

        /// <summary>The one scene: a head that follows the headset, the viewer, a readout.</summary>
        static void BuildScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var rig = new GameObject("Rig");
            rig.AddComponent<Headset>();
            rig.AddComponent<Room>();
            var head = new GameObject("Head") { tag = "MainCamera" };
            head.transform.SetParent(rig.transform, false);
            head.transform.localPosition = new Vector3(0f, 1.6f, 0f); // until tracking starts
            var camera = head.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0f, 0f, 0f, 0f);
            camera.nearClipPlane = 0.05f;
            camera.farClipPlane = 100f;
            var driver = head.AddComponent<TrackedPoseDriver>();
            driver.positionInput = new InputActionProperty(new InputAction("head position",
                binding: "<XRHMD>/centerEyePosition", expectedControlType: "Vector3"));
            driver.rotationInput = new InputActionProperty(new InputAction("head rotation",
                binding: "<XRHMD>/centerEyeRotation", expectedControlType: "Quaternion"));

            // The right controller's aim, to point at the menu with, and the line it draws.
            var aim = new GameObject("Right Aim");
            aim.transform.SetParent(rig.transform, false);
            var aimDriver = aim.AddComponent<TrackedPoseDriver>();
            aimDriver.positionInput = new InputActionProperty(new InputAction("right aim position",
                binding: "<XRController>{RightHand}/pointerPosition", expectedControlType: "Vector3"));
            aimDriver.rotationInput = new InputActionProperty(new InputAction("right aim rotation",
                binding: "<XRController>{RightHand}/pointerRotation", expectedControlType: "Quaternion"));

            // Passthrough: the real room shows wherever the picture is transparent.
            new GameObject("AR Session").AddComponent<ARSession>();
            var cameraManager = head.AddComponent<ARCameraManager>();
            // The depth sensor, off until photos are taken and the wearer has allowed it.
            var occlusion = head.AddComponent<AROcclusionManager>();
            occlusion.enabled = false;

            var viewer = new GameObject("Darkroom").AddComponent<DarkroomViewer>();
            var viewerFields = new SerializedObject(viewer);
            viewerFields.FindProperty("splatShader").objectReferenceValue =
                AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Splats.shader");
            viewerFields.FindProperty("compositeShader").objectReferenceValue =
                AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/SplatComposite.shader");
            viewerFields.ApplyModifiedPropertiesWithoutUndo();

            // The status panel, low in the view in front of the eyes.
            var panelShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Panel.shader");
            var board = new GameObject("Status");
            board.transform.SetParent(head.transform, false);
            board.transform.localPosition = new Vector3(0f, -0.2f, 0.8f);
            var statusPanel = MakePanel(board, panelShader, 0.46f, 0);
            var hud = board.AddComponent<Hud>();
            var hudFields = new SerializedObject(hud);
            hudFields.FindProperty("panel").objectReferenceValue = statusPanel;
            hudFields.FindProperty("viewer").objectReferenceValue = viewer;
            hudFields.ApplyModifiedPropertiesWithoutUndo();

            // A black sheet in front of the eyes, to hide the real room behind the scene.
            var sheet = GameObject.CreatePrimitive(PrimitiveType.Quad);
            sheet.name = "Backdrop";
            UnityEngine.Object.DestroyImmediate(sheet.GetComponent<Collider>());
            sheet.transform.SetParent(head.transform, false);
            sheet.transform.localPosition = new Vector3(0f, 0f, 1f);
            sheet.transform.localScale = new Vector3(40f, 40f, 1f);
            var black = new Material(AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Backdrop.shader"));
            AssetDatabase.CreateAsset(black, "Assets/Darkroom/Backdrop.mat");
            var sheetRenderer = sheet.GetComponent<MeshRenderer>();
            sheetRenderer.sharedMaterial = black;
            sheetRenderer.shadowCastingMode = ShadowCastingMode.Off;
            sheetRenderer.receiveShadows = false;
            sheetRenderer.enabled = false;

            var controls = viewer.gameObject.AddComponent<Controls>();
            var controlFields = new SerializedObject(controls);
            controlFields.FindProperty("viewer").objectReferenceValue = viewer;
            controlFields.FindProperty("backdrop").objectReferenceValue = sheetRenderer;
            controlFields.ApplyModifiedPropertiesWithoutUndo();
            var scanner = viewer.gameObject.AddComponent<Scanner>();
            var scannerFields = new SerializedObject(scanner);
            scannerFields.FindProperty("viewer").objectReferenceValue = viewer;
            scannerFields.FindProperty("cameraManager").objectReferenceValue = cameraManager;
            var markerMaterial = new Material(AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Marker.shader"));
            AssetDatabase.CreateAsset(markerMaterial, "Assets/Darkroom/Marker.mat");
            scannerFields.FindProperty("markerMaterial").objectReferenceValue = markerMaterial;
            var depth = viewer.gameObject.AddComponent<Depth>();
            var depthFields = new SerializedObject(depth);
            depthFields.FindProperty("occlusion").objectReferenceValue = occlusion;
            depthFields.FindProperty("shader").objectReferenceValue =
                AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/DepthRead.shader");
            depthFields.ApplyModifiedPropertiesWithoutUndo();
            scannerFields.FindProperty("depth").objectReferenceValue = depth;
            // Which computer the headset works with: read from a QR code (Pairing).
            var pairing = viewer.gameObject.AddComponent<Pairing>();
            var pairingFields = new SerializedObject(pairing);
            pairingFields.FindProperty("viewer").objectReferenceValue = viewer;
            pairingFields.FindProperty("cameraManager").objectReferenceValue = cameraManager;
            pairingFields.ApplyModifiedPropertiesWithoutUndo();
            scannerFields.ApplyModifiedPropertiesWithoutUndo();
            hudFields.FindProperty("controls").objectReferenceValue = controls;
            hudFields.FindProperty("scanner").objectReferenceValue = scanner;
            hudFields.FindProperty("head").objectReferenceValue = head.transform;
            hudFields.ApplyModifiedPropertiesWithoutUndo();

            // The menu and settings panel, and the line from the right hand that points at it.
            var menuObject = new GameObject("Menu");
            var menuPanelObject = new GameObject("Panel");
            menuPanelObject.transform.SetParent(menuObject.transform, false);
            var menuPanel = MakePanel(menuPanelObject, panelShader, 0.56f, 1);
            var line = aim.AddComponent<LineRenderer>();
            line.sharedMaterial = markerMaterial;
            line.positionCount = 2;
            line.useWorldSpace = true;
            line.startWidth = 0.004f;
            line.endWidth = 0.002f;
            line.shadowCastingMode = ShadowCastingMode.Off;
            line.receiveShadows = false;
            line.enabled = false;
            var menu = menuObject.AddComponent<Menu>();
            var menuFields = new SerializedObject(menu);
            menuFields.FindProperty("panel").objectReferenceValue = menuPanel;
            menuFields.FindProperty("viewer").objectReferenceValue = viewer;
            menuFields.FindProperty("controls").objectReferenceValue = controls;
            menuFields.FindProperty("scanner").objectReferenceValue = scanner;
            menuFields.FindProperty("head").objectReferenceValue = head.transform;
            menuFields.FindProperty("pointer").objectReferenceValue = aim.transform;
            menuFields.FindProperty("line").objectReferenceValue = line;
            menuFields.ApplyModifiedPropertiesWithoutUndo();

            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        }

        static Panel MakePanel(GameObject on, Shader shader, float width, int order)
        {
            var panel = on.AddComponent<Panel>();
            var fields = new SerializedObject(panel);
            fields.FindProperty("shader").objectReferenceValue = shader;
            fields.FindProperty("width").floatValue = width;
            fields.FindProperty("order").intValue = order;
            fields.ApplyModifiedPropertiesWithoutUndo();
            return panel;
        }

        public static void BuildAndroid()
        {
            // Set here as well as in Configure, so that a project set up before there was
            // an icon is built with it.
            SetIcons();
            AssetDatabase.SaveAssets();
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = ApkPath,
                target = BuildTarget.Android,
                options = BuildOptions.None,
            });
            var summary = report.summary;
            Debug.Log($"[build] {summary.result}: {summary.totalSize / 1e6:F1} MB, "
                + $"{summary.totalErrors} errors, {summary.totalTime.TotalSeconds:F0} s");
            EditorApplication.Exit(summary.result == BuildResult.Succeeded ? 0 : 1);
        }
    }
}
