using System;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.XR.OpenXR.Features;
#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.XR.OpenXR.Features;
#endif

namespace Darkroom
{
    /// <summary>
    /// Where the head was at a moment of the app's choosing, asked of the headset itself.
    ///
    /// The pose a frame is given is a prediction: where the head will be when the frame
    /// reaches the eyes, 20 ms on while only the room is shown and 60 or more while a
    /// large scene is drawn. A photo paired with the frames' poses gets a prediction, and
    /// one interpolated between two frames at that. Photos added while a scene trained
    /// were a degree out against their poses where the scan's own were half a degree.
    ///
    /// OpenXR answers for any moment (xrLocateSpace), and for one already past it answers
    /// from what it tracked. Unity does not pass that on, so this feature keeps the
    /// handles Unity's OpenXR plugin is given and calls the function directly. The scanner
    /// asks for the head at each photo's own timestamp (Scanner.HeadAt).
    /// </summary>
#if UNITY_EDITOR
    [OpenXRFeature(UiName = "Darkroom: the head at a moment",
        BuildTargetGroups = new[] { BuildTargetGroup.Android, BuildTargetGroup.Standalone },
        Company = "Darkroom", Desc = "Asks OpenXR where the head was at the moment a photo was taken.",
        Version = "1.0.0", FeatureId = "app.darkroom.headtrack")]
#endif
    public class HeadTrack : OpenXRFeature
    {
        [StructLayout(LayoutKind.Sequential)]
        struct Posef
        {
            public float qx, qy, qz, qw, px, py, pz;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct ReferenceSpaceCreateInfo
        {
            public int type; // XR_TYPE_REFERENCE_SPACE_CREATE_INFO
            public IntPtr next;
            public int referenceSpaceType;
            public Posef pose;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct SpaceLocation
        {
            public int type; // XR_TYPE_SPACE_LOCATION
            public IntPtr next;
            public ulong flags;
            public Posef pose;
        }

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate int GetProcAddr(ulong instance, [MarshalAs(UnmanagedType.LPStr)] string name, out IntPtr function);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate int CreateReferenceSpace(ulong session, ref ReferenceSpaceCreateInfo info, out ulong space);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate int DestroySpace(ulong space);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate int LocateSpace(ulong space, ulong baseSpace, long time, ref SpaceLocation location);

        const int TypeReferenceSpaceCreateInfo = 37, TypeSpaceLocation = 42, ReferenceSpaceView = 1;
        const ulong OrientationValid = 1, PositionValid = 2;

        static CreateReferenceSpace createSpace;
        static DestroySpace destroySpace;
        static LocateSpace locateSpace;
        static ulong viewSpace, appSpace;

        /// <summary>Whether the headset can be asked at all.</summary>
        public static bool Ready => locateSpace != null && viewSpace != 0 && appSpace != 0;

        /// <summary>Why not, if not: for the log.</summary>
        public static string Trouble { get; private set; } = "the feature is not on";

        protected override bool OnInstanceCreate(ulong xrInstance)
        {
            try
            {
                var find = Marshal.GetDelegateForFunctionPointer<GetProcAddr>(xrGetInstanceProcAddr);
                IntPtr create = Find(find, xrInstance, "xrCreateReferenceSpace");
                IntPtr destroy = Find(find, xrInstance, "xrDestroySpace");
                IntPtr locate = Find(find, xrInstance, "xrLocateSpace");
                bool found = create != IntPtr.Zero && destroy != IntPtr.Zero && locate != IntPtr.Zero;
                createSpace = found ? Marshal.GetDelegateForFunctionPointer<CreateReferenceSpace>(create) : null;
                destroySpace = found ? Marshal.GetDelegateForFunctionPointer<DestroySpace>(destroy) : null;
                locateSpace = found ? Marshal.GetDelegateForFunctionPointer<LocateSpace>(locate) : null;
                Trouble = locateSpace == null ? "OpenXR's functions were not found" : "no session yet";
            }
            catch (Exception error)
            {
                createSpace = null;
                locateSpace = null;
                Trouble = error.Message;
            }
            return true; // the app runs without this
        }

        static IntPtr Find(GetProcAddr find, ulong instance, string name)
        {
            return find(instance, name, out IntPtr function) >= 0 ? function : IntPtr.Zero;
        }

        protected override void OnSessionCreate(ulong xrSession)
        {
            viewSpace = 0;
            if (createSpace == null) return;
            var info = new ReferenceSpaceCreateInfo
            {
                type = TypeReferenceSpaceCreateInfo,
                referenceSpaceType = ReferenceSpaceView,
                pose = new Posef { qw = 1f },
            };
            int result = createSpace(xrSession, ref info, out ulong space);
            if (result >= 0) viewSpace = space;
            Trouble = result >= 0 ? "" : $"the head's space could not be made ({result})";
        }

        protected override void OnAppSpaceChange(ulong xrSpace)
        {
            appSpace = xrSpace;
        }

        protected override void OnSessionDestroy(ulong xrSession)
        {
            if (viewSpace != 0 && destroySpace != null) destroySpace(viewSpace);
            viewSpace = 0;
            appSpace = 0;
        }

        protected override void OnInstanceDestroy(ulong xrInstance)
        {
            createSpace = null;
            destroySpace = null;
            locateSpace = null;
        }

        /// <summary>
        /// The head at a moment, on the headset's clock in nanoseconds: its position and
        /// rotation as Unity has a tracked device's, before the camera's parents move it.
        /// False if the headset cannot say (too long ago, or tracking was lost).
        /// </summary>
        public static bool At(long nanoseconds, out Vector3 position, out Quaternion rotation)
        {
            position = default;
            rotation = Quaternion.identity;
            if (!Ready) return false;
            var location = new SpaceLocation { type = TypeSpaceLocation };
            if (locateSpace(viewSpace, appSpace, nanoseconds, ref location) < 0) return false;
            if ((location.flags & (OrientationValid | PositionValid)) != (OrientationValid | PositionValid)) return false;
            // OpenXR's axes have z towards the viewer; Unity's have it away.
            Posef pose = location.pose;
            position = new Vector3(pose.px, pose.py, -pose.pz);
            rotation = new Quaternion(-pose.qx, -pose.qy, pose.qz, pose.qw);
            return true;
        }
    }
}
