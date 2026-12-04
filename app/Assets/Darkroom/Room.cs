using System;
using Unity.Collections;
using UnityEngine;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Management;

namespace Darkroom
{
    /// <summary>
    /// The room, held on to.
    ///
    /// The headset's coordinates are its own, and it changes them: when it recognises a
    /// place it mapped on another day, or joins two of its maps, every position it reports
    /// moves and turns at once, the real room staying where it is. A scene drawn at fixed
    /// coordinates then stands turned and shifted in the room, from one frame to the next,
    /// and photos taken after that are in other coordinates than the scan they join.
    ///
    /// So a scan is not kept in the headset's coordinates but in the room's: a spatial
    /// anchor is made where the scan starts, which the headset keeps on the same spot of
    /// the real room whatever it does to its coordinates. "The room" here is the headset's
    /// coordinates as they were at that moment. Head poses go to the server in the room's
    /// coordinates (Point, Rotation), and the scene is drawn through ToWorld, which is the
    /// identity until the headset's coordinates move.
    ///
    /// Without anchors (another headset, or the permission refused) everything is as it
    /// was: the room is the headset's coordinates.
    /// </summary>
    [DefaultExecutionOrder(-100)] // before those that ask where the room is
    public class Room : MonoBehaviour
    {
        // The anchor is followed in steps this large, measured where the head is: what it
        // reports from one frame to the next wavers by less, and a scene that wavered
        // with it would be worse than one a centimetre out.
        const float SlackMetres = 0.01f, SlackDegrees = 0.3f;

        static Room one;

        XRAnchorSubsystem anchors;
        TrackableId held = TrackableId.invalidId;
        Pose first, last; // the anchor when it was made, and as it is followed now
        int asked;
        Matrix4x4 toWorld = Matrix4x4.identity, fromWorld = Matrix4x4.identity;
        Quaternion turnFromWorld = Quaternion.identity;

        /// <summary>From the room's coordinates to the headset's, as they are now.</summary>
        public static Matrix4x4 ToWorld => one != null ? one.toWorld : Matrix4x4.identity;

        /// <summary>A point given in the headset's coordinates, in the room's.</summary>
        public static Vector3 Point(Vector3 world) => one != null ? one.fromWorld.MultiplyPoint3x4(world) : world;

        public static Quaternion Rotation(Quaternion world) => one != null ? one.turnFromWorld * world : world;

        public static Vector3 Direction(Vector3 world) => one != null ? one.turnFromWorld * world : world;

        /// <summary>Whether there is an anchor: without one the room is not held.</summary>
        public static bool Held => one != null && one.held != TrackableId.invalidId;

        /// <summary>Start again from here: the room is the headset's coordinates as they
        /// are now, held by a new anchor at this point.</summary>
        public static void Hold(Vector3 at)
        {
            if (one != null) one.HoldAt(at);
        }

        /// <summary>Let go: the room is the headset's coordinates again.</summary>
        public static void Release()
        {
            if (one == null) return;
            one.asked++;
            one.Drop();
        }

        void Awake()
        {
            one = this;
        }

        void OnDestroy()
        {
            if (one == this) one = null;
        }

        void Find()
        {
            if (anchors != null) return;
            var loader = XRGeneralSettings.Instance != null && XRGeneralSettings.Instance.Manager != null
                ? XRGeneralSettings.Instance.Manager.activeLoader : null;
            anchors = loader != null ? loader.GetLoadedSubsystem<XRAnchorSubsystem>() : null;
            if (anchors != null && !anchors.running) anchors.Start();
        }

        void Drop()
        {
            if (held != TrackableId.invalidId && anchors != null) anchors.TryRemoveAnchor(held);
            held = TrackableId.invalidId;
            toWorld = fromWorld = Matrix4x4.identity;
            turnFromWorld = Quaternion.identity;
        }

        async void HoldAt(Vector3 at)
        {
            int mine = ++asked;
            Drop();
            Find();
            if (anchors == null)
            {
                Debug.Log("[darkroom] room: this headset gives no anchors: the scene goes by the headset's coordinates");
                return;
            }
            try
            {
                var result = await anchors.TryAddAnchorAsync(new Pose(at, Quaternion.identity));
                if (!result.status.IsSuccess())
                {
                    Debug.LogWarning($"[darkroom] room: no anchor could be made ({result.status}): the scene goes by the headset's coordinates");
                    return;
                }
                if (mine != asked)
                {
                    // Asked again, or let go, while this one was being made.
                    anchors.TryRemoveAnchor(result.value.trackableId);
                    return;
                }
                held = result.value.trackableId;
                first = last = result.value.pose;
                Debug.Log($"[darkroom] room: held by an anchor at {first.position.x:F2}, {first.position.y:F2}, {first.position.z:F2}");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"[darkroom] room: making an anchor failed: {error.Message}");
            }
        }

        void Update()
        {
            if (anchors == null || !anchors.running) return;
            // Asked every frame, whether or not an anchor is held, so that nothing piles up.
            using var changes = anchors.GetChanges(Allocator.Temp);
            Follow(changes.added);
            Follow(changes.updated);
            foreach (TrackableId gone in changes.removed)
            {
                if (gone != held) continue;
                // The scene stays where it was last known to be.
                held = TrackableId.invalidId;
                Debug.LogWarning("[darkroom] room: the headset dropped the anchor: the scene is no longer held");
            }
        }

        void Follow(NativeArray<XRAnchor> some)
        {
            foreach (XRAnchor anchor in some)
            {
                if (anchor.trackableId != held || anchor.trackingState == TrackingState.None) continue;
                Pose pose = anchor.pose;
                Matrix4x4 next = Matrix4x4.TRS(pose.position, pose.rotation, Vector3.one)
                    * Matrix4x4.TRS(first.position, first.rotation, Vector3.one).inverse;
                // How far what is at the head would move: an anchor a long way off turns a
                // little and moves things here a lot.
                Vector3 here = Camera.main != null ? Camera.main.transform.position : pose.position;
                float moved = (next.MultiplyPoint3x4(fromWorld.MultiplyPoint3x4(here)) - here).magnitude;
                float turned = Quaternion.Angle(last.rotation, pose.rotation);
                if (moved < SlackMetres && turned < SlackDegrees) continue;
                if (moved > 0.05f || turned > 2f)
                {
                    Debug.Log($"[darkroom] room: the headset's coordinates moved {moved * 100f:F0} cm and turned {turned:F1} degrees: the scene stays on the room");
                }
                last = pose;
                toWorld = next;
                fromWorld = next.inverse;
                turnFromWorld = Quaternion.Inverse(pose.rotation * Quaternion.Inverse(first.rotation));
            }
        }
    }
}
