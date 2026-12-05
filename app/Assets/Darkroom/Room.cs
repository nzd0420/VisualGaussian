using System;
using System.Collections.Generic;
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
    /// One anchor holds what is near it. Tens of metres on, the headset's own map has
    /// bent a little between there and here, and an anchor back at the start says less
    /// and less about where things are around the wearer. So more are made along the way,
    /// one wherever the wearer is a few metres from all there are, each noted with where
    /// it is in the room's coordinates; and the room is taken from the one nearest the
    /// head. A large hall is then held as a small room is.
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

        // Another anchor where the head is this far from every one there is; the one
        // followed is changed for another only when that one is this much nearer, so
        // that standing between two does not go back and forth; and no more than this
        // many, which at these distances is a walk of a hundred metres and more.
        const float ApartMetres = 3f, NearerMetres = 0.5f;
        const int Most = 48;

        sealed class Mark
        {
            public TrackableId id;
            public Matrix4x4 anchorToRoom; // where it is in the room: noted once, when made
            public Pose now;               // where the headset says it is
            public bool tracked;
        }

        static Room one;

        XRAnchorSubsystem anchors;
        readonly List<Mark> marks = new List<Mark>();
        Mark lead; // the one the room is taken from
        int asked;
        bool making;
        float notBefore;
        Matrix4x4 toWorld = Matrix4x4.identity, fromWorld = Matrix4x4.identity;
        Quaternion turnFromWorld = Quaternion.identity;

        /// <summary>From the room's coordinates to the headset's, as they are now.</summary>
        public static Matrix4x4 ToWorld => one != null ? one.toWorld : Matrix4x4.identity;

        /// <summary>A point given in the headset's coordinates, in the room's.</summary>
        public static Vector3 Point(Vector3 world) => one != null ? one.fromWorld.MultiplyPoint3x4(world) : world;

        public static Quaternion Rotation(Quaternion world) => one != null ? one.turnFromWorld * world : world;

        public static Vector3 Direction(Vector3 world) => one != null ? one.turnFromWorld * world : world;

        /// <summary>Whether there is an anchor: without one the room is not held.</summary>
        public static bool Held => one != null && one.marks.Count > 0;

        /// <summary>How many anchors hold the room.</summary>
        public static int Anchors => one != null ? one.marks.Count : 0;

        /// <summary>Start again from here: the room is the headset's coordinates as they
        /// are now, held by a new anchor at this point.</summary>
        public static void Hold(Vector3 at)
        {
            if (one == null) return;
            one.asked++;
            one.Drop();
            one.Find();
            if (one.anchors == null)
            {
                Debug.Log("[darkroom] room: this headset gives no anchors: the scene goes by the headset's coordinates");
                return;
            }
            one.Add(at);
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
            if (anchors != null)
            {
                foreach (Mark mark in marks) anchors.TryRemoveAnchor(mark.id);
            }
            marks.Clear();
            lead = null;
            making = false;
            notBefore = 0f;
            toWorld = fromWorld = Matrix4x4.identity;
            turnFromWorld = Quaternion.identity;
        }

        static Matrix4x4 Placed(Pose pose) => Matrix4x4.TRS(pose.position, pose.rotation, Vector3.one);

        /// <summary>An anchor at this point (in the headset's coordinates): the first,
        /// which says what the room is, or another along the way.</summary>
        async void Add(Vector3 at)
        {
            int mine = asked;
            making = true;
            try
            {
                var result = await anchors.TryAddAnchorAsync(new Pose(at, Quaternion.identity));
                if (mine != asked)
                {
                    // Asked again, or let go, while this one was being made.
                    if (result.status.IsSuccess()) anchors.TryRemoveAnchor(result.value.trackableId);
                    return;
                }
                if (!result.status.IsSuccess())
                {
                    Debug.LogWarning(marks.Count == 0
                        ? $"[darkroom] room: no anchor could be made ({result.status}): the scene goes by the headset's coordinates"
                        : $"[darkroom] room: no further anchor could be made ({result.status}): the {marks.Count} there are hold the scene");
                    notBefore = Time.realtimeSinceStartup + 5f;
                    return;
                }
                Pose pose = result.value.pose;
                // Where it is in the room, by the anchor followed now. For the first that
                // is where the headset says it is: the room starts as its coordinates.
                var mark = new Mark
                {
                    id = result.value.trackableId, now = pose, tracked = true,
                    anchorToRoom = fromWorld * Placed(pose),
                };
                marks.Add(mark);
                if (lead == null) lead = mark;
                Debug.Log(marks.Count == 1
                    ? $"[darkroom] room: held by an anchor at {pose.position.x:F2}, {pose.position.y:F2}, {pose.position.z:F2}"
                    : $"[darkroom] room: anchor {marks.Count}, at {pose.position.x:F2}, {pose.position.y:F2}, {pose.position.z:F2}");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"[darkroom] room: making an anchor failed: {error.Message}");
                if (mine == asked) notBefore = Time.realtimeSinceStartup + 5f;
            }
            finally
            {
                if (mine == asked) making = false;
            }
        }

        void Update()
        {
            if (anchors == null || !anchors.running) return;
            // Asked every frame, whether or not an anchor is held, so that nothing piles up.
            using (var changes = anchors.GetChanges(Allocator.Temp))
            {
                Note(changes.added);
                Note(changes.updated);
                foreach (TrackableId gone in changes.removed)
                {
                    int at = marks.FindIndex(mark => mark.id == gone);
                    if (at < 0) continue;
                    if (marks[at] == lead) lead = null;
                    marks.RemoveAt(at);
                    // With none left the scene stays where it was last known to be.
                    Debug.LogWarning(marks.Count > 0
                        ? $"[darkroom] room: the headset dropped an anchor: {marks.Count} still hold the scene"
                        : "[darkroom] room: the headset dropped the anchor: the scene is no longer held");
                }
            }
            if (marks.Count == 0) return;

            Vector3 here = Camera.main != null ? Camera.main.transform.position : marks[0].now.position;
            Mark nearest = null;
            float least = float.MaxValue, fromAll = float.MaxValue;
            foreach (Mark mark in marks)
            {
                float away = (mark.now.position - here).magnitude;
                fromAll = Mathf.Min(fromAll, away);
                if (!mark.tracked) continue;
                if (mark == lead) away -= NearerMetres;
                if (away < least)
                {
                    least = away;
                    nearest = mark;
                }
            }
            if (nearest == null) return; // none is known just now: the scene stays as it is
            lead = nearest;

            Matrix4x4 next = Placed(lead.now) * lead.anchorToRoom.inverse;
            // How far what is at the head would move: an anchor a long way off turns a
            // little and moves things here a lot.
            float moved = (next.MultiplyPoint3x4(fromWorld.MultiplyPoint3x4(here)) - here).magnitude;
            float turned = Quaternion.Angle(next.rotation, toWorld.rotation);
            if (moved >= SlackMetres || turned >= SlackDegrees)
            {
                if (moved > 0.05f || turned > 2f)
                {
                    Debug.Log($"[darkroom] room: the headset's coordinates moved {moved * 100f:F0} cm and turned {turned:F1} degrees: the scene stays on the room");
                }
                toWorld = next;
                fromWorld = next.inverse;
                turnFromWorld = Quaternion.Inverse(next.rotation);
            }

            if (fromAll > ApartMetres && !making && marks.Count < Most
                && Time.realtimeSinceStartup >= notBefore)
            {
                Add(here);
            }
        }

        void Note(NativeArray<XRAnchor> some)
        {
            foreach (XRAnchor anchor in some)
            {
                foreach (Mark mark in marks)
                {
                    if (mark.id != anchor.trackableId) continue;
                    mark.tracked = anchor.trackingState != TrackingState.None;
                    if (mark.tracked) mark.now = anchor.pose;
                    break;
                }
            }
        }
    }
}
