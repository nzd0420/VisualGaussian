using UnityEngine;
using UnityEngine.InputSystem;

namespace Darkroom
{
    /// <summary>
    /// The controller buttons, and what the wearer sees: the real room or the reconstruction.
    ///
    ///   B / Y              the real room, or the reconstruction, with a fade through black
    ///   A / X              room scale, or a hologram on a table top
    ///   thumbstick press   reset: stop training and forget the scene
    ///
    /// At room scale the two are never shown one over the other, as in the web viewer: going
    /// to the reconstruction, the room first goes black, then the Gaussians appear; coming
    /// back, the other way round. The table-top hologram just stands in the real room.
    /// </summary>
    public sealed class Controls : MonoBehaviour
    {
        const float FadeSeconds = 0.3f; // each half of a switch

        static readonly int AlphaId = Shader.PropertyToID("_Alpha");

        [SerializeField] DarkroomViewer viewer;
        [SerializeField] Renderer backdrop;

        InputAction viewButton, tableButton, resetButton;
        MaterialPropertyBlock block;
        float target, at; // 0: the real room; 1: the reconstruction
        bool hadScene;

        /// <summary>The wearer has asked for the reconstruction, not the real room.</summary>
        public bool WantsReconstruction => target > 0.5f;

        void OnEnable()
        {
            block = new MaterialPropertyBlock();
            viewButton = Button("view", "secondaryButton", () =>
            {
                if (viewer.HasScene && !viewer.Table) target = 1f - target;
                Debug.Log($"[darkroom] B/Y: now wants {(target > 0.5f ? "the reconstruction" : "the real room")}");
            });
            tableButton = Button("table", "primaryButton", () =>
            {
                viewer.Table = !viewer.Table;
                Debug.Log($"[darkroom] A/X: table top {(viewer.Table ? "on" : "off")}");
            });
            resetButton = Button("reset", "thumbstickClicked", () =>
            {
                viewer.ResetAll();
                target = 0f;
            });
        }

        // The same button on either hand.
        static InputAction Button(string name, string control, System.Action pressed)
        {
            var action = new InputAction(name, InputActionType.Button, $"<XRController>/{control}");
            action.performed += _ => pressed();
            action.Enable();
            return action;
        }

        void OnDisable()
        {
            viewButton?.Dispose();
            tableButton?.Dispose();
            resetButton?.Dispose();
        }

        void Update()
        {
            SplatCloud cloud = viewer.Cloud;
            if (cloud == null) return;
            bool hasScene = viewer.HasScene;
            // The first frame of a reconstruction: switch to it. After that the choice is the
            // wearer's, so B can keep the real room in view while the scene trains.
            if (hasScene && !hadScene) target = 1f;
            if (!hasScene) target = 0f;
            hadScene = hasScene;

            if (viewer.Table)
            {
                at = target;
                Show(black: 0f, splats: 1f);
                return;
            }
            at = Mathf.MoveTowards(at, target, Time.unscaledDeltaTime / (2f * FadeSeconds));
            // First half of the way: the room goes black. Second half: the Gaussians appear.
            Show(black: Mathf.Min(1f, at * 2f), splats: Mathf.Max(0f, at * 2f - 1f));
        }

        void Show(float black, float splats)
        {
            viewer.Cloud.Opacity = splats;
            backdrop.enabled = black > 0f;
            block.SetFloat(AlphaId, black);
            backdrop.SetPropertyBlock(block);
        }
    }
}
