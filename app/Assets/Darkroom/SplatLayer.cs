using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace Darkroom
{
    /// <summary>
    /// The Gaussians on a picture of their own, smaller than the eye's, laid over the eye's
    /// picture afterwards.
    ///
    /// Drawing Gaussians costs by the pixel, and the way to hold the frame rate is to draw
    /// fewer pixels (Headset.cs). Shrinking the eye's whole picture does that, but takes
    /// the panels with it, and small text is the first thing to become unreadable. So only
    /// the Gaussians are drawn small: both eyes side by side on one texture, before the
    /// camera starts on the eye's picture, which stays at full size for everything else.
    /// A single triangle over the screen then puts them in, stretched, among the other
    /// transparent things: after the black sheet behind a scene, before the panels.
    ///
    /// The Gaussians are premultiplied and blended "over" on a clear picture, and that
    /// picture is blended "over" what is behind: at full size this gives the same pixels
    /// as drawing them straight in (scripts/app_check.py compares the two).
    /// </summary>
    public sealed class SplatLayer : IDisposable
    {
        static readonly int PictureId = Shader.PropertyToID("_SplatPicture");
        static readonly int EyesId = Shader.PropertyToID("_SplatEyes");

        readonly Material composite;
        readonly CommandBuffer commands = new CommandBuffer { name = "Darkroom Gaussians" };
        readonly MaterialPropertyBlock block = new MaterialPropertyBlock();
        readonly Matrix4x4[] views = new Matrix4x4[2], projections = new Matrix4x4[2];
        readonly Matrix4x4[] gpuProjections = new Matrix4x4[2];
        RenderTexture picture;

        /// <summary>One eye's share of the picture, in pixels.</summary>
        public int Width { get; private set; }

        public int Height { get; private set; }

        public SplatLayer(Shader compositeShader)
        {
            composite = new Material(compositeShader) { hideFlags = HideFlags.HideAndDontSave };
        }

        /// <summary>
        /// Draw the cloud as each of the given eyes sees it, `width` by `height` pixels an
        /// eye. The projections are Unity's own, as a camera gives them.
        /// </summary>
        public void Render(SplatCloud cloud, Matrix4x4[] eyeViews, Matrix4x4[] eyeProjections, int eyes,
            int width, int height)
        {
            Width = width;
            Height = height;
            if (picture == null || picture.width != width * eyes || picture.height != height)
            {
                Release();
                picture = new RenderTexture(width * eyes, height, 0, RenderTextureFormat.ARGB32)
                {
                    name = "Darkroom Gaussians",
                    filterMode = FilterMode.Bilinear,
                    wrapMode = TextureWrapMode.Clamp,
                    useMipMap = false,
                    antiAliasing = 1,
                    hideFlags = HideFlags.HideAndDontSave,
                };
                picture.Create();
            }
            commands.Clear();
            for (int eye = 0; eye < eyes; eye++)
            {
                gpuProjections[eye] = GL.GetGPUProjectionMatrix(eyeProjections[eye], true);
            }
            // Where the Gaussians fall is worked out for both eyes first, before turning
            // to the picture, so that drawing it is not broken off in the middle.
            bool ahead = cloud.WorksAhead && cloud.Visible;
            if (ahead) cloud.Project(commands, eyeViews, gpuProjections, eyes, width, height);
            commands.SetRenderTarget(picture);
            commands.ClearRenderTarget(false, true, Color.clear);
            for (int eye = 0; eye < eyes; eye++)
            {
                commands.SetViewport(new Rect(eye * width, 0, width, height));
                if (ahead) cloud.DrawProjected(commands, eye, width, height);
                else cloud.Draw(commands, eyeViews[eye], gpuProjections[eye], width, height);
            }
            RenderTexture before = RenderTexture.active;
            Graphics.ExecuteCommandBuffer(commands);
            RenderTexture.active = before;
            block.SetTexture(PictureId, picture);
            block.SetFloat(EyesId, eyes);
        }

        /// <summary>
        /// Draw the cloud as the camera is about to see it, at `percent` of the size of its
        /// own picture. For Camera.onPreRender: by then the eyes are where this frame will
        /// show them, which they are not yet in Update.
        /// </summary>
        public void Render(SplatCloud cloud, Camera camera, int percent)
        {
            int eyes = camera.stereoEnabled ? 2 : 1;
            if (eyes == 2)
            {
                views[0] = camera.GetStereoViewMatrix(Camera.StereoscopicEye.Left);
                views[1] = camera.GetStereoViewMatrix(Camera.StereoscopicEye.Right);
                projections[0] = camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Left);
                projections[1] = camera.GetStereoProjectionMatrix(Camera.StereoscopicEye.Right);
            }
            else
            {
                views[0] = camera.worldToCameraMatrix;
                projections[0] = camera.projectionMatrix;
            }
            Render(cloud, views, projections, eyes,
                Mathf.Max(16, Mathf.RoundToInt(camera.pixelWidth * percent / 100f)),
                Mathf.Max(16, Mathf.RoundToInt(camera.pixelHeight * percent / 100f)));
        }

        /// <summary>
        /// Have the camera lay the picture over its own this frame. Call before the camera
        /// renders (Update); the picture itself only has to be there when it does.
        /// </summary>
        public void Show(Camera camera, int layer)
        {
            var parameters = new RenderParams(composite)
            {
                camera = camera,
                matProps = block,
                layer = layer,
                worldBounds = new Bounds(Vector3.zero, Vector3.one * 10000f),
                shadowCastingMode = ShadowCastingMode.Off,
                receiveShadows = false,
            };
            Graphics.RenderPrimitives(parameters, MeshTopology.Triangles, 3, 1);
        }

        /// <summary>Lay the picture over whatever the command buffer is rendering to.</summary>
        public void Composite(CommandBuffer into)
        {
            into.DrawProcedural(Matrix4x4.identity, composite, 0, MeshTopology.Triangles, 3, 1, block);
        }

        void Release()
        {
            if (picture == null) return;
            picture.Release();
            UnityEngine.Object.DestroyImmediate(picture);
            picture = null;
        }

        public void Dispose()
        {
            Release();
            commands.Release();
            if (composite != null) UnityEngine.Object.DestroyImmediate(composite);
        }
    }
}
