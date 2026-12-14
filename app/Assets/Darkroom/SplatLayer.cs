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
    ///
    /// A scene can be more than the headset draws in a frame at any size: a lobby of
    /// 1,126,279 Gaussians took 68 ms of GPU time at half size. Then the picture is drawn
    /// a part of the back-to-front order at a time, `PerFrame` Gaussians a frame, onto a
    /// second texture, for the eyes as they were when it was begun; the one finished
    /// before it stays on screen meanwhile, and every frame it is put where the head has
    /// turned to since (SplatComposite.shader). So the frame rate is the display's, and
    /// what falls behind is how often the scene itself is drawn anew. A scene that fits
    /// in a frame is finished in the frame it is begun, and nothing is different for it.
    /// </summary>
    public sealed class SplatLayer : IDisposable
    {
        static readonly int PictureId = Shader.PropertyToID("_SplatPicture");
        static readonly int EyesId = Shader.PropertyToID("_SplatEyes");
        static readonly int TurnedId = Shader.PropertyToID("_SplatTurned");
        static readonly int TurnId = Shader.PropertyToID("_SplatTurn");
        static readonly int LensNowId = Shader.PropertyToID("_SplatLensNow");
        static readonly int LensThenId = Shader.PropertyToID("_SplatLensThen");

        /// <summary>A picture, and the eyes it was drawn for.</summary>
        sealed class Picture
        {
            public RenderTexture texture;
            public readonly Matrix4x4[] views = new Matrix4x4[2], lenses = new Matrix4x4[2];
            public int eyes, width, height; // the size is one eye's share
        }

        readonly Material composite;
        readonly CommandBuffer commands = new CommandBuffer { name = "Darkroom Gaussians" };
        readonly MaterialPropertyBlock block = new MaterialPropertyBlock();
        readonly Matrix4x4[] views = new Matrix4x4[2], projections = new Matrix4x4[2];
        readonly Matrix4x4[] gpuProjections = new Matrix4x4[2];
        readonly Matrix4x4[] turn = { Matrix4x4.identity, Matrix4x4.identity };
        readonly Vector4[] lensNow = new Vector4[2], lensThen = new Vector4[2];
        Picture shown = new Picture(), inHand = new Picture();
        bool hasShown, drawing, exact;
        int next, span, epoch, shownEpoch = -1, framesSoFar;

        /// <summary>One eye's share of the picture, in pixels.</summary>
        public int Width { get; private set; }

        public int Height { get; private set; }

        /// <summary>The most Gaussians drawn in a frame. A scene with more in view has its
        /// picture drawn over several frames.</summary>
        public int PerFrame = int.MaxValue;

        /// <summary>How much more than the eyes see a picture that takes several frames
        /// shows, each way, so that there is something at the edge the head turns to
        /// before the next one is ready.</summary>
        public float Guard = 1.1f;

        /// <summary>How many frames the picture on screen took to draw.</summary>
        public int Frames { get; private set; } = 1;

        public SplatLayer(Shader compositeShader)
        {
            composite = new Material(compositeShader) { hideFlags = HideFlags.HideAndDontSave };
        }

        /// <summary>
        /// Draw the cloud as each of the given eyes sees it, `width` by `height` pixels an
        /// eye: all of it, or the next part of the picture in hand. The projections are
        /// Unity's own, as a camera gives them. Call once a frame.
        /// </summary>
        public void Render(SplatCloud cloud, Matrix4x4[] eyeViews, Matrix4x4[] eyeProjections, int eyes,
            int width, int height)
        {
            Width = width;
            Height = height;
            exact = false;
            if (drawing && (cloud.Epoch != epoch || inHand.eyes != eyes))
            {
                drawing = false; // what it was a picture of is gone
                cloud.Release();
            }
            if (hasShown && shownEpoch != cloud.Epoch) hasShown = false;
            if (!drawing)
            {
                cloud.Release(); // the newest order there is
                if (!cloud.Visible)
                {
                    Tell(eyeViews, eyeProjections, eyes);
                    return;
                }
                cloud.Hold();
                epoch = cloud.Epoch;
                span = cloud.Span;
                next = 0;
                framesSoFar = 0;
                drawing = true;
                float guard = PerFrame < span ? Mathf.Max(1f, Guard) : 1f;
                Fit(inHand, eyes, Mathf.RoundToInt(width * guard), Mathf.RoundToInt(height * guard));
                for (int eye = 0; eye < eyes; eye++)
                {
                    inHand.views[eye] = eyeViews[eye];
                    // Wider by the guard each way: the same lens, seen from further out.
                    Matrix4x4 lens = eyeProjections[eye];
                    lens.m00 /= guard;
                    lens.m11 /= guard;
                    inHand.lenses[eye] = lens;
                }
            }

            int many = Mathf.Min(PerFrame, span - next);
            commands.Clear();
            for (int eye = 0; eye < eyes; eye++)
            {
                gpuProjections[eye] = GL.GetGPUProjectionMatrix(inHand.lenses[eye], true);
            }
            // Where the Gaussians fall is worked out for both eyes first, before turning
            // to the picture, so that drawing it is not broken off in the middle.
            bool ahead = cloud.WorksAhead;
            if (ahead)
            {
                cloud.Project(commands, inHand.views, gpuProjections, eyes, inHand.width, inHand.height, next, many);
            }
            commands.SetRenderTarget(inHand.texture,
                next == 0 ? RenderBufferLoadAction.DontCare : RenderBufferLoadAction.Load, RenderBufferStoreAction.Store);
            if (next == 0) commands.ClearRenderTarget(false, true, Color.clear);
            for (int eye = 0; eye < eyes; eye++)
            {
                commands.SetViewport(new Rect(eye * inHand.width, 0, inHand.width, inHand.height));
                if (ahead) cloud.DrawProjected(commands, eye, next, many);
                else cloud.Draw(commands, inHand.views[eye], gpuProjections[eye], inHand.width, inHand.height, next, many);
            }
            RenderTexture before = RenderTexture.active;
            Graphics.ExecuteCommandBuffer(commands);
            RenderTexture.active = before;

            next += many;
            framesSoFar++;
            if (next >= span)
            {
                (shown, inHand) = (inHand, shown);
                hasShown = true;
                shownEpoch = epoch;
                Frames = framesSoFar;
                // Begun and finished in this frame, for these very eyes: it goes on the
                // screen as it is, pixel for pixel.
                exact = framesSoFar == 1 && shown.width == width && shown.height == height;
                drawing = false;
                cloud.Release();
            }
            Tell(eyeViews, eyeProjections, eyes);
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
        /// Say, for the triangle that lays the picture over the screen, which picture it
        /// is and how the eyes it was drawn for stand to the eyes now.
        /// </summary>
        void Tell(Matrix4x4[] eyeViews, Matrix4x4[] eyeProjections, int eyes)
        {
            Shader.SetGlobalTexture(PictureId, hasShown ? shown.texture : Texture2D.blackTexture);
            Shader.SetGlobalFloat(EyesId, hasShown ? shown.eyes : 1);
            Shader.SetGlobalFloat(TurnedId, hasShown && !exact ? 1f : 0f);
            if (!hasShown || exact) return;
            for (int eye = 0; eye < 2; eye++)
            {
                int now = Mathf.Min(eye, eyes - 1), then = Mathf.Min(eye, shown.eyes - 1);
                // A direction in today's eye, taken to the world and into the eye of then.
                turn[eye] = Turning(shown.views[then]) * Turning(eyeViews[now]).transpose;
                // Across the picture from -1 to 1, a point is at lens.m00 * x - lens.m02 for
                // a direction (x, y, -1): the one way to get the direction, the other back.
                Matrix4x4 lens = eyeProjections[now];
                lensNow[eye] = new Vector4(1f / lens.m00, 1f / lens.m11, lens.m02 / lens.m00, lens.m12 / lens.m11);
                lens = shown.lenses[then];
                lensThen[eye] = new Vector4(lens.m00, lens.m11, lens.m02, lens.m12);
            }
            Shader.SetGlobalMatrixArray(TurnId, turn);
            Shader.SetGlobalVectorArray(LensNowId, lensNow);
            Shader.SetGlobalVectorArray(LensThenId, lensThen);
        }

        /// <summary>The turning in a view matrix, without where the eye is.</summary>
        static Matrix4x4 Turning(Matrix4x4 view)
        {
            view.m03 = view.m13 = view.m23 = 0f;
            view.m30 = view.m31 = view.m32 = 0f;
            view.m33 = 1f;
            return view;
        }

        void Fit(Picture picture, int eyes, int width, int height)
        {
            picture.eyes = eyes;
            picture.width = width;
            picture.height = height;
            if (picture.texture != null && picture.texture.width == width * eyes && picture.texture.height == height) return;
            Release(picture);
            picture.texture = new RenderTexture(width * eyes, height, 0, RenderTextureFormat.ARGB32)
            {
                name = "Darkroom Gaussians",
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                useMipMap = false,
                antiAliasing = 1,
                hideFlags = HideFlags.HideAndDontSave,
            };
            picture.texture.Create();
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

        static void Release(Picture picture)
        {
            if (picture.texture == null) return;
            picture.texture.Release();
            UnityEngine.Object.DestroyImmediate(picture.texture);
            picture.texture = null;
        }

        public void Dispose()
        {
            Release(shown);
            Release(inHand);
            commands.Release();
            if (composite != null) UnityEngine.Object.DestroyImmediate(composite);
        }
    }
}
