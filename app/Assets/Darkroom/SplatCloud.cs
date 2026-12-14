using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Darkroom
{
    /// <summary>
    /// The Gaussians of one scene, held as the training server sends them (16 bytes each,
    /// Spark's PackedSplats layout) and drawn by the Darkroom/Splats shader, an eye at a
    /// time (SplatLayer.cs puts the eyes on one picture and that picture on the screen).
    ///
    /// A new frame overwrites the same buffers in place. Gaussians blend back to front, so
    /// their order is worked out again whenever the previous sort has finished: a Burst job
    /// on a worker thread, a frame or two behind the head.
    /// </summary>
    public sealed class SplatCloud : IDisposable
    {
        const int BytesPerSplat = 16;
        const int KeyBits = 16;

        static readonly int SplatsId = Shader.PropertyToID("_Splats");
        static readonly int OrderId = Shader.PropertyToID("_Order");
        static readonly int ToWorldId = Shader.PropertyToID("_SplatToWorld");
        static readonly int FixedId = Shader.PropertyToID("_SplatFixed");
        static readonly int OpacityId = Shader.PropertyToID("_Opacity");
        static readonly int FirstId = Shader.PropertyToID("_First");
        static readonly int ViewId = Shader.PropertyToID("_SplatView");
        static readonly int ProjectionId = Shader.PropertyToID("_SplatProjection");
        static readonly int TargetId = Shader.PropertyToID("_SplatTarget");

        readonly Material material;
        readonly MaterialPropertyBlock properties = new MaterialPropertyBlock();
        NativeArray<uint> packed;   // four words per Gaussian
        NativeArray<uint> sorted;   // indices, far to near
        NativeArray<float> depths;
        NativeArray<int> buckets;
        NativeReference<int> sortedCount;
        GraphicsBuffer splatBuffer, orderBuffer;
        readonly GraphicsBuffer quadIndices; // two triangles over a quad's four corners
        JobHandle sortHandle;
        bool sorting;
        long started;
        int capacity;
        Vector4 centres; // how the frame held writes its centres: see SetFrame

        /// <summary>Gaussians held (some may be switched off, with zero opacity).</summary>
        public int Count { get; private set; }

        /// <summary>Gaussians in the order now on the GPU: what a draw call draws.</summary>
        public int Drawn { get; private set; }

        /// <summary>From starting the last finished sort to its order reaching the GPU, in
        /// milliseconds. It is picked up once a frame, so this comes in whole frames.</summary>
        public float SortMs { get; private set; }

        /// <summary>How long the last frame took to copy in and send to the GPU.</summary>
        public float UploadMs { get; private set; }

        /// <summary>A sort is running. Taking a frame now would have to wait for it.</summary>
        public bool Sorting => sorting && !sortHandle.IsCompleted;

        /// <summary>From the scene's own coordinates to Unity's world. May mirror.</summary>
        public Matrix4x4 ToWorld = Matrix4x4.identity;

        /// <summary>1 draws the scene as trained; lower fades it out.</summary>
        public float Opacity = 1f;

        /// <summary>Leave out the Gaussians no more opaque than this, in 255ths (0: none but
        /// those switched off). For a view with more to paint than the headset has time
        /// for (Headset.cs): the faintest are what the picture misses least.</summary>
        public byte Floor;

        /// <summary>Leave out this fraction of the Gaussians, the farthest first. Only for
        /// measuring what they cost: the picture is wrong with anything but 0.</summary>
        public float SkipFraction;

        public SplatCloud(Shader shader, int initialCapacity = 320_000)
        {
            material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            buckets = new NativeArray<int>(1 << KeyBits, Allocator.Persistent);
            sortedCount = new NativeReference<int>(Allocator.Persistent);
            quadIndices = new GraphicsBuffer(GraphicsBuffer.Target.Index, 6, sizeof(ushort));
            quadIndices.SetData(new ushort[] { 0, 1, 2, 0, 2, 3 });
            Allocate(initialCapacity);
        }

        void Allocate(int wanted)
        {
            var oldPacked = packed;
            int kept = packed.IsCreated ? Count : 0;
            capacity = wanted;
            packed = new NativeArray<uint>(capacity * 4, Allocator.Persistent);
            if (kept > 0) NativeArray<uint>.Copy(oldPacked, packed, kept * 4);
            if (oldPacked.IsCreated) oldPacked.Dispose();
            if (sorted.IsCreated) sorted.Dispose();
            if (depths.IsCreated) depths.Dispose();
            sorted = new NativeArray<uint>(capacity, Allocator.Persistent);
            depths = new NativeArray<float>(capacity, Allocator.Persistent);
            splatBuffer?.Dispose();
            orderBuffer?.Dispose();
            splatBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity * 4, 4);
            orderBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, 4);
            if (kept > 0) splatBuffer.SetData(packed, 0, 0, kept * 4);
            Drawn = 0; // the order on the GPU went with the old buffer
        }

        /// <summary>
        /// Replace the Gaussians with a frame: `count` rows of 16 bytes at the start of
        /// `rows`. `restart` says the frame does not continue the previous one (a new run),
        /// so the order already on the GPU means nothing for it. `fixedPoint` says how the
        /// centres are written: all zero, as three 16-bit floats; else as three unsigned
        /// 16-bit whole numbers, the centre being its xyz + its w times them.
        /// </summary>
        public void SetFrame(byte[] rows, int count, bool restart, Vector4 fixedPoint = default)
        {
            FinishSort(apply: !restart);
            centres = fixedPoint;
            long began = System.Diagnostics.Stopwatch.GetTimestamp();
            if (count > capacity) Allocate(Mathf.NextPowerOfTwo(count));
            NativeArray<byte>.Copy(rows, packed.Reinterpret<byte>(4), count * BytesPerSplat);
            splatBuffer.SetData(packed, 0, 0, count * 4);
            if (restart || count < Count) Drawn = 0;
            Count = count;
            UploadMs = (System.Diagnostics.Stopwatch.GetTimestamp() - began) * 1000f
                / System.Diagnostics.Stopwatch.Frequency;
        }

        /// <summary>Put a finished sort on the GPU. Never waits.</summary>
        public void Apply()
        {
            if (sorting && sortHandle.IsCompleted) FinishSort(apply: true);
        }

        /// <summary>Forget the scene: nothing is drawn until the next frame.</summary>
        public void Clear()
        {
            FinishSort(apply: false);
            Count = Drawn = 0;
        }

        /// <summary>
        /// Call once a frame with the viewer's eye (for two eyes, a point between them).
        /// Puts a finished sort on the GPU and starts the next one. `wait` finishes that
        /// one too before returning, for a still picture.
        /// </summary>
        public void Sort(Vector3 eye, Vector3 forward, bool wait = false)
        {
            Sort(eye, Quaternion.LookRotation(forward), Vector4.zero, wait);
        }

        /// <summary>
        /// The same, also leaving out the Gaussians that cannot be seen: `rotation` is the
        /// viewer's, and `tangents` the edges of what they see as tangents of the angles
        /// from straight ahead (left, right, down, up; left and down negative), for both
        /// eyes together. All zero means not known: nothing is left out for being off to
        /// the side. The edges are widened here, since the order is used a frame or two
        /// after the head pose it was worked out for.
        /// </summary>
        public void Sort(Vector3 eye, Quaternion rotation, Vector4 tangents, bool wait = false)
        {
            if (sorting && (wait || sortHandle.IsCompleted)) FinishSort(apply: true);
            if (sorting || Count == 0) return;
            started = System.Diagnostics.Stopwatch.GetTimestamp();
            Matrix4x4 across = ToWorld.transpose;
            sortHandle = new SortJob
            {
                Packed = packed, Count = Count, Fixed = centres, Floor = Floor,
                Eye = ToWorld.inverse.MultiplyPoint3x4(eye),
                // forward . (ToWorld x) = (ToWorld^T forward) . x: depth stays in world units.
                Forward = across.MultiplyVector(rotation * Vector3.forward),
                Right = across.MultiplyVector(rotation * Vector3.right),
                Up = across.MultiplyVector(rotation * Vector3.up),
                Edges = tangents * 1.25f,
                Cull = tangents != Vector4.zero,
                // A Gaussian reaches three of its standard deviations; 5 cm more covers the
                // distance between the eyes and the point between them.
                WorldPerUnit = Mathf.Pow(Mathf.Abs(ToWorld.determinant), 1f / 3f),
                Depths = depths, Buckets = buckets, Sorted = sorted, SortedCount = sortedCount,
            }.Schedule();
            JobHandle.ScheduleBatchedJobs(); // start now, not when the frame's jobs are flushed
            sorting = true;
            if (wait) FinishSort(apply: true);
        }

        void FinishSort(bool apply)
        {
            if (!sorting) return;
            sortHandle.Complete();
            sorting = false;
            SortMs = (System.Diagnostics.Stopwatch.GetTimestamp() - started) * 1000f
                / System.Diagnostics.Stopwatch.Frequency;
            if (!apply) return;
            Drawn = sortedCount.Value;
            if (Drawn > 0) orderBuffer.SetData(sorted, 0, 0, Drawn);
        }

        void Bind(MaterialPropertyBlock block)
        {
            block.SetBuffer(SplatsId, splatBuffer);
            block.SetBuffer(OrderId, orderBuffer);
            block.SetMatrix(ToWorldId, ToWorld);
            block.SetVector(FixedId, centres);
            block.SetFloat(OpacityId, Opacity);
            block.SetInt(FirstId, Skipped);
        }

        int Skipped => Mathf.Clamp(Mathf.RoundToInt(Drawn * SkipFraction), 0, Mathf.Max(0, Drawn - 1));

        /// <summary>There is something to draw.</summary>
        public bool Visible => Drawn > 0 && Opacity > 0f;

        /// <summary>
        /// Draw into whatever the command buffer is rendering to, `width` by `height`
        /// pixels of it (its viewport), as one eye sees it: `view` takes the world to the
        /// eye, which looks along -z, and `projection` is the eye's as the GPU wants it
        /// (GL.GetGPUProjectionMatrix).
        /// </summary>
        public void Draw(CommandBuffer commands, Matrix4x4 view, Matrix4x4 projection, int width, int height)
        {
            if (!Visible) return;
            Bind(properties);
            commands.SetGlobalMatrix(ViewId, view);
            commands.SetGlobalMatrix(ProjectionId, projection);
            commands.SetGlobalVector(TargetId, new Vector4(width, height, 0f, 0f));
            commands.DrawProcedural(quadIndices, Matrix4x4.identity, material, 0,
                MeshTopology.Triangles, 6, Drawn - Skipped, properties);
        }

        public void Dispose()
        {
            FinishSort(apply: false);
            if (packed.IsCreated) packed.Dispose();
            if (sorted.IsCreated) sorted.Dispose();
            if (depths.IsCreated) depths.Dispose();
            if (buckets.IsCreated) buckets.Dispose();
            if (sortedCount.IsCreated) sortedCount.Dispose();
            splatBuffer?.Dispose();
            orderBuffer?.Dispose();
            quadIndices?.Dispose();
            if (material != null) UnityEngine.Object.DestroyImmediate(material);
        }

        /// <summary>
        /// Orders the Gaussians far to near along the view direction with a counting sort on
        /// 16-bit depth keys. Leaves out those switched off (zero opacity), those behind the
        /// viewer, and those wholly outside what the viewer sees: none of them would put a
        /// pixel on the screen, and every one left out is vertices the GPU does not run.
        /// With a `Floor`, those no more opaque than it are left out as well.
        /// </summary>
        [BurstCompile]
        struct SortJob : IJob
        {
            [ReadOnly] public NativeArray<uint> Packed;
            public int Count;
            public uint Floor;   // opacity, in 255ths, that is not drawn
            public float4 Fixed; // a corner and a step if the centres are whole numbers
            public float3 Eye, Forward, Right, Up;
            public float4 Edges; // tangents: left, right, down, up
            public bool Cull;
            public float WorldPerUnit;
            public NativeArray<float> Depths;
            public NativeArray<int> Buckets;
            public NativeArray<uint> Sorted;
            public NativeReference<int> SortedCount;

            public void Execute()
            {
                const float Behind = -0.05f; // a head turns less than this far between sorts
                float nearest = float.MaxValue, farthest = float.MinValue;
                for (int i = 0; i < Count; i++)
                {
                    uint w0 = Packed[i * 4], w1 = Packed[i * 4 + 1], w2 = Packed[i * 4 + 2];
                    float depth = float.NaN;
                    if (w0 >> 24 != 0)
                    {
                        float3 centre = Fixed.w > 0f
                            ? Fixed.xyz + Fixed.w * new float3(w1 & 0xffff, w1 >> 16, w2 & 0xffff)
                            : new float3(math.f16tof32(w1 & 0xffff), math.f16tof32(w1 >> 16),
                                math.f16tof32(w2 & 0xffff));
                        float3 from = centre - Eye;
                        depth = math.dot(from, Forward);
                        // The range of depths that the keys are spread over is taken from
                        // every Gaussian in front, seen or not: then leaving some out moves
                        // no other from one key to the next, and the order of those that
                        // are drawn is exactly what it would be with none left out.
                        if (depth >= Behind)
                        {
                            nearest = math.min(nearest, depth);
                            farthest = math.max(farthest, depth);
                        }
                        if (depth >= Behind && Cull)
                        {
                            // Its widest standard deviation, from the three packed log-scales.
                            uint w3 = Packed[i * 4 + 3];
                            uint widest = math.max(w3 & 0xff, math.max((w3 >> 8) & 0xff, (w3 >> 16) & 0xff));
                            float reach = 3f * WorldPerUnit * math.exp(-12f + (widest - 1f) * (21f / 254f)) + 0.05f;
                            float x = math.dot(from, Right), y = math.dot(from, Up), ahead = math.max(depth, 0f);
                            if (x - reach > ahead * Edges.y || x + reach < ahead * Edges.x
                                || y - reach > ahead * Edges.w || y + reach < ahead * Edges.z)
                            {
                                depth = float.NaN;
                            }
                        }
                        if (depth < Behind || w0 >> 24 <= Floor) depth = float.NaN;
                    }
                    Depths[i] = depth;
                }
                for (int k = 0; k < Buckets.Length; k++) Buckets[k] = 0;
                float toKey = farthest > nearest ? (Buckets.Length - 1) / (farthest - nearest) : 0f;
                int kept = 0;
                for (int i = 0; i < Count; i++)
                {
                    float depth = Depths[i];
                    if (math.isnan(depth)) continue;
                    Buckets[(int)((farthest - depth) * toKey)]++;
                    kept++;
                }
                int offset = 0;
                for (int k = 0; k < Buckets.Length; k++)
                {
                    int size = Buckets[k];
                    Buckets[k] = offset;
                    offset += size;
                }
                for (int i = 0; i < Count; i++)
                {
                    float depth = Depths[i];
                    if (math.isnan(depth)) continue;
                    Sorted[Buckets[(int)((farthest - depth) * toKey)]++] = (uint)i;
                }
                SortedCount.Value = kept;
            }
        }
    }
}
