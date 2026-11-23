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
    /// Spark's PackedSplats layout) and drawn by the Darkroom/Splats shader.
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
        static readonly int OpacityId = Shader.PropertyToID("_Opacity");

        readonly Material material;
        readonly MaterialPropertyBlock properties = new MaterialPropertyBlock();
        NativeArray<uint> packed;   // four words per Gaussian
        NativeArray<uint> sorted;   // indices, far to near
        NativeArray<float> depths;
        NativeArray<int> buckets;
        NativeReference<int> sortedCount;
        GraphicsBuffer splatBuffer, orderBuffer;
        JobHandle sortHandle;
        bool sorting;
        long started;
        int capacity;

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

        public SplatCloud(Shader shader, int initialCapacity = 320_000)
        {
            material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            buckets = new NativeArray<int>(1 << KeyBits, Allocator.Persistent);
            sortedCount = new NativeReference<int>(Allocator.Persistent);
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
        /// so the order already on the GPU means nothing for it.
        /// </summary>
        public void SetFrame(byte[] rows, int count, bool restart)
        {
            FinishSort(apply: !restart);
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
            if (sorting && (wait || sortHandle.IsCompleted)) FinishSort(apply: true);
            if (sorting || Count == 0) return;
            started = System.Diagnostics.Stopwatch.GetTimestamp();
            sortHandle = new SortJob
            {
                Packed = packed, Count = Count,
                Eye = ToWorld.inverse.MultiplyPoint3x4(eye),
                // forward . (ToWorld x) = (ToWorld^T forward) . x: depth stays in world units.
                Forward = ToWorld.transpose.MultiplyVector(forward),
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
            block.SetFloat(OpacityId, Opacity);
        }

        /// <summary>Draw in every camera this frame (both eyes of a headset).</summary>
        public void Draw(int layer = 0)
        {
            if (Drawn == 0 || Opacity <= 0f) return;
            Bind(properties);
            var parameters = new RenderParams(material)
            {
                matProps = properties,
                layer = layer,
                worldBounds = new Bounds(Vector3.zero, Vector3.one * 10000f),
                shadowCastingMode = ShadowCastingMode.Off,
                receiveShadows = false,
            };
            Graphics.RenderPrimitives(parameters, MeshTopology.Triangles, 6, Drawn);
        }

        /// <summary>Draw into whatever the command buffer is rendering to.</summary>
        public void Draw(CommandBuffer commands)
        {
            if (Drawn == 0 || Opacity <= 0f) return;
            Bind(properties);
            commands.DrawProcedural(Matrix4x4.identity, material, 0, MeshTopology.Triangles, 6,
                Drawn, properties);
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
            if (material != null) UnityEngine.Object.DestroyImmediate(material);
        }

        /// <summary>
        /// Orders the Gaussians far to near along the view direction with a counting sort on
        /// 16-bit depth keys. Leaves out those switched off (zero opacity) and those behind
        /// the viewer, which the shader would throw away anyway.
        /// </summary>
        [BurstCompile]
        struct SortJob : IJob
        {
            [ReadOnly] public NativeArray<uint> Packed;
            public int Count;
            public float3 Eye, Forward;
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
                        var centre = new float3(math.f16tof32(w1 & 0xffff), math.f16tof32(w1 >> 16),
                            math.f16tof32(w2 & 0xffff));
                        depth = math.dot(centre - Eye, Forward);
                        if (depth < Behind) depth = float.NaN;
                        else
                        {
                            nearest = math.min(nearest, depth);
                            farthest = math.max(farthest, depth);
                        }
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
