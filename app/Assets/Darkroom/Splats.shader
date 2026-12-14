// Draws Gaussians straight from the 16 bytes each that the training server streams
// (Spark's PackedSplats layout, see pack_frame in server/live_server.py): one camera-facing
// quad per Gaussian, back to front, in the order the CPU sort gives.
//
// Projection adapted from Spark 2.4.0, Copyright (c) 2025 WORLD LABS TECHNOLOGIES, INC.
// See THIRD_PARTY_NOTICES.md for the MIT license. The projection matches the WebXR viewer
// with 0.3 px of blur, opacity adjusted to preserve energy, and a sqrt(5) cutoff.
//
// It is drawn once for each eye onto a picture of the Gaussians alone (SplatLayer.cs), so
// the eye and the picture's size are given to it and it uses none of Unity's own.
//
// Two things save work without changing a pixel (scripts/app_check.py draws a frame both
// ways and compares): a quad is four vertices drawn with six indices, not six vertices;
// and Gaussians out of view never get here, because the sort leaves them out. Shrinking a
// faint Gaussian's quad to the part of it that is kept was tried too: it changed 96 pixels
// in a million by one level, from rounding, so it was left out.
//
// There are two passes that draw the same picture. The first works everything out in the
// vertex shader, for each corner of each quad. The second reads what a compute shader
// worked out once for each Gaussian and eye (Resources/SplatProject.compute) and only
// places the corner: that is the one the headset uses.
Shader "Darkroom/Splats"
{
    SubShader
    {
        Tags { "Queue" = "Transparent" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend One OneMinusSrcAlpha // colours are premultiplied

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"

            StructuredBuffer<uint> _Splats; // four words per Gaussian
            StructuredBuffer<uint> _Order;  // Gaussian indices, far to near
            float4x4 _SplatToWorld;         // may mirror: the covariance is carried through it
            float4 _SplatFixed;             // w > 0: centres are a corner (xyz) + w x whole numbers
            float4x4 _SplatView;            // world to this eye, looking along -z
            float4x4 _SplatProjection;      // the eye's projection, as the GPU wants it
            float4 _SplatTarget;            // x, y: the size in pixels of what is drawn into
            float _Opacity;
            int _First;                     // how many of the farthest to leave out (for measuring)

            static const float MaxStdDev = 2.2360679;
            static const float MinAlpha = 0.5 / 255.0;
            static const float BlurAmount = 0.3;
            static const float MaxPixelRadius = 512.0;
            static const float LnScaleMin = -12.0;
            static const float LnScaleStep = 21.0 / 254.0;
            static const float2 Corners[4] = {
                float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, 1)
            };

            struct appdata
            {
                uint vertexID : SV_VertexID;
                uint instanceID : SV_InstanceID;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float4 rgba : COLOR0;
                float2 uv : TEXCOORD0;
            };

            float3x3 rotation(float4 q) // x, y, z, w
            {
                float x = q.x, y = q.y, z = q.z, w = q.w;
                return float3x3(
                    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y));
            }

            // Rotation axis as octahedral u, v (8 bits each), angle as 8 bits of 0..pi.
            float4 decodeQuaternion(uint u, uint v, uint angle)
            {
                float2 f = float2(u, v) / 255.0 * 2.0 - 1.0;
                float3 axis = float3(f, 1.0 - abs(f.x) - abs(f.y));
                float t = max(-axis.z, 0.0);
                axis.x += axis.x >= 0.0 ? -t : t;
                axis.y += axis.y >= 0.0 ? -t : t;
                axis = normalize(axis);
                float halfTheta = angle / 255.0 * 3.14159265359 * 0.5;
                return float4(axis * sin(halfTheta), cos(halfTheta));
            }

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                o.pos = float4(0, 0, 2, 1); // outside the clip volume: nothing is drawn

                uint at = _Order[v.instanceID + _First] * 4;
                uint w0 = _Splats[at], w1 = _Splats[at + 1], w2 = _Splats[at + 2], w3 = _Splats[at + 3];

                float alpha = (w0 >> 24) / 255.0;
                if (alpha < MinAlpha) return o;
                float3 center = _SplatFixed.w > 0.0
                    ? _SplatFixed.xyz + _SplatFixed.w * float3(w1 & 0xffff, w1 >> 16, w2 & 0xffff)
                    : float3(f16tof32(w1 & 0xffff), f16tof32(w1 >> 16), f16tof32(w2 & 0xffff));
                uint3 packedScale = uint3(w3 & 0xff, (w3 >> 8) & 0xff, (w3 >> 16) & 0xff);
                float3 scales = exp(LnScaleMin + (float3(packedScale) - 1.0) * LnScaleStep);
                scales *= packedScale != 0; // 0 marks a flat axis
                float4 q = decodeQuaternion((w2 >> 16) & 0xff, w2 >> 24, w3 >> 24);

                float4x4 toView = mul(_SplatView, _SplatToWorld);
                float3 viewCenter = mul(toView, float4(center, 1)).xyz;
                if (viewCenter.z >= 0.0) return o; // behind the eye (view space looks along -z)
                float4 clipCenter = mul(_SplatProjection, float4(viewCenter, 1));
                float limit = 1.4 * clipCenter.w;
                if (abs(clipCenter.x) > limit || abs(clipCenter.y) > limit) return o;

                // Covariance in view space, then on the screen in pixels.
                float3x3 r = rotation(q);
                float3x3 rs = float3x3(r[0] * scales, r[1] * scales, r[2] * scales);
                float3x3 m = mul((float3x3)toView, rs);
                float3x3 cov = mul(m, transpose(m));
                float2 size = _SplatTarget.xy;
                float2 focal = 0.5 * size * float2(_SplatProjection[0][0], _SplatProjection[1][1]);
                float invZ = 1.0 / viewCenter.z;
                float2 j1 = focal * invZ;
                float2 j2 = -(j1 * viewCenter.xy) * invZ;
                float3 row0 = float3(j1.x, 0, j2.x), row1 = float3(0, j1.y, j2.y);
                float3 c0 = mul(cov, row0), c1 = mul(cov, row1);
                float a = dot(row0, c0), b = dot(row0, c1), d = dot(row1, c1);

                float detBefore = a * d - b * b;
                a += BlurAmount;
                d += BlurAmount;
                float det = a * d - b * b;
                alpha *= sqrt(max(0.0, detBefore / det));
                if (alpha < MinAlpha) return o;

                float mid = 0.5 * (a + d), halfDiff = 0.5 * (a - d);
                float delta = sqrt(halfDiff * halfDiff + b * b);
                float eigen1 = mid + delta;
                float eigen2 = max(0.0, det / eigen1);
                float2 axis1 = halfDiff >= 0.0 ? float2(delta + halfDiff, b) : float2(b, delta - halfDiff);
                float length2 = dot(axis1, axis1);
                axis1 = length2 > 0.0 ? axis1 * rsqrt(length2) : float2(1, 0);
                float2 axis2 = float2(axis1.y, -axis1.x);
                float radius1 = min(MaxPixelRadius, MaxStdDev * sqrt(eigen1));
                float radius2 = min(MaxPixelRadius, MaxStdDev * sqrt(eigen2));

                float2 corner = Corners[v.vertexID];
                float2 pixels = corner.x * axis1 * radius1 + corner.y * axis2 * radius2;
                o.pos = float4(clipCenter.xy + (2.0 / size) * pixels * clipCenter.w, clipCenter.zw);
                o.uv = corner * MaxStdDev;

                float3 rgb = float3(w0 & 0xff, (w0 >> 8) & 0xff, (w0 >> 16) & 0xff) / 255.0;
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    rgb = GammaToLinearSpace(rgb); // trained colours are sRGB values
                #endif
                o.rgba = float4(rgb, alpha * _Opacity);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float z2 = dot(i.uv, i.uv);
                if (z2 > MaxStdDev * MaxStdDev) discard;
                float alpha = i.rgba.a * exp(-0.5 * z2);
                if (alpha < MinAlpha) discard;
                return float4(i.rgba.rgb * alpha, alpha);
            }
            ENDCG
        }

        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend One OneMinusSrcAlpha // colours are premultiplied

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"

            // Eight words for each place in the order and eye: see SplatProject.compute.
            StructuredBuffer<uint> _Projected;
            int _Eye;
            // For measuring what the GPU's time goes on (Headset.Measure): as it is drawn
            // when they are 0, 0, 2.236 and 0.
            int _SplatShape;     // 1: every quad shrunk to a point; 2: every quad thrown away
            int _SplatTriangle;  // 1: one triangle round each Gaussian in place of a quad
            float _SplatCut;     // how many standard deviations out a Gaussian is drawn
            float _SplatPlain;   // 1: every pixel of a quad painted alike (not the picture)

            static const float MaxStdDev = 2.2360679;
            static const float MinAlpha = 0.5 / 255.0;
            static const float2 Corners[4] = {
                float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, 1)
            };
            // The triangle a circle of radius 1 just fits in.
            static const float2 Triangle[3] = {
                float2(0, 2), float2(-1.7320508, -1), float2(1.7320508, -1)
            };

            struct appdata
            {
                uint vertexID : SV_VertexID;
                uint instanceID : SV_InstanceID;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float4 rgba : COLOR0;
                float2 uv : TEXCOORD0;
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                o.pos = float4(0, 0, 2, 1); // outside the clip volume: nothing is drawn
                if (_SplatShape == 2) return o;

                uint at = (v.instanceID * 2 + _Eye) * 8;
                float alpha = asfloat(_Projected[at]);
                if (alpha < 0.0) return o;

                float2 corner = _SplatTriangle != 0 ? Triangle[v.vertexID] : Corners[v.vertexID];
                float2 middle = float2(asfloat(_Projected[at + 2]), asfloat(_Projected[at + 3]));
                float2 first = float2(asfloat(_Projected[at + 4]), asfloat(_Projected[at + 5]));
                float2 second = float2(asfloat(_Projected[at + 6]), asfloat(_Projected[at + 7]));
                // The axes are for 2.236 standard deviations: times 1 as it is drawn.
                float reach = _SplatShape == 1 ? 0.0 : _SplatCut / MaxStdDev;
                o.pos = float4(middle + (corner.x * first + corner.y * second) * reach, 0.5, 1.0);
                o.uv = corner * _SplatCut;

                uint packed = _Projected[at + 1];
                float3 rgb = float3(packed & 0xff, (packed >> 8) & 0xff, (packed >> 16) & 0xff) / 255.0;
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    rgb = GammaToLinearSpace(rgb); // trained colours are sRGB values
                #endif
                o.rgba = float4(rgb, alpha);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                if (_SplatPlain > 0.5) return float4(i.rgba.rgb, 1.0) * (i.rgba.a * 0.3);
                float z2 = dot(i.uv, i.uv);
                if (z2 > _SplatCut * _SplatCut) discard;
                float alpha = i.rgba.a * exp(-0.5 * z2);
                if (alpha < MinAlpha) discard;
                return float4(i.rgba.rgb * alpha, alpha);
            }
            ENDCG
        }
    }
}
