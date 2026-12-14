// Draws Gaussians straight from the 16 bytes each that the training server streams
// (Spark's PackedSplats layout, see pack_frame in server/live_server.py): one camera-facing
// quad per Gaussian, back to front, in the order the CPU sort gives.
//
// Where a Gaussian falls on an eye's picture (its centre, the two axes of its quad, its
// colour and its opacity after blur) is worked out once a frame for each eye by a compute
// shader, Resources/SplatProject.compute. Here a corner of the quad is put in its place,
// and each pixel given the Gaussian's falloff, cut off at sqrt(5) standard deviations.
//
// It is drawn once for each eye onto a picture of the Gaussians alone (SplatLayer.cs).
//
// Two things save work without changing a pixel: a quad is four vertices drawn with six
// indices, not six vertices; and Gaussians out of view never get here, because the sort
// leaves them out (scripts/app_check.py draws a frame with and without that and
// compares). Shrinking a faint Gaussian's quad to the part of it that is kept was tried
// too: it changed 96 pixels in a million by one level, from rounding, so it was left out.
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

            // Eight words for each place in the order and eye: see SplatProject.compute.
            StructuredBuffer<uint> _Projected;
            int _Eye;

            static const float MaxStdDev = 2.2360679;
            static const float MinAlpha = 0.5 / 255.0;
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

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                o.pos = float4(0, 0, 2, 1); // outside the clip volume: nothing is drawn

                uint at = (v.instanceID * 2 + _Eye) * 8;
                float alpha = asfloat(_Projected[at]);
                if (alpha < 0.0) return o;

                float2 corner = Corners[v.vertexID];
                float2 middle = float2(asfloat(_Projected[at + 2]), asfloat(_Projected[at + 3]));
                float2 first = float2(asfloat(_Projected[at + 4]), asfloat(_Projected[at + 5]));
                float2 second = float2(asfloat(_Projected[at + 6]), asfloat(_Projected[at + 7]));
                o.pos = float4(middle + corner.x * first + corner.y * second, 0.5, 1.0);
                o.uv = corner * MaxStdDev;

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
                float z2 = dot(i.uv, i.uv);
                if (z2 > MaxStdDev * MaxStdDev) discard;
                float alpha = i.rgba.a * exp(-0.5 * z2);
                if (alpha < MinAlpha) discard;
                return float4(i.rgba.rgb * alpha, alpha);
            }
            ENDCG
        }
    }
}
