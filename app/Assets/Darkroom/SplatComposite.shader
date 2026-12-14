// Lays the picture of the Gaussians (SplatLayer.cs) over the eye's picture: one triangle
// that covers the screen. The picture holds the eyes side by side, premultiplied.
//
// A picture that took several frames to draw was drawn for the eyes as they were when it
// was begun. It is put where the head has turned to since (_SplatTurned): each point of
// the screen is a direction from the eye now, that direction is turned into the eye of
// then, and the picture is read where it falls there. That is right for a head that has
// turned and not moved: how far things are is not known here, so they do not shift
// against one another until the next picture. Where the eye of then saw nothing, nothing
// is laid.
Shader "Darkroom/SplatComposite"
{
    SubShader
    {
        // With the Gaussians' own place among the transparent things: after the black
        // sheet behind a scene (Backdrop), before the markers and the panels.
        Tags { "Queue" = "Transparent" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend One OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            sampler2D _SplatPicture;
            float4 _SplatPicture_TexelSize;
            float _SplatEyes;
            float _SplatTurned;         // 1: the picture is of other eyes than this frame's
            float4x4 _SplatTurn[2];     // a direction in the eye now, into the eye of then
            float4 _SplatLensNow[2];    // from a place on the picture to a direction: see SplatLayer.Tell
            float4 _SplatLensThen[2];   // and from a direction to a place on the picture of then

            struct appdata
            {
                uint vertexID : SV_VertexID;
                uint instanceID : SV_InstanceID; // named as Unity's stereo macros expect
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                float2 corner = float2(v.vertexID == 1 ? 3.0 : -1.0, v.vertexID == 2 ? 3.0 : -1.0);
                o.pos = float4(corner, 0.5, 1.0);
                o.uv = corner * 0.5 + 0.5;
                // The picture was drawn the way Unity draws into a texture. Where that is
                // upside down and this target is drawn the same way, the two agree pixel
                // for pixel, and the row a texture calls 0 is the top one.
                #if UNITY_UV_STARTS_AT_TOP
                    if (_ProjectionParams.x < 0.0) o.uv.y = 1.0 - o.uv.y;
                #endif
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                // Half a texel in from the edges of this eye's share, so that stretching
                // never mixes in the other eye's.
                float edge = 0.5 * _SplatPicture_TexelSize.x * _SplatEyes;
                float2 uv = i.uv;
                if (_SplatTurned > 0.5)
                {
                    float4 lens = _SplatLensNow[unity_StereoEyeIndex];
                    float3 now = float3((uv * 2.0 - 1.0) * lens.xy + lens.zw, -1.0);
                    float3 then = mul((float3x3)_SplatTurn[unity_StereoEyeIndex], now);
                    if (then.z >= 0.0) return 0; // behind the eye of then
                    lens = _SplatLensThen[unity_StereoEyeIndex];
                    float2 at = (lens.xy * then.xy + lens.zw * then.z) / -then.z;
                    if (abs(at.x) > 1.0 || abs(at.y) > 1.0) return 0; // it saw nothing there
                    uv = at * 0.5 + 0.5;
                }
                float u = (clamp(uv.x, edge, 1.0 - edge) + unity_StereoEyeIndex) / _SplatEyes;
                return tex2D(_SplatPicture, float2(u, uv.y));
            }
            ENDCG
        }
    }
}
