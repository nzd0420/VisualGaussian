// Lays the picture of the Gaussians (SplatLayer.cs) over the eye's picture: one triangle
// that covers the screen. The picture holds the eyes side by side, premultiplied.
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
                float u = (clamp(i.uv.x, edge, 1.0 - edge) + unity_StereoEyeIndex) / _SplatEyes;
                return tex2D(_SplatPicture, float2(u, i.uv.y));
            }
            ENDCG
        }
    }
}
