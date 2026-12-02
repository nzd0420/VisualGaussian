// A flat rounded rectangle: the background of a panel, the highlight behind a row, a
// progress bar. Drawn over everything, so a panel reads the same against the real room,
// the black, or the Gaussians. `_Size` is the rectangle's size in metres, which is what
// keeps the corners round whatever its shape.
Shader "Darkroom/Panel"
{
    Properties
    {
        _Color ("Colour", Color) = (0.04, 0.047, 0.067, 0.88)
        _Size ("Size in metres", Vector) = (1, 1, 0, 0)
        _Radius ("Corner radius in metres", Float) = 0.02
    }
    SubShader
    {
        Tags { "Queue" = "Transparent+500" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend One OneMinusSrcAlpha // premultiplied, so the alpha left behind hides the room

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            UNITY_INSTANCING_BUFFER_START(Props)
                UNITY_DEFINE_INSTANCED_PROP(fixed4, _Color)
                UNITY_DEFINE_INSTANCED_PROP(float4, _Size)
                UNITY_DEFINE_INSTANCED_PROP(float, _Radius)
            UNITY_INSTANCING_BUFFER_END(Props)

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_TRANSFER_INSTANCE_ID(v, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(i);
                fixed4 colour = UNITY_ACCESS_INSTANCED_PROP(Props, _Color);
                float2 size = UNITY_ACCESS_INSTANCED_PROP(Props, _Size).xy;
                float radius = min(UNITY_ACCESS_INSTANCED_PROP(Props, _Radius), 0.5 * min(size.x, size.y));
                // Distance to the rounded rectangle's edge, in metres: negative inside.
                float2 p = (i.uv - 0.5) * size;
                float2 d = abs(p) - (0.5 * size - radius);
                float edge = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - radius;
                float alpha = saturate(0.5 - edge / max(fwidth(edge), 1e-6)) * colour.a;
                return fixed4(colour.rgb * alpha, alpha);
            }
            ENDCG
        }
    }
}
