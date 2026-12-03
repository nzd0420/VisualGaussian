// One flat colour, for the small wire markers left where photos were taken and for the
// line the controller points with. Opaque, so with passthrough on they show against the
// real room; drawn after the Gaussians, which arrive as one flat picture with no depth
// to be hidden behind, so they show against the reconstruction too.
Shader "Darkroom/Marker"
{
    Properties
    {
        _Color ("Colour", Color) = (0.49, 0.95, 0.78, 1)
    }
    SubShader
    {
        Tags { "Queue" = "Transparent+1" "RenderType" = "Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            fixed4 _Color;

            struct appdata
            {
                float4 vertex : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                return fixed4(_Color.rgb, 1);
            }
            ENDCG
        }
    }
}
