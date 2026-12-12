// Reads the headset's depth map into points. The map is a picture for each eye of how far
// off the room is, as the headset's depth sensor measures it, in the numbers a depth buffer
// holds (0 at the near plane, 1 at the far one, which is at infinity). Each pixel drawn here
// is one texel of it turned into a point in the depth camera's own axes, x right, y up, z
// ahead, in metres, with 1 in the fourth place where the sensor measured something.
//
// A pixel says where its own point is, so it does not matter which way up the picture
// drawn here is read back. What does matter is which way up the depth map is, and that is
// as the package's own occlusion shaders take it: its first row is the bottom of the view.
Shader "Darkroom/DepthRead"
{
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require 2darray
            #include "UnityCG.cginc"

            Texture2DArray _DepthMap;
            float4 _Tangents; // of the view's left, right, lower and upper edges
            float4 _Linear;   // a buffer's number to metres: x / (2 d - 1 + y)
            float _Slice;     // which eye's map

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            v2f vert(appdata_img v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                uint wide, tall, eyes;
                _DepthMap.GetDimensions(wide, tall, eyes);
                float2 size = float2(wide, tall);
                // One texel as it is, not a blend of neighbours: across an edge a blend is
                // a distance at which there is nothing.
                int2 at = int2(clamp(i.uv * size, float2(0, 0), size - 1));
                float d = _DepthMap.Load(int4(at, (int)_Slice, 0)).r;
                float2 uv = (float2(at) + 0.5) / size;
                float z = _Linear.x / (d * 2.0 - 1.0 + _Linear.y);
                float measured = (d > 0.0 && d < 1.0 && z > 0.0) ? 1.0 : 0.0;
                float across = lerp(_Tangents.x, _Tangents.y, uv.x);
                float up = lerp(_Tangents.z, _Tangents.w, uv.y);
                return float4(across * z, up * z, z, measured);
            }
            ENDCG
        }
    }
}
