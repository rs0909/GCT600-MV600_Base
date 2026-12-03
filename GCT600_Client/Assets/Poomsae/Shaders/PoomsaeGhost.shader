// Instructor ghost for first person: a see-through blue body that is almost invisible on the torso and head
// and grows more solid toward the hands and feet, with a rim glow. Each limb can be tinted (match feedback).
// Needs the limb mask that GhostLimbMask writes into UV3: x = limb id (0 torso, 1 left arm, 2 right arm,
// 3 left leg, 4 right leg), y = 0 at the body to 1 at the hand or foot.
// Anything close to the eyes fades out, so the ghost's head never fills the view.
Shader "Poomsae/Ghost"
{
    Properties
    {
        _Color ("Ghost colour", Color) = (0.25, 0.6, 1, 1)
        _TorsoAlpha ("Torso opacity", Range(0, 1)) = 0.05
        _LimbAlpha ("Hand and foot opacity", Range(0, 1)) = 0.6
        _RimPower ("Rim sharpness", Range(0.5, 8)) = 2.5
        _RimAlpha ("Rim glow", Range(0, 1)) = 0.6
        _NearFadeStart ("Fade out closer than (m)", Float) = 0.2
        _NearFadeEnd ("Fully visible beyond (m)", Float) = 0.45
        _Opacity ("Overall opacity", Range(0, 1)) = 1
    }

    SubShader
    {
        Tags { "RenderType" = "Transparent" "Queue" = "Transparent" "RenderPipeline" = "UniversalPipeline" "IgnoreProjector" = "True" }

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

        CBUFFER_START(UnityPerMaterial)
            half4 _Color;
            half _TorsoAlpha, _LimbAlpha, _RimPower, _RimAlpha;
            float _NearFadeStart, _NearFadeEnd;
            half _Opacity;
        CBUFFER_END
        // Per-limb tint (rgb) and its strength (a); set per renderer by InstructorGhost.
        half4 _LimbColors[5];

        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 limb : TEXCOORD3;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };

        struct Varyings
        {
            float4 positionCS : SV_POSITION;
            float3 positionWS : TEXCOORD0;
            float3 normalWS : TEXCOORD1;
            float2 limb : TEXCOORD2;
            UNITY_VERTEX_OUTPUT_STEREO
        };

        Varyings Vert(Attributes v)
        {
            Varyings o;
            UNITY_SETUP_INSTANCE_ID(v);
            UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
            VertexPositionInputs p = GetVertexPositionInputs(v.positionOS.xyz);
            o.positionCS = p.positionCS;
            o.positionWS = p.positionWS;
            o.normalWS = TransformObjectToWorldNormal(v.normalOS);
            o.limb = v.limb;
            return o;
        }
        ENDHLSL

        // Depth first, so the ghost shows only its front surface instead of every layer of the body at once.
        Pass
        {
            Name "GhostDepth"
            Tags { "LightMode" = "SRPDefaultUnlit" }
            ZWrite On
            ColorMask 0
            Cull Back

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragDepth
            #pragma multi_compile_instancing
            half4 FragDepth(Varyings i) : SV_Target { return 0; }
            ENDHLSL
        }

        Pass
        {
            Name "Ghost"
            Tags { "LightMode" = "UniversalForward" }
            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            ZTest LEqual
            Cull Back

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing

            half4 Frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float3 n = normalize(i.normalWS);
                float3 toEye = _WorldSpaceCameraPos - i.positionWS;
                float dist = length(toEye);
                float3 v = toEye / max(dist, 1e-4);
                half rim = pow(1.0h - saturate(abs(dot(n, v))), _RimPower);

                int id = clamp((int)round(i.limb.x), 0, 4);
                half grad = saturate(i.limb.y);
                half body = lerp(_TorsoAlpha, _LimbAlpha, grad);
                half alpha = body * (0.4h + 0.6h * rim) + rim * _RimAlpha * lerp(0.15h, 1.0h, grad);
                alpha *= smoothstep(_NearFadeStart, _NearFadeEnd, dist) * _Opacity;

                half4 tint = _LimbColors[id];
                half3 col = lerp(_Color.rgb, tint.rgb, tint.a);
                col += rim * 0.35h; // glowing edge
                return half4(col, saturate(alpha));
            }
            ENDHLSL
        }
    }
}
