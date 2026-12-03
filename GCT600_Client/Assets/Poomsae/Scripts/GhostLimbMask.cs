using System.Collections.Generic;
using UnityEngine;

// Writes the per-vertex limb mask the Poomsae/Ghost shader reads (UV3): which limb a vertex belongs to and
// how far out along it (0 at the body, 1 at the hand or foot), from the mesh's bone weights. Works on any
// Humanoid character, so the ghost can be the boy or the girl.
public static class GhostLimbMask
{
    public const int Torso = 0, LeftArm = 1, RightArm = 2, LeftLeg = 3, RightLeg = 4;

    private static readonly Dictionary<HumanBodyBones, Vector2> Table = new Dictionary<HumanBodyBones, Vector2>
    {
        { HumanBodyBones.LeftShoulder, new Vector2(LeftArm, 0.15f) },
        { HumanBodyBones.LeftUpperArm, new Vector2(LeftArm, 0.45f) },
        { HumanBodyBones.LeftLowerArm, new Vector2(LeftArm, 0.8f) },
        { HumanBodyBones.LeftHand, new Vector2(LeftArm, 1f) },
        { HumanBodyBones.RightShoulder, new Vector2(RightArm, 0.15f) },
        { HumanBodyBones.RightUpperArm, new Vector2(RightArm, 0.45f) },
        { HumanBodyBones.RightLowerArm, new Vector2(RightArm, 0.8f) },
        { HumanBodyBones.RightHand, new Vector2(RightArm, 1f) },
        { HumanBodyBones.LeftUpperLeg, new Vector2(LeftLeg, 0.4f) },
        { HumanBodyBones.LeftLowerLeg, new Vector2(LeftLeg, 0.8f) },
        { HumanBodyBones.LeftFoot, new Vector2(LeftLeg, 1f) },
        { HumanBodyBones.LeftToes, new Vector2(LeftLeg, 1f) },
        { HumanBodyBones.RightUpperLeg, new Vector2(RightLeg, 0.4f) },
        { HumanBodyBones.RightLowerLeg, new Vector2(RightLeg, 0.8f) },
        { HumanBodyBones.RightFoot, new Vector2(RightLeg, 1f) },
        { HumanBodyBones.RightToes, new Vector2(RightLeg, 1f) },
    };

    /// <summary>Give every skinned mesh under the animator its own copy of the mesh with the limb mask.</summary>
    public static void Apply(Animator animator)
    {
        // Humanoid bone of each transform; finger bones count as their hand.
        var human = new Dictionary<Transform, Vector2>();
        for (int b = 0; b < (int)HumanBodyBones.LastBone; b++)
        {
            Transform t = animator.GetBoneTransform((HumanBodyBones)b);
            if (t == null) continue;
            var bone = (HumanBodyBones)b;
            if (bone >= HumanBodyBones.LeftThumbProximal && bone <= HumanBodyBones.LeftLittleDistal) bone = HumanBodyBones.LeftHand;
            if (bone >= HumanBodyBones.RightThumbProximal && bone <= HumanBodyBones.RightLittleDistal) bone = HumanBodyBones.RightHand;
            human[t] = Table.TryGetValue(bone, out Vector2 v) ? v : new Vector2(Torso, 0f);
        }

        foreach (var smr in animator.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            Mesh src = smr.sharedMesh;
            if (src == null) continue;
            Transform[] bones = smr.bones;
            var boneInfo = new Vector2[bones.Length];
            for (int i = 0; i < bones.Length; i++) boneInfo[i] = Lookup(bones[i], human);

            Mesh mesh = Object.Instantiate(src);
            mesh.name = src.name + " (ghost)";
            var perVertex = mesh.GetBonesPerVertex();
            var weights = mesh.GetAllBoneWeights();
            var uv = new List<Vector2>(mesh.vertexCount);
            int w = 0;
            for (int v = 0; v < mesh.vertexCount; v++)
            {
                int count = perVertex.Length > v ? perVertex[v] : 0;
                float grad = 0f, total = 0f;
                var limbWeight = new float[5];
                for (int k = 0; k < count; k++, w++)
                {
                    BoneWeight1 bw = weights[w];
                    if (bw.boneIndex >= boneInfo.Length) continue;
                    Vector2 info = boneInfo[bw.boneIndex];
                    grad += info.y * bw.weight;
                    total += bw.weight;
                    limbWeight[(int)info.x] += bw.weight;
                }
                int limb = Torso;
                float best = 0.3f * Mathf.Max(total, 1e-5f); // stay torso unless a limb clearly owns the vertex
                for (int l = 1; l < 5; l++) if (limbWeight[l] > best) { best = limbWeight[l]; limb = l; }
                uv.Add(new Vector2(limb, total > 0f ? grad / total : 0f));
            }
            mesh.SetUVs(3, uv);
            smr.sharedMesh = mesh;
        }
    }

    // Nearest Humanoid bone at or above t (twist and roll bones belong to their parent limb).
    private static Vector2 Lookup(Transform t, Dictionary<Transform, Vector2> human)
    {
        for (Transform p = t; p != null; p = p.parent)
            if (human.TryGetValue(p, out Vector2 v)) return v;
        return new Vector2(Torso, 0f);
    }
}
