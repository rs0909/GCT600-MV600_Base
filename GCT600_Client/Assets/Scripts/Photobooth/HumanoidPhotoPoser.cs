using System;
using UnityEngine;

// Freezes a Humanoid model in a photobooth pose: scales it to the person, puts the Hips on the hip
// centre, then turns each limb bone toward its target joint (parent first). Swing only, no twist,
// which is enough for a still photo. Joint names follow MediaPipe (left_shoulder, left_elbow, ...);
// "mid_x" means the midpoint of left_x and right_x.
public static class HumanoidPhotoPoser
{
    private static readonly (HumanBodyBones bone, HumanBodyBones child, string from, string to)[] Limbs =
    {
        (HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, "left_shoulder", "left_elbow"),
        (HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand, "left_elbow", "left_wrist"),
        (HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, "right_shoulder", "right_elbow"),
        (HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand, "right_elbow", "right_wrist"),
        (HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, "left_hip", "left_knee"),
        (HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, "left_knee", "left_ankle"),
        (HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, "right_hip", "right_knee"),
        (HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, "right_knee", "right_ankle"),
        (HumanBodyBones.Neck, HumanBodyBones.Head, "mid_shoulder", "mid_ear"),
    };

    // joint: name -> world position, or null when the person has no such joint.
    // Returns false (and leaves the model as it was) when the hips or shoulders are missing.
    public static bool Apply(Animator animator, Func<string, Vector3?> joint, bool matchBodySize)
    {
        if (animator == null || !animator.isHuman) return false;
        Transform hips = animator.GetBoneTransform(HumanBodyBones.Hips);
        Transform lLeg = animator.GetBoneTransform(HumanBodyBones.LeftUpperLeg);
        Transform rLeg = animator.GetBoneTransform(HumanBodyBones.RightUpperLeg);
        Transform lArm = animator.GetBoneTransform(HumanBodyBones.LeftUpperArm);
        Transform rArm = animator.GetBoneTransform(HumanBodyBones.RightUpperArm);
        Vector3? lHip = joint("left_hip"), rHip = joint("right_hip");
        Vector3? lSh = joint("left_shoulder"), rSh = joint("right_shoulder");
        if (hips == null || lLeg == null || rLeg == null || lArm == null || rArm == null ||
            !lHip.HasValue || !rHip.HasValue || !lSh.HasValue || !rSh.HasValue)
            return false;

        Vector3 hipCenter = (lHip.Value + rHip.Value) * 0.5f;
        Vector3 shoulderCenter = (lSh.Value + rSh.Value) * 0.5f;
        Transform root = animator.transform;

        if (matchBodySize)
        {
            float target = BodyLength(joint, hipCenter, shoulderCenter);
            float model = Vector3.Distance(hips.position, (lArm.position + rArm.position) * 0.5f) +
                          Distance(animator, HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg) +
                          Distance(animator, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot);
            if (target > 0.1f && model > 0.1f) root.localScale *= target / model;
        }

        // Hips: match the hip line (right) and the spine (up) at once.
        Vector3 curRight = rLeg.position - lLeg.position;
        Vector3 curUp = (lArm.position + rArm.position) * 0.5f - hips.position;
        Vector3 tgtRight = rHip.Value - lHip.Value;
        Vector3 tgtUp = shoulderCenter - hipCenter;
        if (curRight.sqrMagnitude > 1e-8f && curUp.sqrMagnitude > 1e-8f &&
            tgtRight.sqrMagnitude > 1e-8f && tgtUp.sqrMagnitude > 1e-8f)
        {
            Quaternion current = Quaternion.LookRotation(Vector3.Cross(curRight, curUp), curUp);
            Quaternion target = Quaternion.LookRotation(Vector3.Cross(tgtRight, tgtUp), tgtUp);
            hips.rotation = target * Quaternion.Inverse(current) * hips.rotation;
        }
        root.position += hipCenter - hips.position;

        foreach (var limb in Limbs)
        {
            Transform bone = animator.GetBoneTransform(limb.bone);
            Transform child = animator.GetBoneTransform(limb.child);
            Vector3? from = Resolve(joint, limb.from), to = Resolve(joint, limb.to);
            if (bone == null || child == null || !from.HasValue || !to.HasValue) continue;
            Vector3 current = child.position - bone.position;
            Vector3 wanted = to.Value - from.Value;
            if (current.sqrMagnitude < 1e-8f || wanted.sqrMagnitude < 1e-8f) continue;
            bone.rotation = Quaternion.FromToRotation(current, wanted) * bone.rotation;
        }
        return true;
    }

    private static Vector3? Resolve(Func<string, Vector3?> joint, string name)
    {
        if (!name.StartsWith("mid_")) return joint(name);
        Vector3? a = joint("left_" + name.Substring(4)), b = joint("right_" + name.Substring(4));
        return a.HasValue && b.HasValue ? (a.Value + b.Value) * 0.5f : (Vector3?)null;
    }

    // Hip-to-shoulder plus the left leg, the same measure as the model side.
    private static float BodyLength(Func<string, Vector3?> joint, Vector3 hipCenter, Vector3 shoulderCenter)
    {
        Vector3? hip = joint("left_hip"), knee = joint("left_knee"), ankle = joint("left_ankle");
        if (!hip.HasValue || !knee.HasValue || !ankle.HasValue) return 0f;
        return Vector3.Distance(hipCenter, shoulderCenter) + Vector3.Distance(hip.Value, knee.Value) +
               Vector3.Distance(knee.Value, ankle.Value);
    }

    private static float Distance(Animator animator, HumanBodyBones a, HumanBodyBones b)
    {
        Transform ta = animator.GetBoneTransform(a), tb = animator.GetBoneTransform(b);
        return ta != null && tb != null ? Vector3.Distance(ta.position, tb.position) : 0f;
    }
}
