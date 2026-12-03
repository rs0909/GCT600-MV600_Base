using UnityEngine;

// Compares the player's body with the ghost's: ten limb directions, the same set the wall's MediaPipe matcher
// uses, scored 0 (far off) to 1 (on target). Runs in the headset, so feedback needs no network; the shutter
// itself stays with the wall PC, which sees the real body through the webcam.
public static class LimbMatcher
{
    public const int Count = 10;

    // Bone pairs; each direction is "from -> to".
    public static readonly HumanBodyBones[,] Segments =
    {
        { HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm },   // 0 left upper arm
        { HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand },       // 1 left forearm
        { HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm }, // 2 right upper arm
        { HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand },     // 3 right forearm
        { HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg },   // 4 left thigh
        { HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot },       // 5 left shin
        { HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg }, // 6 right thigh
        { HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot },     // 7 right shin
        { HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm },  // 8 shoulder line
        { HumanBodyBones.Hips, HumanBodyBones.Neck },                   // 9 torso
    };

    /// <summary>Which ghost limb (GhostLimbMask id) each segment colours.</summary>
    public static readonly int[] SegmentLimb = { 1, 1, 2, 2, 3, 3, 4, 4, 0, 0 };

    public static bool IsLeg(int segment) => segment >= 4 && segment <= 7;

    public static Vector3 Direction(Animator a, int segment)
    {
        Transform from = a.GetBoneTransform(Segments[segment, 0]), to = a.GetBoneTransform(Segments[segment, 1]);
        if (from == null || to == null) return Vector3.zero;
        return (to.position - from.position).normalized;
    }

    /// <summary>Score one direction against its target: 1 within fullAngle degrees, 0 beyond zeroAngle.</summary>
    public static float Score(Vector3 actual, Vector3 target, float fullAngle = 15f, float zeroAngle = 50f)
    {
        if (actual == Vector3.zero || target == Vector3.zero) return 0f;
        float angle = Vector3.Angle(actual, target);
        return Mathf.Clamp01(1f - (angle - fullAngle) / (zeroAngle - fullAngle));
    }
}
