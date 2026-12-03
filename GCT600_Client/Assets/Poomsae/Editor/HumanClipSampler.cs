using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

// Reads a Humanoid clip's muscle and body curves directly and poses a character with HumanPoseHandler.
// Unlike evaluating a PlayableGraph in the Editor, this writes the bone transforms immediately, so positions
// can be read back in the same call (pose analysis, card rendering).
public sealed class HumanClipSampler : System.IDisposable
{
    private readonly AnimationCurve[] muscles = new AnimationCurve[HumanTrait.MuscleCount];
    private readonly AnimationCurve[] rootT = new AnimationCurve[3];
    private readonly AnimationCurve[] rootQ = new AnimationCurve[4];
    private readonly HumanPoseHandler handler;
    private HumanPose pose;
    public readonly Animator animator;

    public HumanClipSampler(AnimationClip clip, Animator target)
    {
        animator = target;
        var byName = new Dictionary<string, AnimationCurve>();
        foreach (var b in AnimationUtility.GetCurveBindings(clip))
            if (b.type == typeof(Animator)) byName[b.propertyName] = AnimationUtility.GetEditorCurve(clip, b);
        for (int i = 0; i < HumanTrait.MuscleCount; i++)
            byName.TryGetValue(CurveName(HumanTrait.MuscleName[i]), out muscles[i]);
        for (int i = 0; i < 3; i++) byName.TryGetValue("RootT." + "xyz"[i], out rootT[i]);
        for (int i = 0; i < 4; i++) byName.TryGetValue("RootQ." + "xyzw"[i], out rootQ[i]);
        handler = new HumanPoseHandler(target.avatar, target.transform);
        pose.muscles = new float[HumanTrait.MuscleCount];
    }

    // Clip curves name finger muscles "LeftHand.Index.1 Stretched"; HumanTrait calls it "Left Index 1 Stretched".
    private static string CurveName(string muscle)
    {
        foreach (string side in new[] { "Left", "Right" })
            foreach (string f in new[] { "Thumb", "Index", "Middle", "Ring", "Little" })
            {
                string prefix = $"{side} {f} ";
                if (muscle.StartsWith(prefix)) return $"{side}Hand.{f}.{muscle.Substring(prefix.Length)}";
            }
        return muscle;
    }

    private static float Eval(AnimationCurve c, float t, float fallback) => c != null ? c.Evaluate(t) : fallback;

    /// <summary>Pose the character at clip time t. With keepRoot, the body is placed relative to the
    /// character's root as the clip says (including the clip's travel and turns).</summary>
    public void Sample(float t)
    {
        for (int i = 0; i < muscles.Length; i++) pose.muscles[i] = Eval(muscles[i], t, 0f);
        pose.bodyPosition = new Vector3(Eval(rootT[0], t, 0f), Eval(rootT[1], t, 1f), Eval(rootT[2], t, 0f));
        var q = new Quaternion(Eval(rootQ[0], t, 0f), Eval(rootQ[1], t, 0f), Eval(rootQ[2], t, 0f), Eval(rootQ[3], t, 1f));
        pose.bodyRotation = q.normalized;
        handler.SetHumanPose(ref pose);
    }

    public HumanPose Pose => pose;

    public void Dispose() => handler.Dispose();
}
