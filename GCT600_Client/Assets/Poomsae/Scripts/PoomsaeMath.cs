using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

public static class PoomsaeMath
{
    /// <summary>Pose a Humanoid character at clip time t, once (no Update needed; works in the Editor).
    /// The root transform is left where it is; the clip's body motion moves the Hips under it.</summary>
    public static void Sample(Animator animator, AnimationClip clip, float t)
    {
        var graph = PlayableGraph.Create("PoomsaeSample");
        graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
        var output = AnimationPlayableOutput.Create(graph, "pose", animator);
        var playable = AnimationClipPlayable.Create(graph, clip);
        playable.SetApplyFootIK(false);
        output.SetSourcePlayable(playable);
        playable.SetTime(t);
        playable.SetTime(t); // twice so the previous time equals t (no root-motion delta)
        graph.Evaluate(0f);
        graph.Destroy();
    }

    /// <summary>Horizontal direction the body faces, from the hip line (left hip to right hip) rather than the
    /// Hips bone's own axes, so it does not depend on how a rig orients its bones.</summary>
    public static Vector3 BodyForward(Animator a)
    {
        Transform l = a.GetBoneTransform(HumanBodyBones.LeftUpperLeg), r = a.GetBoneTransform(HumanBodyBones.RightUpperLeg);
        if (l == null || r == null) return Vector3.ProjectOnPlane(a.transform.forward, Vector3.up).normalized;
        Vector3 across = Vector3.ProjectOnPlane(r.position - l.position, Vector3.up);
        if (across.sqrMagnitude < 1e-6f) return Vector3.ProjectOnPlane(a.transform.forward, Vector3.up).normalized;
        return Vector3.Cross(across.normalized, Vector3.up).normalized; // right x up = forward (Unity's Cross)
    }
}
