using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

// The taekwondo instructor's ghost (사범 고스트), standing in the player's own body in first person.
// For each key pose of a PoomsaeSequence it plays the motion leading into the pose, then:
//   Hold: stays in the pose (and replays the motion now and then), for stances and strikes;
//   Peak: repeats the motion through its peak, for kicks.
// The ghost is turned so the pose faces the wall the way its card shows it, and kept on the player's hips.
// Its limbs are tinted by how well the player's limbs match the pose (LimbMatcher): red -> yellow -> green.
// Put it on an object holding a copy of the player's character (same model, so the sizes agree); the
// character's own materials are replaced by the ghost material.
[DefaultExecutionOrder(100)] // after QuestBodyIK (50) has placed the player's body
public sealed class InstructorGhost : MonoBehaviour
{
    [Header("Content")]
    public PoomsaeSequence sequence;
    [Tooltip("The ghost character (a copy of the player's model).")]
    public Animator ghost;
    public Material ghostMaterial;

    [Header("Player")]
    [Tooltip("The player's own body (QuestBodyIK's Animator).")]
    public Animator player;
    [Tooltip("Optional. Legs count for the match only while this has fresh webcam data.")]
    public WebcamLegs webcamLegs;
    [Tooltip("The wall the visitor faces (the webcam's side). Empty: the way the player faces when a pose starts.")]
    public Transform faceToward;
    [Tooltip("The rig's tracking space; its Y is the floor. Empty: the player's root height.")]
    public Transform trackingSpace;

    [Header("Timing")]
    [Tooltip("Playback speed of the demonstration (1 = the recorded speed).")]
    public float demoSpeed = 0.7f;
    [Tooltip("Hold: how long the ghost stays in the pose before showing the motion again, in seconds.")]
    public float holdSeconds = 4f;
    [Tooltip("Peak: pause between repetitions, in seconds.")]
    public float peakPause = 0.9f;
    [Tooltip("Seconds to fade the ghost in or out.")]
    public float fadeSeconds = 0.35f;

    [Header("Feedback")]
    public bool showFeedback = true;
    public Color farColor = new Color(1f, 0.25f, 0.2f);
    public Color nearColor = new Color(1f, 0.85f, 0.2f);
    public Color onColor = new Color(0.25f, 1f, 0.45f);

    public int Current { get; private set; } = -1;
    public PoomsaeSequence.KeyPose Pose => sequence != null && Current >= 0 && Current < sequence.poses.Count ? sequence.poses[Current] : null;
    /// <summary>Mean limb score now, 0..1 (legs only with webcam data).</summary>
    public float Score { get; private set; }
    /// <summary>Best Score over the last second (kicks are only on target for a moment).</summary>
    public float RecentBest { get; private set; }
    public readonly float[] SegmentScores = new float[LimbMatcher.Count];
    /// <summary>True while the ghost is in the pose (Hold) or within a moment of the peak (Peak).</summary>
    public bool AtPose { get; private set; }
    /// <summary>Fires at each peak of a Peak pose, e.g. for a "now!" cue.</summary>
    public event System.Action Peak;

    private PlayableGraph graph;
    private AnimationClipPlayable playable;
    private MaterialPropertyBlock block;
    private Renderer[] renderers;
    private readonly Vector4[] limbColors = new Vector4[5];
    private readonly Vector3[] keyDirsLocal = new Vector3[LimbMatcher.Count]; // pose directions, ghost-root space
    private readonly float[] recent = new float[30];
    private int recentIndex;

    private enum Phase { Hidden, Measure, Demo, Hold, PeakRun, PeakPause }
    private Phase phase = Phase.Hidden;
    private float clipTime, phaseTimer, opacity;
    private bool measured;
    private float facingLocalYaw;          // body facing at the pose, relative to the ghost root
    private Vector3 hipsLocal;             // hips at the pose, ghost-root space
    private Vector3 wallDir = Vector3.forward;

    private void Awake()
    {
        if (ghost == null) ghost = GetComponentInChildren<Animator>();
        ghost.applyRootMotion = false;
        ghost.runtimeAnimatorController = null;
        ghost.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        GhostLimbMask.Apply(ghost);
        renderers = ghost.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        foreach (var r in renderers)
        {
            var mats = new Material[r.sharedMaterials.Length];
            for (int i = 0; i < mats.Length; i++) mats[i] = ghostMaterial;
            r.sharedMaterials = mats;
            r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            r.receiveShadows = false;
            ((SkinnedMeshRenderer)r).updateWhenOffscreen = true;
        }
        block = new MaterialPropertyBlock();
        ApplyLook();

        graph = PlayableGraph.Create("InstructorGhost");
        graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
        var output = AnimationPlayableOutput.Create(graph, "ghost", ghost);
        if (sequence != null && sequence.clip != null)
        {
            playable = AnimationClipPlayable.Create(graph, sequence.clip);
            playable.SetApplyFootIK(false);
            output.SetSourcePlayable(playable);
        }
    }

    private void OnDestroy()
    {
        if (graph.IsValid()) graph.Destroy();
    }

    /// <summary>Show key pose i of the sequence (the ghost demonstrates it, then holds or repeats it).</summary>
    public void ShowPose(int i)
    {
        if (sequence == null || i < 0 || i >= sequence.poses.Count || !playable.IsValid()) return;
        Current = i;
        measured = false;
        phase = Phase.Measure;
        opacity = 0f;
        System.Array.Clear(recent, 0, recent.Length);
        if (faceToward != null && player != null)
        {
            Vector3 d = Vector3.ProjectOnPlane(faceToward.position - player.transform.position, Vector3.up);
            if (d.sqrMagnitude > 1e-4f) wallDir = d.normalized;
        }
        else if (player != null)
        {
            wallDir = Vector3.ProjectOnPlane(player.transform.forward, Vector3.up).normalized;
        }
        SetClipTime(sequence.poses[i].time); // measure the pose itself first
    }

    public void Hide()
    {
        phase = Phase.Hidden;
        Current = -1;
    }

    private void SetClipTime(float t)
    {
        clipTime = Mathf.Clamp(t, 0f, sequence.clip.length);
        playable.SetTime(clipTime);
        playable.SetTime(clipTime); // twice: no root-motion delta between frames
        graph.Evaluate(0f);
    }

    private void Update()
    {
        var pose = Pose;
        if (pose == null || phase == Phase.Hidden)
        {
            opacity = Mathf.MoveTowards(opacity, 0f, Time.deltaTime / fadeSeconds);
            ApplyLook();
            return;
        }

        float start = Mathf.Max(0f, pose.time - pose.leadIn);
        float dt = Time.deltaTime * demoSpeed;
        AtPose = false;
        switch (phase)
        {
            case Phase.Measure:
                SetClipTime(pose.time); // LateUpdate reads the pose, then the demo starts
                break;
            case Phase.Demo:
                clipTime += dt;
                if (clipTime >= pose.time)
                {
                    clipTime = pose.time;
                    if (pose.mode == PoomsaeSequence.Mode.Hold) { phase = Phase.Hold; phaseTimer = 0f; }
                    else { phase = Phase.PeakRun; Peak?.Invoke(); }
                }
                SetClipTime(clipTime);
                break;
            case Phase.Hold:
                AtPose = true;
                phaseTimer += Time.deltaTime;
                if (phaseTimer >= holdSeconds) { phase = Phase.Demo; clipTime = start; }
                SetClipTime(phase == Phase.Hold ? pose.time : clipTime);
                break;
            case Phase.PeakRun:
                clipTime += dt;
                AtPose = clipTime - pose.time < 0.25f;
                if (clipTime >= pose.time + pose.followThrough) { phase = Phase.PeakPause; phaseTimer = 0f; clipTime = start; }
                SetClipTime(clipTime);
                break;
            case Phase.PeakPause:
                phaseTimer += Time.deltaTime;
                if (phaseTimer >= peakPause) phase = Phase.Demo;
                SetClipTime(start);
                break;
        }
        opacity = Mathf.MoveTowards(opacity, phase == Phase.Measure ? 0f : 1f, Time.deltaTime / fadeSeconds);
    }

    private void LateUpdate()
    {
        var pose = Pose;
        if (pose == null || player == null) { ApplyLook(); return; }

        if (phase == Phase.Measure && !measured)
        {
            // The ghost is in the key pose at an identity-turned root: note where its body faces and stands,
            // and the limb directions to match.
            Transform root = ghost.transform;
            Quaternion inv = Quaternion.Inverse(root.rotation);
            Vector3 f = inv * PoomsaeMath.BodyForward(ghost);
            facingLocalYaw = Mathf.Atan2(f.x, f.z) * Mathf.Rad2Deg;
            hipsLocal = root.InverseTransformPoint(ghost.GetBoneTransform(HumanBodyBones.Hips).position);
            for (int s = 0; s < LimbMatcher.Count; s++) keyDirsLocal[s] = inv * LimbMatcher.Direction(ghost, s);
            measured = true;
            phase = Phase.Demo;
            SetClipTime(Mathf.Max(0f, pose.time - pose.leadIn));
        }

        // Turn the ghost so the pose meets the wall as on its card, and stand its hips (at the pose) on the
        // player's hips.
        float wallYaw = Mathf.Atan2(wallDir.x, wallDir.z) * Mathf.Rad2Deg;
        Quaternion rot = Quaternion.Euler(0f, wallYaw - facingLocalYaw - pose.yawOffset, 0f);
        Transform hips = player.GetBoneTransform(HumanBodyBones.Hips);
        Vector3 target = hips != null ? hips.position : player.transform.position;
        Vector3 offset = rot * Vector3.Scale(hipsLocal, ghost.transform.lossyScale);
        float floor = trackingSpace != null ? trackingSpace.position.y : player.transform.position.y;
        ghost.transform.SetPositionAndRotation(new Vector3(target.x - offset.x, floor, target.z - offset.z), rot);

        UpdateMatch(rot);
        ApplyLook();
    }

    private void UpdateMatch(Quaternion rot)
    {
        bool legs = webcamLegs != null && webcamLegs.isActiveAndEnabled && webcamLegs.Weight > 0.5f;
        float sum = 0f;
        int n = 0;
        var limbScore = new float[5];
        var limbKnown = new bool[5];
        for (int l = 0; l < 5; l++) limbScore[l] = 1f;
        for (int s = 0; s < LimbMatcher.Count; s++)
        {
            if (LimbMatcher.IsLeg(s) && !legs) { SegmentScores[s] = -1f; continue; }
            float sc = LimbMatcher.Score(LimbMatcher.Direction(player, s), rot * keyDirsLocal[s]);
            SegmentScores[s] = sc;
            sum += sc;
            n++;
            int limb = LimbMatcher.SegmentLimb[s];
            limbScore[limb] = Mathf.Min(limbScore[limb], sc);
            limbKnown[limb] = true;
        }
        Score = n > 0 ? sum / n : 0f;
        recent[recentIndex] = Score;
        recentIndex = (recentIndex + 1) % recent.Length;
        float best = 0f;
        foreach (float r in recent) best = Mathf.Max(best, r);
        RecentBest = best;

        // Tint only once the ghost has shown the pose, so the demonstration itself stays calm blue.
        bool tint = showFeedback && (phase == Phase.Hold || phase == Phase.PeakRun || phase == Phase.PeakPause);
        for (int l = 0; l < 5; l++)
        {
            if (!tint || !limbKnown[l] || l == GhostLimbMask.Torso) { limbColors[l] = Vector4.zero; continue; }
            float sc = limbScore[l];
            Color c = sc < 0.5f ? Color.Lerp(farColor, nearColor, sc * 2f) : Color.Lerp(nearColor, onColor, (sc - 0.5f) * 2f);
            limbColors[l] = new Vector4(c.r, c.g, c.b, 0.85f);
        }
    }

    private void ApplyLook()
    {
        if (renderers == null) return;
        foreach (var r in renderers)
        {
            r.GetPropertyBlock(block);
            block.SetVectorArray("_LimbColors", limbColors);
            block.SetFloat("_Opacity", opacity);
            r.SetPropertyBlock(block);
            r.enabled = opacity > 0.001f;
        }
    }
}
