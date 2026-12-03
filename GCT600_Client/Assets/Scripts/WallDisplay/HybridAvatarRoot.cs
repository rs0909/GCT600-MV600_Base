using UnityEngine;

// Moves a webcam-driven Mixamo avatar so its Head bone sits on the Quest head while HeadPoseReceiver is fresh.
// Position only: body pose and root rotation stay with MixamoRetargeter. When the head data is stale, does nothing.
// MixamoRetargeter writes bones and root in LateUpdate (order 0), so this runs after it; CameraToHeadLine runs later still.
//
// fitToHeight: the avatar is scaled to the participant, so that with its head on the Quest head its lower foot is on
// the floor (an avatar smaller than the person would otherwise hang in the air, a bigger one sink into the floor).
// The scale follows slowly (scaleSeconds), so a crouch or a kick does not make it jump; the floor is the calibrated
// reference floor (CalibratedDisplayOrigin.origin: reference y = 0).
[DefaultExecutionOrder(100)]
[DisallowMultipleComponent]
public class HybridAvatarRoot : MonoBehaviour
{
    private enum Source { Webcam, QuestHead }

    public Animator animator;
    public HeadPoseReceiver headReceiver;
    [Tooltip("Point on the head to align with the Quest head, in the Head bone's local space.")]
    public Vector3 headOffset = Vector3.zero;

    [Header("Fit to the participant's height")]
    public bool fitToHeight = true;
    [Tooltip("The floor (its y). Empty: the calibrated reference origin (CalibratedDisplayOrigin.origin).")]
    public Transform floor;
    [Tooltip("Seconds over which the scale follows the participant.")]
    public float scaleSeconds = 1.5f;
    [Range(0.5f, 1f)] public float minScale = 0.6f;
    [Range(1f, 2f)] public float maxScale = 1.6f;
    [Tooltip("Read only: the current scale relative to the avatar's own size.")]
    public float scale = 1f;

    public Transform HeadBone
    {
        get
        {
            if (headBone == null && animator != null && animator.isHuman)
                headBone = animator.GetBoneTransform(HumanBodyBones.Head);
            return headBone;
        }
    }

    private Transform headBone, leftFoot, rightFoot;
    private Vector3 baseScale = Vector3.one;
    private float ankleHeight = 0.08f; // foot bone above the sole at scale 1 (measured in the rest pose)
    private Source currentSource = (Source)(-1); // Forces the first log line.

    void Reset()
    {
        animator = GetComponent<Animator>();
    }

    void Start()
    {
        baseScale = transform.localScale;
        if (animator != null && animator.isHuman)
        {
            leftFoot = animator.GetBoneTransform(HumanBodyBones.LeftFoot);
            rightFoot = animator.GetBoneTransform(HumanBodyBones.RightFoot);
            if (leftFoot != null && rightFoot != null) // rest pose: the root is at the soles
                ankleHeight = Mathf.Clamp(Mathf.Min(leftFoot.position.y, rightFoot.position.y) - transform.position.y,
                                          0.02f, 0.15f * baseScale.y) / Mathf.Max(1e-4f, baseScale.y);
        }
        if (floor == null)
        {
            var calibrated = FindAnyObjectByType<CalibratedDisplayOrigin>();
            if (calibrated != null) floor = calibrated.origin;
        }
    }

    void LateUpdate()
    {
        Transform head = HeadBone;
        bool questReady = head != null && headReceiver != null && headReceiver.target != null && headReceiver.IsFresh;
        if (questReady)
        {
            if (fitToHeight) transform.localScale = baseScale * scale;
            Vector3 target = headReceiver.target.position;
            Vector3 current = head.position + head.TransformVector(headOffset);
            transform.position += target - current;
            if (fitToHeight) FitScale(head, target);
        }
        Source source = questReady ? Source.QuestHead : Source.Webcam;
        if (source != currentSource)
        {
            Debug.Log($"[{Label}] root source: {source}", this);
            currentSource = source;
        }
    }

    // Compare the head's height above the floor with the avatar's head-to-lower-sole height and move the scale
    // a little towards making them equal.
    private void FitScale(Transform head, Vector3 target)
    {
        if (leftFoot == null || rightFoot == null) return;
        if (floor == null)
        {
            var calibrated = FindAnyObjectByType<CalibratedDisplayOrigin>();
            if (calibrated == null || calibrated.origin == null) return;
            floor = calibrated.origin;
        }
        float sole = Mathf.Min(leftFoot.position.y, rightFoot.position.y) - ankleHeight * baseScale.y * scale;
        float avatarHeight = head.position.y - sole;   // as posed now, at the current scale
        float personHeight = target.y - floor.position.y;
        if (avatarHeight < 0.3f || personHeight < 0.3f) return;
        float wanted = Mathf.Clamp(scale * personHeight / avatarHeight, minScale, maxScale);
        float k = 1f - Mathf.Exp(-Time.deltaTime / Mathf.Max(0.05f, scaleSeconds));
        scale = Mathf.Lerp(scale, wanted, k);
    }

    // "MixamoAvatar_A" -> "A"
    private string Label => name.StartsWith("MixamoAvatar_") ? name.Substring("MixamoAvatar_".Length) : name;
}
