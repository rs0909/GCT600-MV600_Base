using Oculus.Avatar2;
using UnityEngine;

// Full-VR AvatarQuest: the headset looks through the webcam-driven Mixamo avatar's eyes.
// MixamoRetargeter turns the bones from the PC's MediaPipe pose; this then moves the avatar (position only) so
// its eyes sit on the headset's CenterEyeAnchor. It is HybridAvatarRoot from the wall display, but with the
// headset's own head, so there is no network delay between turning the head and the body following.
// The head is shrunk so the camera does not see its inside, the body is hidden while no pose arrives (otherwise
// a T-pose would stand around the camera), and the headset's own Meta avatar is hidden (it still streams).
// Runs after MixamoRetargeter's LateUpdate (order 0).
[DefaultExecutionOrder(100)]
[DisallowMultipleComponent]
[RequireComponent(typeof(Animator))]
public sealed class MixamoFirstPerson : MonoBehaviour
{
    public MixamoRetargeter retargeter;
    [Tooltip("OVRCameraRig > TrackingSpace > CenterEyeAnchor. Found automatically when empty.")]
    public Transform centerEye;
    [Tooltip("Eyes relative to the Head bone in the avatar's own axes (x right, y up, z forward), metres at scale 1.")]
    public Vector3 eyeOffset = new Vector3(0f, 0.08f, 0.10f);
    public bool hideHead = true;
    [Tooltip("Hide the body when no new pose arrived for this many seconds.")]
    public float staleSeconds = 1f;

    [Header("Headset's own Meta avatar")]
    public OvrAvatarEntity localMetaAvatar;
    public bool hideLocalMetaAvatar = true;

    [Tooltip("Set by other scripts to hide the body regardless of the pose (QuestOtherAvatar: the other " +
             "headset's position is not arriving).")]
    public bool forceHidden;

    [Header("Read only")]
    public bool poseLive;

    private Animator anim;
    private Transform head;
    private Vector3 eyeInHead;      // eye point from the Head bone, in the Head bone's rotation frame
    private Renderer[] renderers;
    private bool bodyVisible = true;
    private PoseData lastPose;
    private float lastPoseTime = float.NegativeInfinity;

    void Awake()
    {
        anim = GetComponent<Animator>();
        if (retargeter == null) retargeter = GetComponent<MixamoRetargeter>();
    }

    void Start()
    {
        head = anim.isHuman ? anim.GetBoneTransform(HumanBodyBones.Head) : null;
        if (head == null)
        {
            Debug.LogError("[MixamoFirstPerson] The avatar needs a Humanoid rig with a Head bone.", this);
            enabled = false;
            return;
        }
        if (centerEye == null) centerEye = FindCenterEye();
        if (centerEye == null) Debug.LogWarning("[MixamoFirstPerson] No CenterEyeAnchor; the avatar stays put.", this);

        // Still the rest pose here (MixamoRetargeter starts 3 s later): turn the body-axis offset into the head's frame.
        Vector3 offsetWorld = transform.rotation * (eyeOffset * transform.lossyScale.y);
        eyeInHead = Quaternion.Inverse(head.rotation) * offsetWorld;
        if (hideHead) head.localScale = Vector3.one * 0.001f;

        renderers = GetComponentsInChildren<Renderer>(true);
        SetBodyVisible(false);
    }

    void LateUpdate()
    {
        PoseData pose = retargeter != null && retargeter.poseClient != null ? retargeter.poseClient.latestPoseData : null;
        if (pose != null && !ReferenceEquals(pose, lastPose))
        {
            lastPose = pose;
            lastPoseTime = Time.unscaledTime;
        }
        poseLive = pose != null && Time.unscaledTime - lastPoseTime <= staleSeconds;
        SetBodyVisible(poseLive && !forceHidden);

        if (centerEye != null)
        {
            Vector3 eye = head.position + head.rotation * eyeInHead;
            transform.position += centerEye.position - eye;
        }

        if (hideLocalMetaAvatar && localMetaAvatar != null && !localMetaAvatar.Hidden)
            localMetaAvatar.Hidden = true;
    }

    void SetBodyVisible(bool visible)
    {
        if (visible == bodyVisible || renderers == null) return;
        bodyVisible = visible;
        foreach (var r in renderers)
            if (r != null) r.enabled = visible;
        Debug.Log($"[MixamoFirstPerson] body {(visible ? "shown (pose arriving)" : "hidden (no pose)")}", this);
    }

    static Transform FindCenterEye()
    {
        var rig = FindAnyObjectByType<OVRCameraRig>();
        if (rig == null) return null;
        return rig.centerEyeAnchor != null ? rig.centerEyeAnchor : rig.transform.Find("TrackingSpace/CenterEyeAnchor");
    }
}
