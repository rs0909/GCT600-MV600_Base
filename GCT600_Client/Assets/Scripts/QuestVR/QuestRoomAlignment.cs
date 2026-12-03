using System;
using UnityEngine;

// Full-VR AvatarQuest: puts the virtual room where the real one is, from the photo booth's webcam calibration.
// camera.json says where the real webcam is in the shared reference space (Quest A's tracking space, the space every
// sender sends in). AvatarWallDisplay's CalibratedDisplayOrigin maps that space so the webcam lands on its
// WebcamOrigin; this does the same here, so the headset shows the Dojang wall where the real wall is.
//
// Two placements, because every Quest has its own tracking space (its boundary decides it; recentering does not
// change it):
//  - the shared ReferenceSpace, from the shared pose (webcamPosition / webcamRotation, slot A's calibration): what
//    the senders send and the receivers read is then in the same space on every headset and on the PC;
//  - the camera rig, from this headset's own pose (slotPoses, calibrate_pose --slot B), so its view matches the
//    real room. Without an own pose the rig moves with the ReferenceSpace (slot A, or a slot not yet calibrated:
//    then that Quest sends its raw tracking coordinates, which calibrate_pose --slot <it> needs).
// The Quest cannot read the PC's camera.json: Tools > Quest VR > Copy Webcam Calibration stores it here.
[DefaultExecutionOrder(-90)] // after TaekwonQuestSlot (-100) has read slot.txt
[DisallowMultipleComponent]
public sealed class QuestRoomAlignment : MonoBehaviour
{
    [Tooltip("The OVRCameraRig root.")]
    public Transform rig;
    [Tooltip("TaekwonQuestSlot's referenceSpace (the senders' origin). Must not be inside the rig.")]
    public Transform referenceSpace;
    [Tooltip("The webcam's spot on the floor, forward into the room; same pose as AvatarWallDisplay's WebcamOrigin.")]
    public Transform webcamSpot;

    [Header("Webcam calibration, shared (Tools > Quest VR > Copy Webcam Calibration)")]
    public bool calibrated;
    public Vector3 webcamPosition;
    public Quaternion webcamRotation = Quaternion.identity;
    public string calibrationSource = "";

    [Serializable]
    public class SlotPose
    {
        public string slot = "B";
        [Tooltip("The webcam in this slot's own Quest tracking space (calibrate_pose --slot B).")]
        public Vector3 webcamPosition;
        public Quaternion webcamRotation = Quaternion.identity;
        public string source = "";
    }

    [Tooltip("Hand correction of the room's turn, degrees: positive turns the virtual room counter-clockwise seen " +
             "from above (about the webcam spot), on every headset. For a small yaw error of the calibration.")]
    public float roomYawDegrees = 4f;

    [Header("This headset's own pose (slots other than A)")]
    [Tooltip("Which Quest this is (slot.txt). Empty: the rig always moves with the reference space.")]
    public TaekwonQuestSlot questSlot;
    public SlotPose[] slotPoses = Array.Empty<SlotPose>();

    [Header("Read only")]
    public string status = "";

    private bool measured;
    private Vector3 rigInRefPos;
    private Quaternion rigInRefRot = Quaternion.identity;

    void Awake()
    {
        Apply();
    }

    // Idempotent: the rig's pose relative to the reference space is measured once, before anything moves.
    public void Apply()
    {
        if (!calibrated)
        {
            Fail("No webcam calibration copied; the room is not aligned to the real wall.");
            return;
        }
        if (rig == null || referenceSpace == null || webcamSpot == null)
        {
            Fail("Assign rig, referenceSpace and webcamSpot.");
            return;
        }
        if (referenceSpace.IsChildOf(rig))
        {
            Fail("referenceSpace is inside the rig; moving the rig would move it too.");
            return;
        }
        if (!Placement(webcamPosition, webcamRotation, out Vector3 refPos, out Quaternion refRot)) return;

        string slot = questSlot != null ? questSlot.ActiveSlot.ToString() : "";
        SlotPose own = slot.Length > 0 && slot != "A" ? Array.Find(slotPoses ?? Array.Empty<SlotPose>(), p => p != null && p.slot == slot) : null;
        Vector3 rigPos = refPos;
        Quaternion rigRot = refRot;
        if (own != null && !Placement(own.webcamPosition, own.webcamRotation, out rigPos, out rigRot)) return;

        if (!measured)
        {
            Quaternion invRef = Quaternion.Inverse(referenceSpace.rotation);
            rigInRefPos = invRef * (rig.position - referenceSpace.position);
            rigInRefRot = invRef * rig.rotation;
            measured = true;
        }
        referenceSpace.SetPositionAndRotation(refPos, refRot);
        rig.SetPositionAndRotation(rigPos + rigRot * rigInRefPos, rigRot * rigInRefRot);

        status = $"Aligned: webcam {webcamPosition} (shared) on {webcamSpot.name}, yaw {refRot.eulerAngles.y:F1} deg" +
                 (own != null ? $"; Quest {slot} own pose {own.webcamPosition}, rig yaw {rigRot.eulerAngles.y:F1} deg, " +
                                "sends in the shared space"
                              : slot.Length > 0 && slot != "A" ? $"; Quest {slot} has no own pose: it sends its raw " +
                                "tracking coordinates (calibrate_pose --slot " + slot + ")" : "");
        Debug.Log($"[QuestRoomAlignment] {status}", this);
    }

    // Same origin as CalibratedDisplayOrigin: yaw the space so the webcam's view direction matches the spot's, shift
    // it so the webcam stands on the spot, and put the floor (y = 0 of every Quest's floor-level space) at its height.
    bool Placement(Vector3 camPosition, Quaternion camRotation, out Vector3 originPos, out Quaternion yaw)
    {
        originPos = default;
        yaw = Quaternion.identity;
        Vector3 camForward = Vector3.ProjectOnPlane(camRotation * Vector3.forward, Vector3.up);
        Vector3 sceneForward = Vector3.ProjectOnPlane(webcamSpot.forward, Vector3.up);
        if (camForward.sqrMagnitude < 1e-6f || sceneForward.sqrMagnitude < 1e-6f)
        {
            Fail("The webcam looks straight up or down; its yaw is undefined.");
            return false;
        }
        // + roomYawDegrees turns the tracking space clockwise, i.e. the room counter-clockwise as the wearer sees it.
        yaw = Quaternion.Euler(0f, Vector3.SignedAngle(camForward, sceneForward, Vector3.up) + roomYawDegrees, 0f);
        Vector3 spot = webcamSpot.position;
        Vector3 shift = yaw * new Vector3(camPosition.x, 0f, camPosition.z);
        originPos = new Vector3(spot.x - shift.x, spot.y, spot.z - shift.z);
        return true;
    }

    void Fail(string message)
    {
        status = message;
        Debug.LogWarning($"[QuestRoomAlignment] {message}", this);
    }
}
