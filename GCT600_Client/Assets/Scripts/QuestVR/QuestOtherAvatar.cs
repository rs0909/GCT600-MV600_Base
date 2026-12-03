using System;
using GCT600.AvatarNetworking;
using UnityEngine;

// Quest: shows the other participant as a Mixamo avatar, so the two people in the room see (and do not bump into)
// each other.
//  - Body: the booth's per-slot pose port of the OTHER slot (config "pose_slot_ports": A 5056, B 5057), which sends
//    the person wearing that Quest. MixamoRetargeter turns the bones as it does for the headset's own body.
//  - Position: the other headset's head channel on the relay (head-A / head-B, reference space). The avatar's
//    MixamoFirstPerson puts its eyes on `headProxy`, which this script moves to the other head.
//  - Hidden while the other head is not arriving (MixamoFirstPerson already hides it without a pose).
//  - Character: the one the other participant picked (QuestAvatarChoice calls Show) among `candidates`.
[DefaultExecutionOrder(-40)]
public sealed class QuestOtherAvatar : MonoBehaviour
{
    public TaekwonQuestSlot questSlot;
    [Tooltip("Landmark prefab and stream settings come from it.")]
    public StreamManager streamManager;
    [Tooltip("On the other participant's avatar (Student), with streamManager left empty.")]
    public MixamoRetargeter retargeter;
    [Tooltip("On the same avatar: centerEye = headProxy, hideHead off, no Meta avatar.")]
    public MixamoFirstPerson follower;
    public Transform headProxy;
    [Tooltip("Characters the other participant may pick (QuestAvatarChoice), each with a MixamoRetargeter and a " +
             "MixamoFirstPerson set up like the one above. All get the same pose; Show(i) keeps one active. " +
             "Empty: only retargeter/follower above.")]
    public MixamoFirstPerson[] candidates = Array.Empty<MixamoFirstPerson>();

    [Header("Ports")]
    public int slotPortA = 5056;
    public int slotPortB = 5057;
    public int relayPort = 5060;
    public string headChannelPrefix = "head-";
    public float headStaleSeconds = 1f;

    [Header("Read only")]
    public string status = "";
    public string otherSlot = "";

    private PoseClientKeeper keeper;
    private MetaAvatarRelayConnection head;
    private Transform referenceSpace;
    private float lastHeadTime = float.NegativeInfinity;

    void Start()
    {
        if (questSlot == null || retargeter == null || follower == null || headProxy == null)
        {
            status = "Needs questSlot, retargeter, follower and headProxy (Tools > Quest VR > Add Other Participant Avatar).";
            Debug.LogError("[QuestOtherAvatar] " + status, this);
            enabled = false;
            return;
        }
        bool iAmA = questSlot.ActiveSlot == TaekwonQuestSlot.Slot.A;
        otherSlot = iAmA ? "B" : "A";
        int port = iAmA ? slotPortB : slotPortA;
        referenceSpace = questSlot.referenceSpace;
        string host = questSlot.headSender != null && !string.IsNullOrWhiteSpace(questSlot.headSender.serverAddress)
            ? questSlot.headSender.serverAddress.Trim() : questSlot.serverAddress;
        follower.forceHidden = true;

        keeper = new PoseClientKeeper(transform, $"Other_{otherSlot}_Pose_Client", host, port, streamManager);
        retargeter.poseClient = keeper.Client; // MixamoRetargeter starts 3 s later and keeps it

        try { head = new MetaAvatarRelayConnection(host, relayPort, headChannelPrefix + otherSlot, false); }
        catch (Exception ex) { Debug.LogError("[QuestOtherAvatar] " + ex.Message, this); }
        status = $"other {otherSlot}: body {host}:{port}, head {headChannelPrefix + otherSlot}";

        foreach (var c in candidates)
            if (c != null && c.retargeter != null) c.retargeter.poseClient = keeper.Client;
        if (pendingShow >= 0) Show(pendingShow);
    }

    private int pendingShow = -1;

    // The other participant's character (QuestAvatarChoice): candidates[index] becomes the shown avatar.
    public void Show(int index)
    {
        if (candidates == null || index < 0 || index >= candidates.Length || candidates[index] == null) return;
        if (keeper == null) { pendingShow = index; return; } // before Start: apply there
        pendingShow = -1;
        var chosen = candidates[index];
        if (chosen == follower && chosen.gameObject.activeSelf) return;
        foreach (var c in candidates)
            if (c != null && c != chosen) c.gameObject.SetActive(false);
        follower = chosen;
        retargeter = chosen.retargeter != null ? chosen.retargeter : chosen.GetComponent<MixamoRetargeter>();
        if (retargeter != null) retargeter.poseClient = keeper.Client;
        follower.forceHidden = true; // until the next head sample
        chosen.gameObject.SetActive(true);
        status = $"{status.Split('|')[0].TrimEnd()} | showing {chosen.name}";
    }

    void OnDestroy()
    {
        head?.Dispose();
        head = null;
    }

    void Update()
    {
        if (keeper == null) return;
        float now = Time.unscaledTime;
        while (head != null && head.TryTake(out byte[] packet))
        {
            try
            {
                float[] r = MetaAvatarNetworkProtocol.Decode(packet).Root;
                var position = new Vector3(r[0], r[1], r[2]);
                var rotation = new Quaternion(r[3], r[4], r[5], r[6]);
                if (referenceSpace != null)
                {
                    position = referenceSpace.TransformPoint(position);
                    rotation = referenceSpace.rotation * rotation;
                }
                headProxy.SetPositionAndRotation(position, rotation);
                lastHeadTime = now;
            }
            catch (Exception) { } // a bad packet: wait for the next
        }
        follower.forceHidden = now - lastHeadTime > headStaleSeconds;
        keeper.Tick(now);
    }
}
