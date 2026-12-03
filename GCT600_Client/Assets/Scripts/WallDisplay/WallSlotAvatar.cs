using UnityEngine;

// Wall display: drives one participant's Mixamo avatar from the booth's per-slot pose port (config
// "pose_slot_ports": A 5056, B 5057 = the person wearing that Quest), instead of StreamManager's pose 0 (the
// left-most person), so both participants appear. HybridAvatarRoot on the same avatar keeps placing it at that
// Quest's head. The body is hidden while no pose arrives, and (hideWithoutHead) while that Quest's head is stale,
// since the avatar would otherwise stand where it was last seen.
[DefaultExecutionOrder(-40)]
public sealed class WallSlotAvatar : MonoBehaviour
{
    public string slot = "A";
    public string serverAddress = "127.0.0.1";
    public int port = 5056;
    public MixamoRetargeter retargeter;
    public HybridAvatarRoot follower;
    [Tooltip("Landmark prefab and stream settings come from it.")]
    public StreamManager streamManager;
    public bool hideWithoutHead = true;
    public float staleSeconds = 1f;

    [Header("Read only")]
    public string status = "";

    private PoseClientKeeper keeper;
    private Renderer[] renderers;
    private bool visible = true;

    void Start()
    {
        if (retargeter == null) retargeter = GetComponent<MixamoRetargeter>();
        if (follower == null) follower = GetComponent<HybridAvatarRoot>();
        if (retargeter == null)
        {
            status = "Needs a MixamoRetargeter.";
            Debug.LogError("[WallSlotAvatar] " + status, this);
            enabled = false;
            return;
        }
        keeper = new PoseClientKeeper(transform.parent != null ? transform.parent : null,
                                      $"Slot_{slot}_Pose_Client", serverAddress, port, streamManager);
        retargeter.poseClient = keeper.Client; // before MixamoRetargeter's delayed init picks StreamManager's
        retargeter.applyRootPosition = false;  // HybridAvatarRoot places it at the Quest head
        renderers = GetComponentsInChildren<Renderer>(true);
        SetVisible(false);
    }

    void Update()
    {
        if (keeper == null) return;
        float now = Time.unscaledTime;
        keeper.Tick(now);
        bool head = !hideWithoutHead || (follower != null && follower.headReceiver != null && follower.headReceiver.IsFresh);
        bool live = keeper.PoseLive(now, staleSeconds);
        SetVisible(live && head);
        status = $"{slot}: {keeper.Status}{(head ? "" : ", no Quest head")}";
    }

    void SetVisible(bool show)
    {
        if (show == visible || renderers == null) return;
        visible = show;
        foreach (var r in renderers)
            if (r != null) r.enabled = show;
    }
}
