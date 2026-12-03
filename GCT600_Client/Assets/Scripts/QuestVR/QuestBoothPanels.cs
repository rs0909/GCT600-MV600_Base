using UnityEngine;

// Turns on the photo booth guide and the A/B result board inside the Quest scene (next to the webcam wall).
// The panels object stays inactive in the scene so that the guide and the receiver connect only after the
// relay address is known: TaekwonQuestSlot applies relay.txt in Awake, and this copies it in Start.
// On the headset camera.json is not available, so PhotoChoiceBoard cannot turn the people to face the viewer;
// this does it with the webcam calibration that QuestRoomAlignment carries in the scene.
[DefaultExecutionOrder(50)]
public sealed class QuestBoothPanels : MonoBehaviour
{
    [Tooltip("Inactive in the scene; activated in Start.")]
    public GameObject panels;
    public PhotoBoothGuide guide;
    public PhotoPoseReceiver receiver;
    public PhotoChoiceBoard board;
    [Tooltip("Optional: the instructor's clip next to the guide (Tools > Quest VR > Add Demo Video Above Booth Guide).")]
    public PhotoBoothDemoVideo demoVideo;

    [Tooltip("Relay address source (relay.txt is applied to it). Empty: keep the addresses set on the panels.")]
    public HeadPoseSender addressFrom;
    [Tooltip("Webcam calibration copied into the scene, used to turn the result figures towards the viewer.")]
    public QuestRoomAlignment alignment;

    [Tooltip("Keeps the URP Unlit shader in the build; the guide and the receiver look it up by name.")]
    public Shader keepUnlitShader;

    [Header("Read only")]
    public string status = "";

    private void Start()
    {
        if (panels == null)
        {
            status = "No panels object.";
            Debug.LogError("[QuestBoothPanels] " + status, this);
            return;
        }

        string address = addressFrom != null && !string.IsNullOrWhiteSpace(addressFrom.serverAddress)
            ? addressFrom.serverAddress.Trim() : null;
        bool wasActive = panels.activeSelf;
        if (wasActive && address != null) panels.SetActive(false); // reconnect with the right address
        if (address != null)
        {
            if (guide != null) guide.serverAddress = address;
            if (receiver != null) receiver.serverAddress = address;
            if (demoVideo != null) demoVideo.serverAddress = address; // photobooth.app runs on the relay PC
        }
        var questSlot = FindFirstObjectByType<TaekwonQuestSlot>(); // read slot.txt in Awake
        if (guide != null && questSlot != null) guide.slot = questSlot.ActiveSlot.ToString(); // own target/progress
        if (receiver != null && questSlot != null) receiver.onlySlot = questSlot.ActiveSlot.ToString(); // own shots only
        panels.SetActive(true); // guide/receiver connect, PhotoChoiceBoard builds its rows

        string facing = FaceViewer();
        status = $"relay {(address ?? "as set")}; {facing}";
        Debug.Log("[QuestBoothPanels] " + status, this);
    }

    // Same turn as PhotoChoiceBoard: whoever faced the webcam faces the board's viewer (-z of the board).
    private string FaceViewer()
    {
        if (board == null || receiver == null) return "no board";
        if (alignment == null || !alignment.calibrated) return "no webcam calibration, people keep the Quest orientation";
        Vector3 flat = Vector3.ProjectOnPlane(alignment.webcamRotation * Vector3.forward, Vector3.up);
        if (flat.sqrMagnitude < 1e-6f) return "webcam looks straight down, people keep the Quest orientation";

        Quaternion turn = Quaternion.Euler(0f, Vector3.SignedAngle(flat, Vector3.forward, Vector3.up), 0f);
        if (receiver.stripAnchors != null)
            foreach (Transform row in receiver.stripAnchors)
                if (row != null) row.localRotation = turn;
        receiver.refinedOffset = Quaternion.Inverse(turn) * new Vector3(board.columnSpacing / board.figureScale, 0f, 0f);
        return "people turned to face the viewer (scene calibration)";
    }
}
