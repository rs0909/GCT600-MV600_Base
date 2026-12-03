using System;
using System.Collections.Generic;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Quest: the participant picks A (MediaPipe) or B (EgoExoMoCap) for each shot on the result board with the
// controller, then confirms; the picks go to the booth PC (photobooth/souvenir.py) on relay channel
// "choice-<slot>", which makes their souvenir and shows its QR code on the wall.
//
//   point + pinch (hands) or point + index trigger (controllers):
//     on a figure            pick A / B for that shot
//     on the button below    DONE (once every shot has a pick) / CHANGE (pick again)
//   thumbstick up / down     move between shots (rows)
//   thumbstick left / right  pick A / B for that shot
//   A or X button            done (once every shot has a pick)
//   B or Y button            change the picks again
// The rays are drawn only while they point at the board, so they do not get in the way during the shots.
//
// The state is published a few times a second (the relay keeps only the newest message), so a dropped message
// does no harm. The session and the number of shots come from the board's PhotoPoseReceiver.
[DefaultExecutionOrder(60)] // after QuestBoothPanels has turned the board on
public sealed class QuestChoiceController : MonoBehaviour
{
    public PhotoChoiceBoard board;
    public PhotoPoseReceiver receiver;
    [Tooltip("Which Quest this is (slot.txt). Empty: slotOverride.")]
    public TaekwonQuestSlot questSlot;
    public string slotOverride = "A";

    [Header("Relay")]
    [Tooltip("Address source after relay.txt (the head sender). Empty: serverAddress.")]
    public HeadPoseSender addressFrom;
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    public string channelPrefix = "choice-";
    public float sendInterval = 0.3f;

    [Header("Look")]
    public Color cursorColor = Color.white;
    public Color pickColor = new Color(1f, 0.55f, 0.1f);
    public float lineWidth = 0.012f;
    public Shader lineShader;

    [Header("Pointing (hands / controllers)")]
    public float rayLength = 6f;
    public float rayWidth = 0.006f;
    [Tooltip("DONE / CHANGE button below the board, board units.")]
    public Vector2 buttonCentre = new Vector2(0f, -0.32f);
    public Vector2 buttonHalfSize = new Vector2(0.22f, 0.06f);

    [Header("Read only")]
    public string status = "";
    [SerializeField] private string session;
    [SerializeField] private string[] picks = Array.Empty<string>();
    [SerializeField] private bool done;

    [Serializable]
    private class ChoiceMessage
    {
        public int version = 1;
        public string session;
        public string slot;
        public string[] picks;
        public bool done;
    }

    private const float PersonHeight = 1.8f;
    private string slot;
    private MetaAvatarRelayConnection connection;
    private uint sequence;
    private float nextSend;
    private int row, column;
    private LineRenderer cursor;
    private readonly List<LineRenderer> pickFrames = new List<LineRenderer>();
    private TextMesh help;
    private Material material;
    private QuestPointer pointer;
    private LineRenderer button;
    private TextMesh buttonLabel;
    private bool buttonHover;

    private void Start()
    {
        if (board == null) board = FindAnyObjectByType<PhotoChoiceBoard>();
        if (receiver == null && board != null) receiver = board.receiver;
        if (board == null || board.boardAnchor == null || receiver == null)
        {
            status = "Needs a PhotoChoiceBoard with a boardAnchor and its PhotoPoseReceiver.";
            Debug.LogError("[QuestChoiceController] " + status, this);
            enabled = false;
            return;
        }
        slot = questSlot != null ? questSlot.ActiveSlot.ToString() : slotOverride;
        string host = addressFrom != null && !string.IsNullOrWhiteSpace(addressFrom.serverAddress)
            ? addressFrom.serverAddress.Trim() : serverAddress;
        try { connection = new MetaAvatarRelayConnection(host, serverPort, channelPrefix + slot, true); }
        catch (Exception ex) { Debug.LogError("[QuestChoiceController] " + ex.Message, this); }

        Shader shader = lineShader != null ? lineShader : Shader.Find("Universal Render Pipeline/Unlit");
        material = new Material(shader != null ? shader : Shader.Find("Sprites/Default"));
        cursor = MakeFrame("ChoiceCursor", cursorColor);
        help = MakeHelp();
        pointer = new QuestPointer(board.boardAnchor, material, rayWidth) { rayLength = rayLength, hitColor = pickColor };
        button = MakeFrame("ChoiceButton", cursorColor);
        buttonLabel = MakeHelp();
        buttonLabel.name = "ChoiceButtonLabel";
        buttonLabel.anchor = TextAnchor.MiddleCenter;
        buttonLabel.transform.localPosition = new Vector3(buttonCentre.x, buttonCentre.y, -0.1f);
        Vector3 bc = new Vector3(buttonCentre.x, buttonCentre.y, -0.1f);
        button.SetPosition(0, bc + new Vector3(-buttonHalfSize.x, -buttonHalfSize.y, 0));
        button.SetPosition(1, bc + new Vector3(buttonHalfSize.x, -buttonHalfSize.y, 0));
        button.SetPosition(2, bc + new Vector3(buttonHalfSize.x, buttonHalfSize.y, 0));
        button.SetPosition(3, bc + new Vector3(-buttonHalfSize.x, buttonHalfSize.y, 0));
        receiver.ShotShown += OnShot;
        ResetPicks(null);
        status = $"Quest {slot} picking on {host}:{serverPort} {channelPrefix + slot}";
    }

    private void OnDestroy()
    {
        if (receiver != null) receiver.ShotShown -= OnShot;
        connection?.Dispose();
        connection = null;
    }

    private void OnShot(PhotoPoseMessage message)
    {
        if (message == null || message.session == session) return;
        ResetPicks(message.session); // a new session: start over
    }

    private void ResetPicks(string newSession)
    {
        session = newSession;
        picks = new string[Mathf.Max(1, board.rows)];
        for (int i = 0; i < picks.Length; i++) picks[i] = "";
        done = false;
        row = column = 0;
        foreach (var f in pickFrames) if (f != null) Destroy(f.gameObject);
        pickFrames.Clear();
        for (int i = 0; i < picks.Length; i++)
        {
            var frame = MakeFrame($"Pick_{i + 1}", pickColor);
            frame.enabled = false;
            pickFrames.Add(frame);
        }
        Refresh();
    }

    private void Update()
    {
        if (picks.Length == 0) return;
        if (!string.IsNullOrEmpty(session)) HandleInput();
        else pointer?.Hide();
        if (Time.unscaledTime >= nextSend && connection != null && connection.Connected && !string.IsNullOrEmpty(session))
        {
            nextSend = Time.unscaledTime + sendInterval;
            var message = new ChoiceMessage { session = session, slot = slot, picks = picks, done = done };
            byte[] payload = Encoding.UTF8.GetBytes(JsonUtility.ToJson(message));
            connection.Publish(MetaAvatarNetworkProtocol.Encode(sequence++, Time.realtimeSinceStartupAsDouble,
                                                                new float[7] { 0, 0, 0, 0, 0, 0, 1 }, payload));
        }
    }

    private void HandleInput()
    {
        if (QuestAvatarChoice.IsPicking) // the same buttons and pinches pick the avatar meanwhile
        {
            pointer.Hide();
            return;
        }
        bool changed = PointAndPinch();
        if (done)
        {
            if (OVRInput.GetDown(OVRInput.Button.Two)) { done = false; changed = true; }
        }
        else
        {
            if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickUp)) { row = Mathf.Max(0, row - 1); changed = true; }
            if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickDown)) { row = Mathf.Min(picks.Length - 1, row + 1); changed = true; }
            if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickLeft)) { column = 0; picks[row] = "A"; changed = true; }
            if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickRight)) { column = 1; picks[row] = "B"; changed = true; }
            if (OVRInput.GetDown(OVRInput.Button.One))
            {
                int missing = Array.FindIndex(picks, p => string.IsNullOrEmpty(p));
                if (missing < 0) done = true;
                else row = missing; // jump to the first shot without a pick
                changed = true;
            }
        }
        if (changed)
        {
            nextSend = 0f; // send the new state now
            Refresh();
        }
    }

    // Hands / controllers: a pinch (trigger) on a figure picks it, on the button confirms or reopens. Returns
    // whether anything changed (the highlight follows the ray too).
    private bool PointAndPinch()
    {
        bool changed = false, hover = false;
        foreach (var p in pointer.Poll())
        {
            if (!pointer.HitPlane(p.ray, board.boardAnchor, -0.1f, out Vector3 local)) continue;
            Vector3 world = board.boardAnchor.TransformPoint(local);
            if (Mathf.Abs(local.x - buttonCentre.x) <= buttonHalfSize.x && Mathf.Abs(local.y - buttonCentre.y) <= buttonHalfSize.y)
            {
                pointer.Draw(p, world);
                hover = true;
                if (!p.click) continue;
                if (done) done = false;
                else
                {
                    int missing = Array.FindIndex(picks, s => string.IsNullOrEmpty(s));
                    if (missing < 0) done = true;
                    else row = missing; // show which shot still needs a pick
                }
                changed = true;
                continue;
            }
            if (done || !CellAt(local, out int r, out int c)) continue; // off the board: no ray drawn
            pointer.Draw(p, world);
            if (r != row || c != column)
            {
                row = r;
                column = c;
                changed = true;
            }
            if (p.click)
            {
                picks[r] = c == 0 ? "A" : "B";
                changed = true;
            }
        }
        if (hover != buttonHover)
        {
            buttonHover = hover;
            changed = true;
        }
        return changed;
    }

    private bool CellAt(Vector3 local, out int r, out int c)
    {
        float w = board.columnSpacing * 0.45f, h = PersonHeight * board.figureScale * 0.5f + 0.06f;
        for (r = 0; r < picks.Length; r++)
            for (c = 0; c < 2; c++)
            {
                Vector3 centre = CellLocal(r, c);
                if (Mathf.Abs(local.x - centre.x) <= w && Mathf.Abs(local.y - centre.y) <= h) return true;
            }
        r = c = -1;
        return false;
    }

    // Cell centre on the board (PhotoChoiceBoard layout: column A at -spacing/2, rows from the top).
    private Vector3 CellLocal(int r, int c)
    {
        int count = Mathf.Max(1, board.rows);
        float x = -board.columnSpacing / 2f + c * board.columnSpacing;
        float y = (count - 1 - r) * board.rowSpacing + PersonHeight * board.figureScale * 0.5f;
        return new Vector3(x, y, -0.1f); // a little in front of the figures (the viewer is on -z)
    }

    private void Refresh()
    {
        PlaceFrame(cursor, row, column);
        cursor.enabled = !done;
        for (int i = 0; i < pickFrames.Count; i++)
        {
            bool has = !string.IsNullOrEmpty(picks[i]);
            pickFrames[i].enabled = has;
            if (has) PlaceFrame(pickFrames[i], i, picks[i] == "B" ? 1 : 0, 0.92f);
        }
        if (help != null)
            help.text = done ? $"Quest {slot}: done!  Scan your QR on the wall."
                             : $"Quest {slot}: point at A or B for each shot and pinch";
        if (buttonLabel != null)
        {
            bool complete = Array.TrueForAll(picks, s => !string.IsNullOrEmpty(s));
            buttonLabel.text = done ? "CHANGE" : complete ? "DONE" : "DONE (pick every shot)";
            buttonLabel.color = buttonHover ? pickColor : done || complete ? Color.white : new Color(0.6f, 0.6f, 0.6f);
            button.material.color = buttonHover ? pickColor : cursorColor;
        }
    }

    private void PlaceFrame(LineRenderer frame, int r, int c, float scale = 1f)
    {
        Vector3 centre = CellLocal(r, c);
        float w = board.columnSpacing * 0.45f * scale, h = (PersonHeight * board.figureScale * 0.5f + 0.06f) * scale;
        frame.SetPosition(0, centre + new Vector3(-w, -h, 0));
        frame.SetPosition(1, centre + new Vector3(w, -h, 0));
        frame.SetPosition(2, centre + new Vector3(w, h, 0));
        frame.SetPosition(3, centre + new Vector3(-w, h, 0));
    }

    private LineRenderer MakeFrame(string name, Color color)
    {
        var go = new GameObject(name);
        go.transform.SetParent(board.boardAnchor, false);
        var line = go.AddComponent<LineRenderer>();
        line.useWorldSpace = false;
        line.loop = true;
        line.positionCount = 4;
        line.startWidth = line.endWidth = lineWidth;
        line.material = material;
        line.startColor = line.endColor = color;
        line.material.color = color;
        return line;
    }

    private TextMesh MakeHelp()
    {
        var go = new GameObject("ChoiceHelp");
        go.transform.SetParent(board.boardAnchor, false);
        go.transform.localPosition = new Vector3(0f, -0.12f, -0.1f);
        var mesh = go.AddComponent<TextMesh>();
        Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        mesh.font = font;
        go.GetComponent<MeshRenderer>().sharedMaterial = font.material;
        mesh.fontSize = 60;
        mesh.characterSize = 0.012f;
        mesh.anchor = TextAnchor.UpperCenter;
        mesh.color = Color.white;
        return mesh;
    }
}
