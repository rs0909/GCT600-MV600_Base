using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Quest: when the app starts the participant picks the character they play (e.g. the taekwondo boy or girl).
// The characters stand in front of them as previews; the pick becomes their first-person body (the option's
// ownBody, with QuestBodyIK and WebcamLegs) and is sent on relay channel "pick-<slot>", so the other headset
// shows this participant as the same character (QuestOtherAvatar.Show) and vice versa.
//
//   hand tracking             point at a character (ray from the hand), pinch thumb and index to pick it
//   controllers               point with the controller, index trigger to pick
//   thumbstick left / right   move between the characters; A or X button: pick the highlighted one
//   menu button / left-hand menu gesture   pick again
//
// The pick is published a few times a second (the relay keeps only the newest message), so a headset that
// starts later still learns it. The last pick is remembered in avatar.txt and preselected next time.
[DefaultExecutionOrder(70)]
public sealed class QuestAvatarChoice : MonoBehaviour
{
    public const string PickFileName = "avatar.txt";

    [Serializable]
    public class Option
    {
        public string id = "boy";
        [Tooltip("Shown under the preview (ASCII: the headset has no Hangul font for TextMesh).")]
        public string label = "Boy";
        [Tooltip("First-person body (QuestBodyIK, WebcamLegs). Inactive in the scene; turned on when picked.")]
        public GameObject ownBody;
        [Tooltip("This character as the other participant: index into QuestOtherAvatar.candidates.")]
        public int otherIndex;
    }

    public Option[] options = Array.Empty<Option>();
    [Tooltip("Which Quest this is (slot.txt) and the relay address (relay.txt).")]
    public TaekwonQuestSlot questSlot;
    public QuestOtherAvatar otherAvatar;
    [Tooltip("The A/B result board: each participant's figures use the character they picked. Found when empty.")]
    public PhotoPoseReceiver resultBoard;
    [Tooltip("OVRCameraRig > TrackingSpace > CenterEyeAnchor. Found by name when empty.")]
    public Transform centerEye;
    [Tooltip("The booth guide (booth status): when the booth starts a new session (N on the booth or the wall " +
             "display: the next visitors), the picker opens again. Found when empty.")]
    public PhotoBoothGuide boothGuide;
    public bool reopenOnNewSession = true;

    [Header("Relay")]
    [Tooltip("Used when questSlot has no head sender address.")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    [Tooltip("Relay channel prefix of the picks (+ slot). Not \"avatar-\": the Meta avatar streams use those.")]
    public string pickChannelPrefix = "pick-";
    public float sendInterval = 0.5f;

    [Header("Picker")]
    [Tooltip("The digital wall's floor spot, forward into the room (WebcamOrigin, found by name when empty): the " +
             "characters stand wallDistance in front of it, facing the booth. Without it they stand previewDistance " +
             "in front of the head.")]
    public Transform wallAnchor;
    public float wallDistance = 1.3f;
    public float previewDistance = 2.2f;
    public float previewSpacing = 1.1f;
    public Color cursorColor = new Color(1f, 0.55f, 0.1f);
    public float lineWidth = 0.015f;
    public Shader lineShader;

    [Header("Pointing (hands / controllers)")]
    public float rayLength = 6f;
    public float rayWidth = 0.006f;
    public Color rayColor = new Color(0.85f, 0.95f, 1f);
    public Color rayHitColor = new Color(1f, 0.55f, 0.1f);

    [Header("Read only")]
    public string status = "";
    [SerializeField] private string picked = "";
    [SerializeField] private string otherPicked = "";

    /// <summary>True while the picker is open; other controller UIs (the A/B board) ignore input meanwhile.</summary>
    public static bool IsPicking { get; private set; }

    [Serializable]
    private class AvatarMessage
    {
        public int version = 1;
        public string slot;
        public string avatar;
    }

    private const float PersonHeight = 1.8f;
    private string slot, otherSlot, host;
    private MetaAvatarRelayConnection publisher, subscriber;
    private uint sequence;
    private float nextSend;
    private int cursorIndex;
    private bool picking;
    private float placeUntil;
    private readonly List<GameObject> previews = new List<GameObject>();
    private GameObject pickerRoot;
    private LineRenderer cursor;
    private TextMesh help;
    private Material material;
    private QuestPointer pointer;
    private GameObject[] boardTemplates = Array.Empty<GameObject>(); // per option: the character without drivers
    private float nextPointerLog;
    private string lastPointerLog = "";
    private string boothSession;

    private void Start()
    {
        options = Array.FindAll(options ?? Array.Empty<Option>(), o => o != null && o.ownBody != null);
        if (options.Length == 0)
        {
            status = "No options with an ownBody (Tools > Quest VR > Set Up Avatar Choice).";
            Debug.LogError("[QuestAvatarChoice] " + status, this);
            enabled = false;
            return;
        }
        foreach (var o in options) o.ownBody.SetActive(false);
        if (resultBoard == null) resultBoard = FindFirstObjectByType<PhotoPoseReceiver>(FindObjectsInactive.Include);
        boardTemplates = Array.ConvertAll(options, MakeBoardTemplate);
        if (resultBoard != null) // until a pick arrives, both participants show as the first character
            foreach (string slotName in new[] { "A", "B" }) resultBoard.SetHumanoidForSlot(slotName, boardTemplates[0]);
        if (wallAnchor == null)
        {
            var spot = GameObject.Find("WebcamOrigin");
            if (spot != null) wallAnchor = spot.transform;
        }
        if (centerEye == null)
        {
            var go = GameObject.Find("CenterEyeAnchor");
            if (go != null) centerEye = go.transform;
        }

        slot = questSlot != null ? questSlot.ActiveSlot.ToString() : "A";
        otherSlot = slot == "A" ? "B" : "A";
        host = questSlot != null && questSlot.headSender != null && !string.IsNullOrWhiteSpace(questSlot.headSender.serverAddress)
            ? questSlot.headSender.serverAddress.Trim() : serverAddress;
        try
        {
            publisher = new MetaAvatarRelayConnection(host, serverPort, pickChannelPrefix + slot, true);
            subscriber = new MetaAvatarRelayConnection(host, serverPort, pickChannelPrefix + otherSlot, false);
        }
        catch (Exception ex) { Debug.LogError("[QuestAvatarChoice] " + ex.Message, this); }

        Shader shader = lineShader != null ? lineShader : Shader.Find("Universal Render Pipeline/Unlit");
        material = new Material(shader != null ? shader : Shader.Find("Sprites/Default")) { color = cursorColor };
        cursorIndex = Mathf.Max(0, IndexOf(ReadLastPick()));
        OpenPicker();
    }

    private void OnDestroy()
    {
        IsPicking = false;
        publisher?.Dispose();
        subscriber?.Dispose();
        publisher = subscriber = null;
    }

    private void Update()
    {
        float now = Time.unscaledTime;
        if (picking)
        {
            if (now < placeUntil) PlacePicker(); // the head pose settles during the first moments
            HandlePickerInput();
        }
        else if (OVRInput.GetDown(OVRInput.Button.Start))
        {
            OpenPicker();
        }
        WatchBoothSession();

        while (subscriber != null && subscriber.TryTake(out byte[] packet))
        {
            try
            {
                var decoded = MetaAvatarNetworkProtocol.Decode(packet);
                var message = JsonUtility.FromJson<AvatarMessage>(Encoding.UTF8.GetString(decoded.AvatarData));
                if (message == null || string.IsNullOrEmpty(message.avatar) || message.avatar == otherPicked) continue;
                int i = IndexOf(message.avatar);
                if (i < 0) { Debug.LogWarning($"[QuestAvatarChoice] Unknown avatar '{message.avatar}' from {otherSlot}", this); continue; }
                otherPicked = message.avatar;
                if (resultBoard != null) resultBoard.SetHumanoidForSlot(otherSlot, boardTemplates[i]);
                if (otherAvatar != null) otherAvatar.Show(options[i].otherIndex);
                UpdateStatus();
            }
            catch (Exception ex) { Debug.LogWarning("[QuestAvatarChoice] Bad message: " + ex.Message, this); }
        }

        if (!string.IsNullOrEmpty(picked) && publisher != null && publisher.Connected && now >= nextSend)
        {
            nextSend = now + sendInterval;
            var message = new AvatarMessage { slot = slot, avatar = picked };
            byte[] payload = Encoding.UTF8.GetBytes(JsonUtility.ToJson(message));
            publisher.Publish(MetaAvatarNetworkProtocol.Encode(sequence++, Time.realtimeSinceStartupAsDouble,
                                                               new float[7] { 0, 0, 0, 0, 0, 0, 1 }, payload));
        }
    }

    // A new booth session means the next visitors: open the picker again (the first session seen only records it).
    private void WatchBoothSession()
    {
        if (!reopenOnNewSession) return;
        if (boothGuide == null) boothGuide = FindFirstObjectByType<PhotoBoothGuide>(FindObjectsInactive.Include);
        BoothStatusMessage s = boothGuide != null ? boothGuide.LatestStatus : null;
        if (s == null || string.IsNullOrEmpty(s.session) || s.session == boothSession) return;
        bool first = boothSession == null;
        boothSession = s.session;
        if (first || picking) return;
        Debug.Log($"[QuestAvatarChoice] New booth session {s.session}: choose the avatar again", this);
        OpenPicker();
    }

    private void HandlePickerInput()
    {
        int step = 0;
        if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickLeft) || OVRInput.GetDown(OVRInput.Button.SecondaryThumbstickLeft)) step = -1;
        if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickRight) || OVRInput.GetDown(OVRInput.Button.SecondaryThumbstickRight)) step = 1;
        if (step != 0)
        {
            cursorIndex = Mathf.Clamp(cursorIndex + step, 0, options.Length - 1);
            PlaceCursor();
        }
        if (OVRInput.GetDown(OVRInput.Button.One) || OVRInput.GetDown(OVRInput.Button.Three))
        {
            Pick(cursorIndex);
            return;
        }

        // Pointing: controllers when held, otherwise tracked hands (pinch = click).
        var pointers = pointer.Poll();
        if (Time.unscaledTime >= nextPointerLog) // diagnostics in the headset log (adb logcat -s Unity)
        {
            nextPointerLog = Time.unscaledTime + 2f;
            string d = pointer.Describe();
            if (d != lastPointerLog) Debug.Log("[QuestAvatarChoice] picker input: " + (lastPointerLog = d), this);
        }
        foreach (var p in pointers)
        {
            int hit = HitPreview(p.ray, out Vector3 point);
            pointer.Draw(p, hit >= 0 ? point : (Vector3?)null);
            if (hit < 0) continue;
            if (hit != cursorIndex)
            {
                cursorIndex = hit;
                PlaceCursor();
            }
            if (p.click)
            {
                Pick(hit);
                return;
            }
        }
    }

    // The character whose upright rectangle (on the plane the previews stand in) the ray crosses, or -1.
    private int HitPreview(Ray ray, out Vector3 point)
    {
        point = Vector3.zero;
        if (pickerRoot == null || !pointer.HitPlane(ray, pickerRoot.transform, 0f, out Vector3 p)) return -1;
        for (int i = 0; i < previews.Count; i++)
        {
            float x = previews[i].transform.localPosition.x;
            if (Mathf.Abs(p.x - x) <= previewSpacing * 0.45f && p.y >= -0.1f && p.y <= PersonHeight + 0.15f)
            {
                point = pickerRoot.transform.TransformPoint(p);
                return i;
            }
        }
        return -1;
    }

    private void OpenPicker()
    {
        picking = IsPicking = true;
        foreach (var p in previews) if (p != null) Destroy(p);
        previews.Clear();
        if (pickerRoot == null)
        {
            pickerRoot = new GameObject("AvatarPicker");
            cursor = MakeCursor();
            help = MakeText("PickerHelp", 0.012f, TextAnchor.LowerCenter);
            pointer = new QuestPointer(pickerRoot.transform, material, rayWidth)
                { rayLength = rayLength, color = rayColor, hitColor = rayHitColor };
        }
        pickerRoot.SetActive(true);
        foreach (var o in options) previews.Add(MakePreview(o));
        placeUntil = Time.unscaledTime + 1.5f;
        PlacePicker();
        help.text = $"Quest {slot}: choose your avatar\npoint at one and pinch (controller: trigger)";
        UpdateStatus();
    }

    private void Pick(int index)
    {
        Option chosen = options[index];
        foreach (var o in options)
            if (o != chosen) o.ownBody.SetActive(false);
        chosen.ownBody.SetActive(true);
        picked = chosen.id;
        if (resultBoard != null) resultBoard.SetHumanoidForSlot(slot, boardTemplates[index]);
        nextSend = 0f; // tell the other headset now
        WriteLastPick(picked);

        foreach (var p in previews) if (p != null) Destroy(p);
        previews.Clear();
        if (pickerRoot != null) pickerRoot.SetActive(false);
        picking = IsPicking = false;
        Debug.Log($"[QuestAvatarChoice] Quest {slot} plays '{picked}'", this);
        UpdateStatus();
    }

    // The character as the result board poses it: a copy without the first-person drivers, kept under an inactive
    // holder (PhotoPoseReceiver instantiates it per shot). Made at start, while the bodies are still in rest pose.
    private GameObject MakeBoardTemplate(Option o)
    {
        var holder = new GameObject("BoardTemplate_" + o.id);
        holder.SetActive(false);
        holder.transform.SetParent(transform, false);
        GameObject copy = Instantiate(o.ownBody, holder.transform);
        copy.name = o.id;
        foreach (var legs in copy.GetComponentsInChildren<WebcamLegs>(true)) DestroyImmediate(legs);
        foreach (var ik in copy.GetComponentsInChildren<QuestBodyIK>(true)) DestroyImmediate(ik);
        foreach (var r in copy.GetComponentsInChildren<Renderer>(true))
            r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
        copy.SetActive(true); // active itself, inactive through the holder
        return copy;
    }

    // A still copy of the character: the body without its first-person drivers, in the Animator's standing pose.
    private GameObject MakePreview(Option o)
    {
        // Copied under an inactive holder, so the first-person drivers never wake up on the copy.
        var holder = new GameObject("PreviewHolder");
        holder.SetActive(false);
        GameObject copy = Instantiate(o.ownBody, holder.transform);
        copy.name = "Preview_" + o.id;
        foreach (var legs in copy.GetComponentsInChildren<WebcamLegs>(true)) DestroyImmediate(legs);
        foreach (var ik in copy.GetComponentsInChildren<QuestBodyIK>(true)) DestroyImmediate(ik);
        foreach (var r in copy.GetComponentsInChildren<Renderer>(true))
            r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
        var label = MakeText("Label_" + o.id, 0.02f, TextAnchor.LowerCenter);
        label.transform.SetParent(copy.transform, false);
        label.transform.localPosition = new Vector3(0f, PersonHeight + 0.05f, 0f);
        label.transform.localRotation = Quaternion.Euler(0f, 180f, 0f); // the copy faces the viewer
        label.text = o.label;
        copy.transform.SetParent(pickerRoot.transform, false);
        copy.SetActive(true);
        Destroy(holder);
        return copy;
    }

    // Previews side by side in front of the head, facing it, on the floor.
    private void PlacePicker()
    {
        Vector3 centre;
        Quaternion facing;
        Vector3 wallForward = wallAnchor != null ? Vector3.ProjectOnPlane(wallAnchor.forward, Vector3.up) : Vector3.zero;
        if (wallForward.sqrMagnitude > 1e-4f)
        {
            // In front of the digital wall, facing into the room: whoever stands in the booth looking at the wall
            // sees them, wherever they looked when the app started.
            wallForward.Normalize();
            centre = wallAnchor.position + wallForward * wallDistance;
            centre.y = FloorY();
            facing = Quaternion.LookRotation(wallForward, Vector3.up);
        }
        else
        {
            Vector3 eye = centerEye != null ? centerEye.position : new Vector3(0f, 1.6f, 0f);
            Vector3 forward = centerEye != null ? Vector3.ProjectOnPlane(centerEye.forward, Vector3.up) : Vector3.forward;
            if (forward.sqrMagnitude < 1e-4f) forward = Vector3.forward;
            forward.Normalize();
            centre = new Vector3(eye.x, FloorY(), eye.z) + forward * previewDistance;
            facing = Quaternion.LookRotation(-forward, Vector3.up);
        }
        pickerRoot.transform.SetPositionAndRotation(centre, facing);
        for (int i = 0; i < previews.Count; i++)
        {
            float x = (i - (previews.Count - 1) * 0.5f) * previewSpacing;
            // pickerRoot faces the viewer, so its +x is the viewer's left: list the options left to right.
            previews[i].transform.localPosition = new Vector3(-x, 0f, 0f);
            previews[i].transform.localRotation = Quaternion.identity;
        }
        help.transform.localPosition = new Vector3(0f, PersonHeight + 0.35f, 0f);
        help.transform.localRotation = Quaternion.Euler(0f, 180f, 0f); // readable from the viewer's side
        PlaceCursor();
    }

    private void PlaceCursor()
    {
        if (cursor == null || cursorIndex >= previews.Count) return;
        Vector3 c = previews[cursorIndex].transform.localPosition;
        float w = previewSpacing * 0.42f, h = PersonHeight + 0.1f;
        cursor.SetPosition(0, c + new Vector3(-w, -0.12f, 0f));
        cursor.SetPosition(1, c + new Vector3(w, -0.12f, 0f));
        cursor.SetPosition(2, c + new Vector3(w, h, 0f));
        cursor.SetPosition(3, c + new Vector3(-w, h, 0f));
    }

    private float FloorY()
    {
        foreach (var o in options)
        {
            var ik = o.ownBody.GetComponentInChildren<QuestBodyIK>(true);
            if (ik != null && ik.trackingSpace != null) return ik.trackingSpace.position.y;
        }
        return 0f;
    }

    private LineRenderer MakeCursor()
    {
        var go = new GameObject("PickerCursor");
        go.transform.SetParent(pickerRoot.transform, false);
        var line = go.AddComponent<LineRenderer>();
        line.useWorldSpace = false;
        line.loop = true;
        line.positionCount = 4;
        line.startWidth = line.endWidth = lineWidth;
        line.sharedMaterial = material;
        line.startColor = line.endColor = cursorColor;
        return line;
    }

    private TextMesh MakeText(string name, float size, TextAnchor anchor)
    {
        var go = new GameObject(name);
        go.transform.SetParent(pickerRoot.transform, false);
        var mesh = go.AddComponent<TextMesh>();
        Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        mesh.font = font;
        go.GetComponent<MeshRenderer>().sharedMaterial = font.material;
        mesh.fontSize = 60;
        mesh.characterSize = size;
        mesh.anchor = anchor;
        mesh.alignment = TextAlignment.Center;
        mesh.color = Color.white;
        return mesh;
    }

    private int IndexOf(string id)
    {
        if (string.IsNullOrEmpty(id)) return -1;
        return Array.FindIndex(options, o => string.Equals(o.id, id, StringComparison.OrdinalIgnoreCase));
    }

    private void UpdateStatus()
    {
        status = $"Quest {slot}: {(picking ? "picking" : "plays " + picked)}; other {otherSlot}: " +
                 $"{(string.IsNullOrEmpty(otherPicked) ? "no pick yet" : otherPicked)} (relay {host}:{serverPort})";
    }

    private static string ReadLastPick()
    {
        try
        {
            string path = Path.Combine(Application.persistentDataPath, PickFileName);
            return File.Exists(path) ? File.ReadAllText(path).Trim() : null;
        }
        catch (Exception) { return null; }
    }

    private static void WriteLastPick(string id)
    {
        try { File.WriteAllText(Path.Combine(Application.persistentDataPath, PickFileName), id); }
        catch (Exception ex) { Debug.LogWarning("[QuestAvatarChoice] Could not save the pick: " + ex.Message); }
    }
}
